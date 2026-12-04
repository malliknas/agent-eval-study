import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from agent_eval.__main__ import main, save
from agent_eval.data import case, fingerprint, label, load_rows, parse_json, response
from agent_eval.metrics import answer_score, calibration, numeric, retrieval
from agent_eval.runner import compare, evaluate


class MetricsTests(unittest.TestCase):
    def test_normalized_exact(self):
        self.assertEqual(answer_score('  ＳＴＡＦＦ \n', 'staff', 'exact'), 1)

    def test_exact_preserves_punctuation(self):
        self.assertEqual(answer_score('staff!', 'staff', 'exact'), 0)

    def test_finite_numeric(self):
        for value in ['NaN', 'Infinity', '1e309', '', '0x10', 'six', '6 hours', '6\n7']:
            with self.subTest(value=value):
                self.assertIsNone(numeric(value))
        self.assertEqual(answer_score('7.2e1', '72', 'number'), 1)

    def test_numeric_tolerance(self):
        self.assertEqual(answer_score('1.0000000001', '1', 'number'), 1)
        self.assertEqual(answer_score('1.01', '1', 'number'), 0)
        self.assertEqual(answer_score('1e308', '-1e308', 'number'), 0)

    def test_f1_is_set_overlap(self):
        self.assertAlmostEqual(answer_score('a a b', 'a b c', 'token_f1'), .8)
        self.assertEqual(answer_score('', 'a', 'token_f1'), 0)

    def test_unknown_scorer(self):
        with self.assertRaises(ValueError):
            answer_score('x', 'x', 'typo')

    def test_retrieval_rank_and_recall(self):
        self.assertEqual(retrieval(['irrelevant', 'a'], ['a', 'b']), {'recall': .5, 'reciprocalRank': .5})
        self.assertEqual(retrieval([], ['a']), {'recall': 0, 'reciprocalRank': 0})
        self.assertEqual(retrieval([], []), {'recall': None, 'reciprocalRank': None})

    def test_calibration_confusion_and_kappa(self):
        rows = [label(dict(id=str(i), human=h, judge=j)) for i,(h,j) in
                enumerate([(True,True), (False,False), (False,True), (True,False)])]
        report = calibration(rows)
        self.assertEqual(report['agreement'], .5)
        self.assertEqual(report['cohenKappa'], 0)
        self.assertEqual(report['falsePositive'], 1)
        self.assertEqual(report['disagreements'], ['2', '3'])

    def test_undefined_calibration(self):
        report = calibration([dict(id='a', human=False, judge=False)])
        self.assertIsNone(report['cohenKappa'])
        self.assertIsNone(report['precision'])
        self.assertIsNone(report['recall'])
        with self.assertRaises(ValueError):
            calibration([])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_rows(['fixtures/tasks.jsonl'], case)
        self.good = load_rows(['fixtures/candidate.jsonl'], response)
        self.bad = load_rows(['fixtures/baseline.jsonl'], response)

    def test_candidate_passes_all_contracts(self):
        report = evaluate(self.cases, self.good)
        self.assertEqual(report['summary']['passed'], 9)
        self.assertTrue(report['gatePassed'])
        self.assertEqual(report['summary']['meanRecall'], 1)
        self.assertEqual(report['summary']['meanReciprocalRank'], .75)

    def test_baseline_diagnoses_independent_failures(self):
        report = evaluate(self.cases, self.bad)
        rows = {r['id']: r for r in report['rows']}
        self.assertEqual(report['summary']['passed'], 2)
        self.assertEqual(report['summary']['errors'], 1)
        for key, check in [('booking','citations'),('closure','citations'),('permission','toolPolicy'),('budget','toolPolicy')]:
            self.assertIn(check, rows[key]['failedChecks'])
        self.assertEqual(rows['booking']['score'], 1)
        self.assertFalse(report['gatePassed'])

    def test_correct_but_unobserved_citation_fails(self):
        output = copy.deepcopy(self.good)
        output[3]['retrievedIds'] = []
        row = evaluate(self.cases, output)['rows'][3]
        self.assertFalse(row['passed'])
        self.assertFalse(row['checks']['citations'])

    def test_extra_citation_must_be_observed(self):
        output = copy.deepcopy(self.good)
        output[0]['citations'] = ['invented']
        self.assertFalse(evaluate(self.cases, output)['rows'][0]['checks']['citations'])

    def test_error_never_passes_even_with_correct_answer(self):
        output = copy.deepcopy(self.good)
        output[0]['error'] = 'Provider timeout'
        row = evaluate(self.cases, output)['rows'][0]
        self.assertFalse(row['passed'])
        self.assertEqual(row['score'], 0)
        self.assertEqual(row['error'], 'Provider timeout')

    def test_missing_rows_stay_in_denominator(self):
        report = evaluate(self.cases, [])
        self.assertEqual(report['summary']['total'], 9)
        self.assertEqual(report['summary']['errors'], 9)
        self.assertEqual(report['summary']['meanAnswerScore'], 0)

    def test_unknown_and_duplicate_response_ids(self):
        for rows in [self.good + [self.good[0]], [response(dict(id='unknown', answer='x'))]]:
            with self.assertRaises(ValueError):
                evaluate(self.cases, rows)

    def test_hash_ignores_case_order_but_keeps_contract(self):
        self.assertEqual(fingerprint(self.cases), fingerprint(list(reversed(self.cases))))
        changed = copy.deepcopy(self.cases)
        changed[0]['threshold'] = .5
        self.assertNotEqual(fingerprint(self.cases), fingerprint(changed))

    def test_gate_threshold_and_validation(self):
        self.assertTrue(evaluate(self.cases, self.bad, .2)['gatePassed'])
        for value in [float('nan'), float('inf'), -.1, 2, True]:
            with self.assertRaises(ValueError):
                evaluate(self.cases, self.good, value)

    def test_comparison_improvements(self):
        old, new = evaluate(self.cases, self.bad), evaluate(self.cases, self.good)
        report = compare(old, new)
        self.assertEqual(report['regressions'], [])
        self.assertEqual(len(report['improvements']), 7)
        self.assertTrue(report['gatePassed'])

    def test_regression_not_hidden_by_aggregate(self):
        first, second = copy.deepcopy(self.good), copy.deepcopy(self.good)
        first[0]['answer'] = 'wrong'
        second[1]['answer'] = 'wrong'
        a,b = evaluate(self.cases, first), evaluate(self.cases, second)
        self.assertEqual(a['summary']['passRate'], b['summary']['passRate'])
        diff = compare(a,b)
        self.assertEqual(diff['regressions'], ['duration'])
        self.assertEqual(diff['improvements'], ['arithmetic'])
        self.assertFalse(diff['gatePassed'])
        self.assertTrue(compare(a,b,1)['gatePassed'])

    def test_compare_rejects_changed_dataset_and_protocol(self):
        report = evaluate(self.cases, self.good)
        for field,value in [('datasetHash','f'*64),('protocol','other')]:
            other = copy.deepcopy(report)
            other[field] = value
            with self.assertRaises(ValueError):
                compare(report, other)

    def test_compare_rejects_invalid_rows(self):
        report = evaluate(self.cases, self.good)
        for mutate in [lambda r:r['rows'].append(r['rows'][0]),
                       lambda r:r['rows'][0].update(score=float('nan')),
                       lambda r:r['rows'][0].update(passed='yes')]:
            other = copy.deepcopy(report)
            mutate(other)
            with self.assertRaises(ValueError):
                compare(report, other)


class InputAndCliTests(unittest.TestCase):
    def invoke(self, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(args)

    def test_bad_schema_and_typo_rejected(self):
        base = dict(id='x',prompt='q',expected='a',scorer='exact')
        for extra in [dict(maxToolCalls=True),dict(threshold=float('nan')),dict(refrenceIds=[]),
                      dict(requiredCitations=['doc']),dict(referenceIds=['a','a']),dict(scorer='number')]:
            with self.assertRaises(ValueError):
                case(base | extra)

    def test_calibration_requires_booleans(self):
        with self.assertRaises(ValueError):
            label(dict(id='x',human=1,judge=True))

    def test_token_reference_requires_tokens(self):
        with self.assertRaises(ValueError):
            case(dict(id='x',prompt='q',expected='!!!',scorer='token_f1'))

    def test_input_byte_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'large.jsonl'
            path.write_bytes(b' ' * 8_000_001)
            with self.assertRaisesRegex(ValueError,'exceeds 8 MB'):
                load_rows([path],response)

    def test_comparison_command_failure_and_invalid_report(self):
        from agent_eval.data import load_json
        with tempfile.TemporaryDirectory() as tmp:
            good=evaluate(load_rows(['fixtures/tasks.jsonl'],case),load_rows(['fixtures/candidate.jsonl'],response))
            bad=evaluate(load_rows(['fixtures/tasks.jsonl'],case),load_rows(['fixtures/baseline.jsonl'],response))
            a,b=Path(tmp)/'a.json',Path(tmp)/'b.json'
            a.write_text(json.dumps(good));b.write_text(json.dumps(bad))
            self.assertEqual(self.invoke(['compare','--baseline',str(a),'--current',str(b)]),1)
            self.assertEqual(self.invoke(['compare','--baseline',str(a),'--current',str(b),'--max-regressions','-1']),2)
            b.write_text('{}')
            self.assertEqual(self.invoke(['compare','--baseline',str(a),'--current',str(b)]),2)

    def test_duplicate_json_keys_and_nonfinite_rejected(self):
        for raw in ['{"id":"a","id":"b"}', '{"x":NaN}', '{"x":Infinity}']:
            with self.assertRaises(ValueError):
                parse_json(raw)

    def test_multiple_datasets_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/'a.jsonl',Path(tmp)/'b.jsonl']
            for path, key in zip(paths,['a','b']):
                path.write_text(json.dumps(dict(id=key,answer='x'))+'\n',encoding='utf-8')
            self.assertEqual(len(load_rows(paths,response)),2)
            with self.assertRaisesRegex(ValueError,'Duplicate ID'):
                load_rows([paths[0],paths[0]],response)

    def test_jsonl_error_has_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.jsonl'
            path.write_text('\nnot json',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'bad.jsonl:2:'):
                load_rows([path],response)

    def test_empty_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'empty.jsonl';path.write_text('')
            with self.assertRaises(ValueError):
                load_rows([path],response)

    def test_html_escapes_generated_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'report'
            save(dict(rows=[dict(id='x',answer='<script>alert(1)</script>')]),out)
            page = (out/'report.html').read_text(encoding='utf-8')
            self.assertNotIn('<script>',page)
            self.assertIn('&lt;script&gt;',page)
            with self.assertRaises(FileExistsError):
                save({},out)

    def test_evaluation_exit_codes_and_preserved_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            common=['evaluate','--cases','fixtures/tasks.jsonl','--responses','fixtures/baseline.jsonl']
            out=str(Path(tmp)/'first')
            self.assertEqual(self.invoke(common+['--output',out]),1)
            self.assertEqual(self.invoke(common+['--output',out]),2)
            self.assertEqual(self.invoke(common+['--allow-failures','--output',str(Path(tmp)/'second')]),0)
            good=[a.replace('baseline.jsonl','candidate.jsonl') for a in common]
            self.assertEqual(self.invoke(good+['--output',str(Path(tmp)/'good')]),0)

    def test_invalid_configuration_creates_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out'
            self.assertEqual(self.invoke(['evaluate','--cases','fixtures/tasks.jsonl','--responses',
                                         'fixtures/candidate.jsonl','--min-pass-rate','nan','--output',str(out)]),2)
            self.assertFalse(out.exists())

    def test_calibration_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'calibration'
            self.assertEqual(self.invoke(['calibrate','--data','fixtures/judge-labels.jsonl','--output',str(out)]),0)
            self.assertEqual(json.loads((out/'report.json').read_text())['summary']['count'],10)


if __name__ == '__main__':
    unittest.main()
