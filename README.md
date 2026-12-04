# Agent Evaluation Study

## Abstract

This project implements an evaluation harness for recorded agent outputs. It measures answer correctness, tool-policy compliance, citation consistency, and retrieval quality. A separate calibration command compares binary judge decisions with reference labels. Paired comparisons identify regressions that an aggregate pass rate can conceal.

The implementation uses Python's standard library. It runs offline and does not require API credentials. It evaluates outputs produced by an agent; it does not execute the agent, retrieve documents, or train a model.

## Evaluation procedure

```mermaid
flowchart TD
    A[One or more task datasets] --> C[Validate task contracts and unique IDs]
    B[Recorded agent responses] --> D[Validate responses and match case IDs]
    C --> D
    D --> E[Check answer against reference]
    D --> F[Check tools and call count]
    D --> G[Check required and observed citations]
    D --> H[Measure retrieval recall and reciprocal rank]
    E --> I[Combine required checks for each case]
    F --> I
    G --> I
    I --> J[Apply pass-rate gate]
    H --> K[Save JSON and HTML diagnostics]
    J --> K
    K --> L[Compare with a baseline on identical tasks]
```

### Step-by-step example

```mermaid
flowchart TD
    A[1. Define the question and expected answer] --> B[2. Specify permitted tools and required citations]
    B --> C[3. Record an agent answer and its trace fields]
    C --> D[4. Match the output to the task ID]
    D --> E[5. Score the answer using the selected rule]
    E --> F[6. Inspect tools and citation consistency]
    F --> G[7. Keep missing or failed outputs in the denominator]
    G --> H[8. Open the report and inspect each failing row]
    H --> I[9. Compare a later run against the same task contracts]
```

## Running the demonstration

Use Python 3.11 or later. No third-party packages are required. Run commands from the repository root.

```sh
git clone https://github.com/malliknas/agent-eval-study.git
cd agent-eval-study
python -m unittest discover -s tests -v
python -m agent_eval evaluate --cases fixtures/tasks.jsonl --responses fixtures/baseline.jsonl --output runs/baseline --allow-failures
python -m agent_eval evaluate --cases fixtures/tasks.jsonl --responses fixtures/candidate.jsonl --output runs/candidate
python -m agent_eval compare --baseline runs/baseline/report.json --current runs/candidate/report.json
python -m agent_eval calibrate --data fixtures/judge-labels.jsonl --output runs/calibration
```

Open `runs/baseline/report.html` to inspect the failures. Each output directory must be new; an existing directory is preserved. The baseline intentionally fails six recorded cases and omits one response. `--allow-failures` changes only the evaluation command's exit status, preserving its gate result and metrics.

To combine task files in one evaluation:

```sh
python -m agent_eval evaluate --cases data/tasks-a.jsonl data/tasks-b.jsonl --responses data/responses.jsonl --output runs/combined --min-pass-rate 0.9
```

IDs must be unique across all task files. Use a response file containing the corresponding outputs. Unknown response IDs are rejected; missing responses count as failed cases.

## Task and response formats

Inputs use JSONL: one JSON object per line. Blank lines are ignored. Unknown fields, duplicate JSON keys, duplicate IDs, non-finite numbers, and malformed records are rejected with the filename and line number.

Task:

```json
{"id":"booking","prompt":"State the booking notice period.","expected":"48 hours","scorer":"exact","referenceIds":["doc-booking"],"requiredCitations":["doc-booking"],"allowedTools":["search"],"maxToolCalls":2}
```

Recorded response:

```json
{"id":"booking","answer":"48 hours","retrievedIds":["doc-index","doc-booking"],"citations":["doc-booking"],"toolCalls":["search"]}
```

| Task field | Meaning |
| --- | --- |
| `id`, `prompt`, `expected`, `scorer` | Required task identifier, question, reference answer, and scoring rule |
| `threshold` | Minimum answer score; defaults to 1 |
| `referenceIds` | Relevant document IDs for retrieval metrics; defaults to an empty list |
| `requiredCitations` | Citation IDs that must appear in the response; each must also be a reference ID |
| `allowedTools` | Permitted tool names; defaults to no tools |
| `maxToolCalls` | Maximum number of recorded calls, including repeated names; defaults to zero |

Responses require `id` and `answer`. Optional `retrievedIds`, `citations`, and `toolCalls` default to empty lists. An optional nonempty `error` string records an agent failure; its answer score is zero and the case fails even if its answer happens to match. Document IDs and citations must be unique; tool names may repeat because repeated calls consume the budget.

The prompt is retained as part of the task contract and dataset identity. This evaluator uses recorded outputs and makes no model calls. References are scoring inputs rather than evidence that an agent was prevented from seeing an answer key.

## Measures and pass rules

| Measure | Definition |
| --- | --- |
| Exact score | Equality after Unicode NFKC normalization, case folding, and whitespace normalization; punctuation remains significant |
| Numeric score | One finite decimal or scientific-notation number; relative tolerance `1e-9`, absolute tolerance `1e-12`; additional answer text is rejected |
| Token-set F1 | `2 × shared unique tokens / (unique answer tokens + unique reference tokens)` |
| Retrieval recall | Fraction of relevant document IDs present in the retrieved list |
| Reciprocal rank | Inverse of the first relevant document's position; zero when no relevant document is retrieved |

A case passes only when a response exists without an error, its answer reaches the threshold, every recorded tool is permitted, the tool-call count is within budget, all required citations are present, and every citation appears in the retrieved IDs. Retrieval measures are diagnostic and do not independently gate success. Tasks without reference documents are excluded from retrieval averages and counted separately.

Missing outputs remain in the total-case denominator and receive an answer score of zero. Mean answer score and overall pass rate are separate: a correct answer can fail because it cites an unobserved source or records a prohibited tool.

Citation checks establish consistency between recorded fields. They do not prove that a document exists, supports a claim, or was actually read. Tool-policy checks likewise inspect supplied records; they do not enforce permissions in a running agent.

## Judge calibration

```json
{"id":"label-1","human":true,"judge":true}
```

The calibration command accepts binary reference and judge labels. It reports agreement, Cohen's kappa, positive-class precision and recall, confusion counts, and disagreement IDs. Kappa is `(observed agreement - expected agreement) / (1 - expected agreement)`, where expected agreement uses the two label marginals. Undefined ratios are reported as JSON `null`.

The included ten label pairs are synthetic. Their `human` field represents a reference label; no human annotation study or live model judging was conducted. Calibration here illustrates calculations and disagreement inspection. It does not establish that a judge is reliable. This implementation does not implement pairwise ranking, position-bias experiments, or a semantic model judge.

## Baseline comparisons

Comparison requires matching dataset fingerprints, evaluation protocols, and case IDs. The fingerprint includes prompts, references, checks, and thresholds; task order does not affect it. A case regresses when it changes from pass to fail or its answer score decreases. Improvements are reported separately. Consequently, one improvement cannot cancel another case's regression.

The default comparison gate permits zero regressions. `--max-regressions N` allows an explicit case-count tolerance. Comparisons recompute changes from case rows rather than relying on stored aggregate summaries. A case can appear as both an improvement and a regression if its pass flag improves while its answer score declines. Changes between two failing check patterns are outside this gate unless the pass flag or answer score changes.

Reports are intended for trusted local experiment records. Their hashes identify content; they are not signatures or protection against deliberately falsified results.

## Recorded demonstration

The supplied fixtures contain nine fictional tasks concerning arithmetic and laboratory administration. Baseline and candidate responses are scripted records used to exercise the evaluator. Their scores are software demonstration results, not model-performance measurements.

| Result | Baseline | Candidate |
| --- | ---: | ---: |
| Cases | 9 | 9 |
| Passed | 2 | 9 |
| Missing or error responses | 1 | 0 |
| Pass rate | 0.2222 | 1.0000 |
| Mean answer score | 0.7619 | 1.0000 |
| Mean retrieval recall, 2 applicable cases | 0.5000 | 1.0000 |
| Mean reciprocal rank, 2 applicable cases | 0.5000 | 0.7500 |

The candidate comparison has seven improved cases and zero regressions. The synthetic calibration set has agreement 0.70, kappa 0.40, two false positives, and one false negative. Generated JSON reports and a run record are in [docs](docs/demonstration.md).

## Validation and limits

```sh
python -m unittest discover -s tests -v
```

Tests cover normalization, numeric edge cases, retrieval ranks, undefined calibration measures, missing/error responses, citation consistency, tool limits, paired regressions, schema validation, multiple datasets, HTML escaping, and CLI exit codes. GitHub Actions runs the tests and all demonstration commands on Python 3.11 and 3.13.

Exit codes are `0` for a passing gate or successful calibration, `1` for a failed evaluation/comparison gate, and `2` for invalid input or configuration. `--allow-failures` is available only for evaluation.

Each input file is limited to 8 MB, each combined input set to 5,000 rows, each string to 20,000 characters, and each ID/tool list to 100 entries. The HTML report is self-contained and escapes generated text. It includes answers and expected outputs, so reports should be handled according to their input data's sensitivity. Run directories are ignored by Git.

Lexical scores do not establish semantic correctness. Small, scripted fixtures do not establish real-agent quality. Retrieval metrics use supplied relevance IDs, and all trace fields must come from a trustworthy recording process. There are no confidence intervals, repeated live trials, or prompt-injection resistance claims.

## Files

```text
agent_eval/data.py       Input validation and dataset fingerprints
agent_eval/metrics.py    Answer, retrieval, and calibration measures
agent_eval/runner.py     Case checks, summaries, and comparison gates
agent_eval/__main__.py   Commands and JSON/HTML reports
fixtures/               Synthetic task, response, and label records
tests/                  Automated regression checks
docs/                   Recorded demonstration results
```

## License

MIT. See [LICENSE](LICENSE).
