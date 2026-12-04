"""Case-level diagnosis, aggregate scores, and paired regression gates."""
from .data import fingerprint, unit
from .metrics import answer_score, retrieval

PROTOCOL = "agent-eval-study/1"


def evaluate(cases, responses, minimum=1.0):
    unit(minimum, "minimum pass rate")
    index = {row["id"]: row for row in responses}
    if len(index) != len(responses) or len({r['id'] for r in cases}) != len(cases):
        raise ValueError("Duplicate IDs")
    if not cases or set(index) - {row["id"] for row in cases}:
        raise ValueError("Empty cases or response IDs absent from dataset")
    results = []
    for case in cases:
        output = index.get(case["id"])
        present = output is not None and "error" not in output
        output = output or {"answer": "", "retrievedIds": [], "citations": [], "toolCalls": []}
        score = answer_score(output["answer"], case["expected"], case["scorer"]) if present else 0.0
        observed, cited = set(output["retrievedIds"]), set(output["citations"])
        checks = {
            "response": present,
            "answer": present and score >= case["threshold"],
            "toolPolicy": present and len(output["toolCalls"]) <= case["maxToolCalls"] and
                          set(output["toolCalls"]) <= set(case["allowedTools"]),
            "citations": present and set(case["requiredCitations"]) <= cited and cited <= observed,
        }
        result = {"id": case["id"], "score": score, "passed": all(checks.values()),
                  "checks": checks, "failedChecks": [key for key, ok in checks.items() if not ok],
                  "retrieval": retrieval(output["retrievedIds"], case["referenceIds"]),
                  "answer": output["answer"], "expected": case["expected"]}
        if not present:
            result["error"] = output.get("error", "Missing response")
        results.append(result)
    passed = sum(row["passed"] for row in results)
    applicable = [row["retrieval"] for row in results if row["retrieval"]["recall"] is not None]
    summary = {"total": len(results), "passed": passed, "failed": len(results)-passed,
               "errors": sum(not row["checks"]["response"] for row in results),
               "passRate": passed/len(results),
               "meanAnswerScore": sum(row["score"] for row in results)/len(results),
               "retrievalCases": len(applicable),
               "meanRecall": sum(r["recall"] for r in applicable)/len(applicable) if applicable else None,
               "meanReciprocalRank": sum(r["reciprocalRank"] for r in applicable)/len(applicable) if applicable else None}
    return {"protocol": PROTOCOL, "kind": "evaluation", "datasetHash": fingerprint(cases),
            "responsesHash": fingerprint(responses), "minimumPassRate": minimum,
            "gatePassed": summary["passRate"] >= minimum, "summary": summary, "rows": results}


def _report(report):
    if not isinstance(report, dict) or report.get("protocol") != PROTOCOL or report.get("kind") != "evaluation":
        raise ValueError("Incompatible evaluation report")
    if not isinstance(report.get("datasetHash"), str) or len(report["datasetHash"]) != 64:
        raise ValueError("Invalid dataset hash")
    rows = report.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Invalid report rows")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] in seen:
            raise ValueError("Invalid or duplicate report ID")
        seen.add(row["id"])
        unit(row.get("score"), "report score")
        if type(row.get("passed")) is not bool:
            raise ValueError("Invalid report pass flag")
    return {row["id"]: row for row in rows}


def compare(baseline, current, max_regressions=0):
    if type(max_regressions) is not int or max_regressions < 0:
        raise ValueError("max regressions must be a nonnegative integer")
    before, after = _report(baseline), _report(current)
    if baseline["datasetHash"] != current["datasetHash"] or before.keys() != after.keys():
        raise ValueError("Comparison requires the same task contracts and case IDs")
    regressions, improvements = [], []
    for key in sorted(before):
        old, new = before[key], after[key]
        if (old["passed"] and not new["passed"]) or new["score"] < old["score"] - 1e-12:
            regressions.append(key)
        if (not old["passed"] and new["passed"]) or new["score"] > old["score"] + 1e-12:
            improvements.append(key)
    return {"protocol": PROTOCOL, "kind": "comparison", "total": len(before),
            "regressions": regressions, "improvements": improvements,
            "maxRegressions": max_regressions, "gatePassed": len(regressions) <= max_regressions}
