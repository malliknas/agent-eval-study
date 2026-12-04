"""Deterministic answer, retrieval, and agreement measures."""
import math
import re
import unicodedata


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def numeric(value):
    value = value.strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def answer_score(actual, expected, scorer):
    if scorer == "exact":
        return float(normalize(actual) == normalize(expected))
    if scorer == "number":
        left, right = numeric(actual), numeric(expected)
        return float(left is not None and right is not None and
                     math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12))
    if scorer == "token_f1":
        left = set(re.findall(r"\w+", normalize(actual)))
        right = set(re.findall(r"\w+", normalize(expected)))
        if not left or not right:
            return float(left == right)
        return 2 * len(left & right) / (len(left) + len(right))
    raise ValueError("Unknown scorer")


def retrieval(retrieved, relevant):
    if not relevant:
        return {"recall": None, "reciprocalRank": None}
    target = set(relevant)
    rank = next((i for i, doc in enumerate(retrieved, 1) if doc in target), None)
    return {"recall": len(set(retrieved) & target) / len(target),
            "reciprocalRank": 1 / rank if rank else 0.0}


def calibration(rows):
    if not rows:
        raise ValueError("Calibration requires labels")
    tp = sum(r["human"] and r["judge"] for r in rows)
    tn = sum(not r["human"] and not r["judge"] for r in rows)
    fp = sum(not r["human"] and r["judge"] for r in rows)
    fn = sum(r["human"] and not r["judge"] for r in rows)
    n = len(rows)
    agreement = (tp + tn) / n
    chance = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n**2
    return {"count": n, "agreement": agreement,
            "cohenKappa": (agreement - chance) / (1 - chance) if chance < 1 else None,
            "truePositive": tp, "trueNegative": tn, "falsePositive": fp, "falseNegative": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "disagreements": [r["id"] for r in rows if r["human"] != r["judge"]]}
