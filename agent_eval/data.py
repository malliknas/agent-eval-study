"""Strict JSONL input validation and reproducible dataset identities."""
import hashlib
import json
import math
from pathlib import Path

MAX_BYTES = 8_000_000


def text(value, name, *, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or len(value) > 20_000:
        raise ValueError(f"{name} must be a nonempty string of at most 20000 characters")
    return value


def strings(value, name):
    if not isinstance(value, list) or len(value) > 100:
        raise ValueError(f"{name} must be a list of at most 100 strings")
    result = [text(item, name) for item in value]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicates")
    return result


def integer(value, name):
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError(f"{name} must be an integer from 0 to 100")
    return value


def unit(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and between zero and one")
    return value


def fields(row, required, optional=()):
    if not isinstance(row, dict) or not set(required) <= row.keys() or row.keys() - set(required) - set(optional):
        raise ValueError(f"Expected fields {required}; optional {optional}")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=_object,
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError(f"Invalid number: {v}")))


def load_json(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Input exceeds 8 MB")
    return parse_json(raw.decode("utf-8-sig"))


def load_rows(paths, validate):
    rows, seen = [], set()
    for path in paths:
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError(f"{Path(path).name}: input exceeds 8 MB")
        for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = validate(parse_json(line))
                if row["id"] in seen:
                    raise ValueError(f"Duplicate ID: {row['id']}")
                seen.add(row["id"])
                rows.append(row)
                if len(rows) > 5000:
                    raise ValueError("At most 5000 rows are supported")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{Path(path).name}:{number}: {exc}") from exc
    if not rows:
        raise ValueError("No input rows")
    return rows


def case(row):
    fields(row, ("id", "prompt", "expected", "scorer"),
           ("threshold", "referenceIds", "requiredCitations", "allowedTools", "maxToolCalls"))
    for name in ("id", "prompt", "expected"):
        text(row[name], name)
    if row["scorer"] not in ("exact", "number", "token_f1"):
        raise ValueError("Unknown scorer")
    result = dict(row)
    result["threshold"] = unit(row.get("threshold", 1), "threshold")
    for name in ("referenceIds", "requiredCitations", "allowedTools"):
        result[name] = strings(row.get(name, []), name)
    result["maxToolCalls"] = integer(row.get("maxToolCalls", 0), "maxToolCalls")
    if set(result["requiredCitations"]) - set(result["referenceIds"]):
        raise ValueError("Required citations must appear in referenceIds")
    if row["scorer"] == "number":
        from .metrics import numeric
        if numeric(row["expected"]) is None:
            raise ValueError("Numeric expected answer must be one finite decimal number")
    if row["scorer"] == "token_f1":
        import re
        from .metrics import normalize
        if not re.search(r"\w", normalize(row["expected"])):
            raise ValueError("Token-F1 expected answer must contain word or number tokens")
    return result


def response(row):
    fields(row, ("id", "answer"), ("retrievedIds", "citations", "toolCalls", "error"))
    text(row["id"], "id")
    text(row["answer"], "answer", empty=True)
    result = dict(row)
    for name in ("retrievedIds", "citations"):
        result[name] = strings(row.get(name, []), name)
    calls = row.get("toolCalls", [])
    if not isinstance(calls, list) or len(calls) > 100:
        raise ValueError("toolCalls must contain at most 100 names")
    result["toolCalls"] = [text(item, "tool name") for item in calls]
    if "error" in row:
        text(row["error"], "error")
    return result


def label(row):
    fields(row, ("id", "human", "judge"))
    text(row["id"], "id")
    if type(row["human"]) is not bool or type(row["judge"]) is not bool:
        raise ValueError("human and judge must be JSON booleans")
    return row


def fingerprint(rows):
    ordered = sorted(rows, key=lambda row: row["id"])
    raw = json.dumps(ordered, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()
