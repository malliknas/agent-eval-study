"""CLI: python -m agent_eval --help."""
import argparse
import html
import json
import sys
from pathlib import Path
from .data import case, label, load_json, load_rows, response, unit
from .metrics import calibration
from .runner import PROTOCOL, compare, evaluate


def save(report, directory):
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=False)
    raw = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (destination / "report.json").write_text(raw, encoding="utf-8")
    # No scripts or external assets; escape all model-controlled strings.
    rows = report.get("rows", [])
    table = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(key, '')))}</td>"
                                     for key in ("id", "passed", "score", "failedChecks", "answer", "expected")) + "</tr>"
                    for row in rows)
    headers = "".join(f"<th>{key}</th>" for key in ("ID", "Passed", "Score", "Failed checks", "Answer", "Expected"))
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Agent evaluation report</title><style>body{font:16px system-ui;margin:2rem;line-height:1.5}'
            'table{border-collapse:collapse;width:100%}td,th{border:1px solid #888;padding:.5rem;text-align:left}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere}td{overflow-wrap:anywhere}</style>'
            '<h1>Agent evaluation report</h1><p>Recorded outputs evaluated against explicit task contracts.</p>'
            + (f"<table><thead><tr>{headers}</tr></thead><tbody>{table}</tbody></table>" if rows else "")
            + '<h2>Complete report</h2><pre>' + html.escape(raw) + '</pre></html>')
    (destination / "report.html").write_text(page, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate recorded agent outputs and compare task-level regressions.")
    commands = parser.add_subparsers(dest="command", required=True)
    ev = commands.add_parser("evaluate")
    ev.add_argument("--cases", nargs="+", required=True)
    ev.add_argument("--responses", required=True)
    ev.add_argument("--output", required=True)
    ev.add_argument("--min-pass-rate", type=float, default=1.0)
    ev.add_argument("--allow-failures", action="store_true")
    cp = commands.add_parser("compare")
    cp.add_argument("--baseline", required=True)
    cp.add_argument("--current", required=True)
    cp.add_argument("--max-regressions", type=int, default=0)
    ca = commands.add_parser("calibrate")
    ca.add_argument("--data", nargs="+", required=True)
    ca.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            unit(args.min_pass_rate, "minimum pass rate")
            report = evaluate(load_rows(args.cases, case), load_rows([args.responses], response), args.min_pass_rate)
            save(report, args.output)
            print(json.dumps(report["summary"], allow_nan=False))
            return 0 if report["gatePassed"] or args.allow_failures else 1
        if args.command == "compare":
            report = compare(load_json(args.baseline), load_json(args.current), args.max_regressions)
            print(json.dumps(report, allow_nan=False))
            return 0 if report["gatePassed"] else 1
        report = {"protocol": PROTOCOL, "kind": "calibration", "summary": calibration(load_rows(args.data, label))}
        save(report, args.output)
        print(json.dumps(report["summary"], allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
