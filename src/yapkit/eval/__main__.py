"""python -m yapkit.eval run CORPUS [--compare silence] [--only speech|calls] [--json out.json] [--md out.md]
                                  [--tag numbers] [--jobs 4] [--baseline] [--update-baseline]"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import MODES, CorpusError, load, markdown, run_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m yapkit.eval", description="yapkit's Indian-call eval.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a corpus folder or file and print the report")
    run.add_argument("corpus", type=Path)
    run.add_argument("--compare", choices=[m for m in MODES if m != "yapkit"], action="append", default=[],
                     help="also run the call cases in this mode")
    run.add_argument("--only", choices=["speech", "calls"], default="")
    run.add_argument("--tag", action="append", default=[], help="only cases with this tag (repeatable)")
    run.add_argument("--jobs", type=int, default=4, help="scripted call cases played at once")
    run.add_argument("--json", type=Path, help="write the full report as JSON")
    run.add_argument("--md", type=Path, help="write the markdown report to a file")
    run.add_argument("--baseline", action="store_true",
                     help="compare with baseline.json in the corpus folder; exit 1 if a passing case now fails")
    run.add_argument("--update-baseline", action="store_true", help="save the cases that pass now as the baseline")
    args = parser.parse_args(argv)

    try:
        cases = load(args.corpus)
    except CorpusError as exc:
        print(f"corpus error: {exc}", file=sys.stderr)
        return 2
    if args.tag:
        if args.update_baseline:
            print("--update-baseline saves every passing case: run it without --tag", file=sys.stderr)
            return 2
        cases = [c for c in cases if set(c.tags) & set(args.tag)]
    baseline_path = (args.corpus if args.corpus.is_dir() else args.corpus.parent) / "baseline.json"
    baseline = None
    if args.baseline:
        if not baseline_path.exists():
            print(f"no baseline at {baseline_path}; run with --update-baseline first", file=sys.stderr)
            return 2
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    def progress(result) -> None:
        mark = "." if result.passed else "F"
        print(mark, end="", file=sys.stderr, flush=True)

    report = asyncio.run(run_cases(cases, modes=("yapkit", *args.compare), only=args.only, jobs=args.jobs,
                                   baseline=baseline, progress=progress))
    print(file=sys.stderr)
    text = markdown(report)
    print(text)
    if args.md:
        args.md.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.update_baseline:
        saved = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
        if "speech" in report:
            saved["speech"] = report["speech"]["passing_ids"]
        if "calls" in report:
            saved["calls"] = report["calls"]["yapkit"]["passing_ids"]
        baseline_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"baseline saved to {baseline_path}", file=sys.stderr)
    return 1 if report.get("regressions") else 0


if __name__ == "__main__":
    sys.exit(main())
