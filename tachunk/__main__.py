# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""One command line for every step.

python -m tachunk fetch     download the FinQA files (once) and check their SHA-256
python -m tachunk run       every chunker at every budget -> results/<embedder>/*.json
python -m tachunk compare   paired statistics -> results/comparisons.json
python -m tachunk report    print the README tables
python -m tachunk all       run, compare, report
python -m tachunk smoke     a tiny run of every step into output-smoke/ (for CI)
"""

import argparse
import json
from pathlib import Path

from tachunk import settings


def check_smoke(out: Path) -> None:
    """Every share in the smoke results must lie between 0 and 1."""
    files = list((out).rglob("*.json"))
    if not files:
        raise SystemExit("the smoke run wrote no result files")
    checked = 0
    for path in files:
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, dict) or "per_question" not in result:
            continue
        for metric, values in result["per_question"].items():
            if not all(0 <= v <= 1 for v in values):
                raise SystemExit(f"{path}: {metric} has a value outside 0 to 1")
        checked += 1
    if checked == 0:
        raise SystemExit("the smoke run wrote no configuration results")
    print(f"smoke run: {checked} configurations, all per-question values between 0 and 1")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tachunk")
    parser.add_argument("command", choices=["fetch", "run", "compare", "report", "all", "smoke"])
    parser.add_argument("--embedder", default=settings.DEFAULT_EMBEDDER, choices=[e.key for e in settings.EMBEDDERS])
    parser.add_argument("--chunkers", nargs="*", default=list(settings.CHUNKERS), choices=settings.CHUNKERS)
    parser.add_argument("--budgets", nargs="*", type=int, default=list(settings.BUDGETS))
    parser.add_argument("--out", default=settings.RESULTS_DIR)
    args = parser.parse_args()

    from tachunk import compare, report, run
    from tachunk.fetch import fetch_file, fetch_split

    out = Path(args.out)
    cache = Path(settings.CACHE_DIR)
    if args.command == "fetch":
        for split in settings.SPLITS:
            print(fetch_split(split, cache))
        print(fetch_file(*settings.FINQA_LICENCE_FILE, cache))
    elif args.command in ("run", "all"):
        run.run(args.embedder, tuple(args.chunkers), tuple(args.budgets), out, cache)
        if args.command == "all":
            compare.run(out, args.embedder)
            report.main(out, args.embedder)
    elif args.command == "compare":
        compare.run(out, args.embedder)
    elif args.command == "report":
        report.main(out, args.embedder)
    elif args.command == "smoke":
        smoke = Path(settings.SMOKE_DIR)
        run.run(args.embedder, tuple(args.chunkers), tuple(args.budgets), smoke, cache, smoke=True)
        compare.run(smoke, args.embedder)
        report.main(smoke, args.embedder)
        check_smoke(smoke)


if __name__ == "__main__":
    main()
