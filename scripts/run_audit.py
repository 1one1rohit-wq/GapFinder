"""Run a full GapFinder audit from the command line.

Usage:
    python scripts/run_audit.py <data.csv> --target income --sensitive sex \
        [--mode train|predictions] [--pred pred_col] [--score score_col] \
        [--positive_label yes] [--exclude fnlwgt native-country] \
        [--run-id my_run]

Prints the report path, verdict, and token usage. The audit always runs the
sandbox loop; set SANDBOX_MODE=local to use the local emulator (no remote
credentials needed), remote otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="path to the dataset CSV")
    parser.add_argument("--target", required=True)
    parser.add_argument("--sensitive", required=True)
    parser.add_argument("--mode", choices=["train", "predictions"], default="train")
    parser.add_argument("--pred", default=None)
    parser.add_argument("--score", default=None)
    parser.add_argument("--positive_label", default=None)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--demo", action="store_true", help="save report to outputs/demo_latest")
    parser.add_argument("--agentic", action="store_true",
                        help="run the generate->repair->template loop per step "
                             "(default is the fast, deterministic template path)")
    args = parser.parse_args()

    cfg = {
        "mode": args.mode,
        "target_col": args.target,
        "sensitive_col": args.sensitive,
        "exclude_columns": list(args.exclude),
    }
    if args.mode == "predictions":
        cfg.update({"pred_col": args.pred, "score_col": args.score,
                    "positive_label": args.positive_label})

    res = pipeline.run_audit(args.data, cfg, run_id=args.run_id,
                             template_mode=not args.agentic)
    if not res.ok:
        print(f"audit failed: {res.error}", file=sys.stderr)
        return 1

    print(f"run_id:   {res.run_id}")
    print(f"report:   {res.run_dir / 'report.md'}")
    print(f"source:   {res.report_source}")
    print(f"duration: {res.duration_s:.1f}s")
    print(f"tokens:   {res.token_usage}")
    return 0


if __name__ == "__main__":
    sys.exit(main())