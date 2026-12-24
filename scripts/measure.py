"""Measure pipeline stage timing, token usage, and model routing.

Usage:
    python scripts/measure.py data/adult.csv --target income --sensitive sex \
        [--exclude fnlwgt] [--run-id run_measure]

Runs the pipeline with SANDBOX_MODE=local (real LLM codegen + local emulator
compute) and prints per-stage wall-clock, total tokens, call count, and the
nano/super/ultra routing ratio.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("SANDBOX_MODE", "local")

from agent import llm, pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="path to the dataset CSV")
    parser.add_argument("--target", required=True)
    parser.add_argument("--sensitive", required=True)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    cfg = {
        "mode": "train",
        "target_col": args.target,
        "sensitive_col": args.sensitive,
        "exclude_columns": list(args.exclude),
    }

    stage_times: dict[str, float] = {}
    order: list[str] = []
    started_by: dict[str, float] = {}
    t_run_start = time.monotonic()

    def on_event(ev: dict) -> None:
        etype = ev.get("type")
        if etype == "step_start":
            started_by[ev["step"]] = time.monotonic()
            if ev["step"] not in order:
                order.append(ev["step"])
        elif etype == "step_end":
            stage_times[ev["step"]] = time.monotonic() - started_by.get(ev["step"], t_run_start)
        elif etype == "plan":
            for s in ev.get("steps", []):
                if s not in order:
                    order.append(s)
        elif etype == "report_start":
            started_by["report"] = time.monotonic()
        elif etype == "report_end":
            stage_times["report"] = time.monotonic() - started_by.get("report", t_run_start)

    res = pipeline.run_audit(args.data, cfg, run_id=args.run_id, on_event=on_event)

    print(f"\n=== run {res.run_id} ok={res.ok} ===")
    if not res.ok:
        print("error:", res.error)
    for s in order:
        if s in stage_times:
            print(f"  {s:<16} {stage_times[s]:7.2f}s")
    if "report" in stage_times:
        print(f"  {'report':<16} {stage_times['report']:7.2f}s")
    print(f"  {'TOTAL':<16} {res.duration_s:7.2f}s (wall, incl LLM+compute)")
    print(f"  report_source: {res.report_source}")
    print(f"  token_usage:   {res.token_usage}")

    usage = llm.load_usage(res.run_id)
    from collections import Counter
    tiers = Counter(e.get("tier") for e in usage)
    models = Counter(e.get("model") for e in usage)
    total_tok = sum(int((e.get("usage") or {}).get("total_tokens") or 0) for e in usage)
    print(f"  llm_calls:     {len(usage)}  (tier ratio: {dict(tiers)})")
    print(f"  models:        {dict(models)}")
    print(f"  total_tokens:  {total_tok}")
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())