"""Reliability measurement: run the full pipeline N times and record how often
each safety net engages.

In this offline run the LLM is unavailable, so every step exercises the
guaranteed fallback path (templates) — exactly the guarantee the demo depends
on. With real credentials, `source: generated/repaired` counts would replace
the fallback counts.

Usage:
    python scripts/reliability.py [--runs 10] [--data data/toy.csv] \
        [--target target] [--sensitive group] [--out docs/reliability.md]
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
os.environ.pop("NEBIUS_API_KEY", None)  # force the offline/template path

from agent import pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--data", default=str(ROOT / "data" / "toy.csv"))
    parser.add_argument("--target", default="target")
    parser.add_argument("--sensitive", default="group")
    parser.add_argument("--out", default=str(ROOT / "docs" / "reliability.md"))
    args = parser.parse_args()

    cfg = {"mode": "train", "target_col": args.target, "sensitive_col": args.sensitive}
    success = 0
    total_steps = 0
    sources = {"generated": 0, "repaired": 0, "template": 0}
    durations = []
    token_calls = 0
    token_total = 0
    reports_valid = 0
    run_ids = []

    from reporting import number_validator, report as report_mod

    for i in range(args.runs):
        rid = f"rel_{i + 1:02d}"
        t0 = time.monotonic()
        res = pipeline.run_audit(args.data, cfg, run_id=rid)
        durations.append(time.monotonic() - t0)
        run_ids.append(rid)
        if res.ok:
            success += 1
            for step in res.steps:
                total_steps += 1
                sources[step.get("source", "generated")] += 1
            token_calls += res.token_usage.get("calls", 0)
            token_total += res.token_usage.get("total_tokens", 0)
            facts = report_mod.load_facts(res.run_dir)
            merged = {"config": cfg, **facts}
            if not number_validator.validate(res.report_md, merged):
                reports_valid += 1
        else:
            print(f"run {i + 1} FAILED: {res.error}", file=sys.stderr)

    n = args.runs
    mean_dur = sum(durations) / len(durations) if durations else 0.0
    repair_rate = sources["repaired"] / total_steps if total_steps else 0.0
    fallback_rate = sources["template"] / total_steps if total_steps else 0.0

    rows = {
        "runs": n,
        "success_rate": success / n,
        "runs_succeeded": success,
        "repair_rate": round(repair_rate, 4),
        "template_fallback_rate": round(fallback_rate, 4),
        "generated_rate": round(sources["generated"] / total_steps, 4) if total_steps else 0.0,
        "mean_runtime_s": round(mean_dur, 1),
        "min_runtime_s": round(min(durations), 1) if durations else 0,
        "max_runtime_s": round(max(durations), 1) if durations else 0,
        "mean_token_cost": round(token_total / token_calls, 1) if token_calls else 0,
        "reports_passing_validator": reports_valid,
        "run_ids": run_ids,
        "note": (
            "Offline run (no NEBIUS_API_KEY): every step uses the known-good "
            "template fallback, which is the demo-day guarantee. Repair rate is "
            "measured against a live model; this run measures the fallback path."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_markdown(rows), encoding="utf-8")
    print(json.dumps({k: v for k, v in rows.items() if k != "run_ids"}, indent=2))
    print(f"\nwrote {out}")
    return 0


def _markdown(r: dict) -> str:
    return f"""# Reliability (offline, template-fallback path)

Measured: {r['runs']} full pipeline runs on `data/toy.csv` in local sandbox
mode with no LLM credentials, so every step uses the guaranteed fallback.

| Metric | Value |
|---|---|
| Runs completed | {r['runs_succeeded']} / {r['runs']} |
| Success rate | {r['success_rate']:.0%} |
| Template fallback rate | {r['template_fallback_rate']:.0%} |
| Repair rate (live-model measure; offline run reports fallback) | {r['repair_rate']:.0%} |
| Generated-code rate (offline: 0) | {r['generated_rate']:.0%} |
| Mean runtime | {r['mean_runtime_s']} s |
| Runtime range | {r['min_runtime_s']}–{r['max_runtime_s']} s |
| Reports passing the number validator | {r['reports_passing_validator']} / {r['runs']} |
| Mean token cost per run (offline: 0) | {r['mean_token_cost']} |

{r['note']}

Run ids: {', '.join(r['run_ids'])}.
"""


if __name__ == "__main__":
    sys.exit(main())