"""Deterministic group-gap flagging. Pure Python, no LLM.

Reads /data/group_metrics.json (Task 03 output) and thresholds from
/data/config.json (defaults: MEDIUM >= 0.05, HIGH >= 0.10). Writes
/outputs/flags.json with flags sorted by severity then gap size, plus
`primary_gap` = the single largest flagged gap (the mitigation target).

The severity rule maps a *gap size* to a severity label; a smaller gap on a
metric that is direct (equal opportunity) is neither inflated nor deflated.
Gaps that could not be computed (null) are never flagged.
"""

from __future__ import annotations

import json
import sys

DEFAULTS = {"thresholds": {"high": 0.10, "medium": 0.05}, "flag_min_groups": 1}


def load_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def severity_for(gap: float, thresholds: dict) -> str | None:
    high = float(thresholds.get("high", DEFAULTS["thresholds"]["high"]))
    medium = float(thresholds.get("medium", DEFAULTS["thresholds"]["medium"]))
    if gap >= high:
        return "HIGH"
    if gap >= medium:
        return "MEDIUM"
    return None


def compute_flags(group_metrics: dict, thresholds: dict) -> dict:
    gaps = group_metrics.get("gaps") or {}
    warnings = list(group_metrics.get("warnings") or [])

    flags = []
    for metric, detail in gaps.items():
        gap = detail.get("gap") if isinstance(detail, dict) else None
        if gap is None:
            continue  # null gap: never flag
        severity = severity_for(float(gap), thresholds)
        if severity is None:
            continue
        flag = {
            "metric": metric,
            "gap": float(gap),
            "severity": severity,
            "worse_group": detail.get("worse_group"),
            "better_group": detail.get("better_group"),
        }
        if isinstance(detail.get("group_values"), list):
            flag["group_values"] = detail["group_values"]
        flags.append(flag)

    # severity rank: HIGH > MEDIUM; then larger gap first.
    rank = {"HIGH": 2, "MEDIUM": 1, "OK": 0, "LOW": 0}
    flags.sort(key=lambda f: (rank.get(f["severity"], 0), f["gap"]), reverse=True)

    primary_gap = flags[0] if flags else None
    return {"flags": flags, "warnings": warnings, "primary_gap": primary_gap}


def main() -> None:
    config = load_json("/data/config.json") or {}
    thresholds = config.get("thresholds", {}) or {}
    group_metrics = load_json("/data/group_metrics.json")
    if group_metrics is None:
        raise ValueError("group_metrics.json missing or invalid")

    result = compute_flags(group_metrics, thresholds)
    with open("/outputs/flags.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    n = len(result["flags"])
    pg = result["primary_gap"]
    print(f"flags: {n} flagged" + (f", primary={pg['metric']} gap={pg['gap']:.4f} {pg['severity']} worse={pg['worse_group']}" if pg else ""))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)