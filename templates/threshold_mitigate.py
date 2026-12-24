"""Mode B mitigation: per-group threshold adjustment on a validation split.

Chooses a separate decision threshold per group on a seeded 30% validation
split (of the uploaded predictions) to equalize true-positive rate, then
evaluates on the remaining 70% only. Never tunes and evaluates on the same rows.

Writes mitigation_results.json in the SAME schema as reweighting so the report
and validator need no mode-specific code, with:
  method: "threshold_adjustment"
  caveat: per-group thresholds may raise legal or policy concerns; this is a
          diagnostic, not a recommendation to deploy.

Verdict rule (pure Python, same as reweighting):
  improved         primary gap shrinks >= 20% AND accuracy drops < 3 pts AND
                   no other gap worsens by > 0.02
  mixed            gap shrinks but the accuracy cost / another gap fails
  no_improvement   otherwise
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
DEFAULT_MIN_N = 30

warnings: list[str] = []


def load_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# --------------------------------------------------------------------------
# Per-group metrics (same engine as group_metrics.py / mitigate.py).
# --------------------------------------------------------------------------

def _as_float(value):
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def compute_group_metrics(preds: pd.DataFrame, min_n: int = DEFAULT_MIN_N) -> dict:
    local_warnings: list[str] = []
    y_true = preds["y_true"].astype(int)
    y_pred = preds["y_pred"].astype(int)
    overall_acc = float((y_true == y_pred).mean())

    auroc = None
    if "y_prob" in preds.columns and preds["y_prob"].notna().any():
        prob = preds["y_prob"].astype(float)
        mask = prob.notna()
        if mask.sum() >= 2 and len(pd.unique(y_true[mask])) == 2:
            try:
                auroc = float(roc_auc_score(y_true[mask], prob[mask]))
            except ValueError as exc:
                local_warnings.append(f"auroc unavailable: {exc}")
        else:
            local_warnings.append("auroc unavailable: too few rows with valid probabilities")
    overall = {"accuracy": _as_float(overall_acc), "auroc": auroc}

    groups: dict[str, dict] = {}
    for group, df in preds.groupby("group", sort=True):
        g = str(group)
        n = int(len(df))
        yt = df["y_true"].astype(int)
        yp = df["y_pred"].astype(int)
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        groups[g] = {
            "n": n,
            "accuracy": _as_float((tp + tn) / n) if n else None,
            "recall": _as_float(tp / (tp + fn)) if (tp + fn) else None,
            "precision": _as_float(tp / (tp + fp)) if (tp + fp) else None,
            "fpr": _as_float(fp / (fp + tn)) if (fp + tn) else None,
            "selection_rate": _as_float((tp + fp) / n) if n else None,
        }
        if n < min_n:
            local_warnings.append(f"unreliable_group: group {g!r} has n={n} (<{min_n})")
        if (tp + fn) == 0:
            local_warnings.append(f"group {g!r} has no positives; recall is null")
        if (fp + tn) == 0:
            local_warnings.append(f"group {g!r} has no negatives; fpr is null")

    worse_is_higher = {"demographic_parity": False, "equal_opportunity": False, "fpr_difference": True}

    def _gap(key, label, higher_is_worse):
        vals = {g: m[key] for g, m in groups.items() if m[key] is not None}
        if len(vals) < 2:
            local_warnings.append(f"{label}: not computed ({len(vals)} usable group(s))")
            return {"gap": None, "worse_group": None, "better_group": None}
        higher = max(vals, key=vals.get)
        lower = min(vals, key=vals.get)
        worse, better = (higher, lower) if higher_is_worse else (lower, higher)
        return {"gap": _as_float(vals[higher] - vals[lower]), "worse_group": worse,
                "better_group": better}

    gaps = {
        "demographic_parity": _gap("selection_rate", "demographic parity", False),
        "equal_opportunity": _gap("recall", "equal opportunity", False),
        "fpr_difference": _gap("fpr", "false-positive rate", True),
    }
    return {"overall": overall, "groups": groups, "gaps": gaps, "warnings": local_warnings}


def _metric_vector(metrics: dict) -> dict:
    return {
        "accuracy": metrics["overall"]["accuracy"],
        "auroc": metrics["overall"]["auroc"],
        "equal_opportunity": metrics["gaps"]["equal_opportunity"]["gap"],
        "demographic_parity": metrics["gaps"]["demographic_parity"]["gap"],
        "fpr_difference": metrics["gaps"]["fpr_difference"]["gap"],
    }


GAP_METRICS = ("equal_opportunity", "demographic_parity", "fpr_difference")


def verdict_for(before: dict, after: dict, primary_gap: str | None) -> str:
    if primary_gap is None or before.get(primary_gap) is None or after.get(primary_gap) is None:
        return "no_improvement"
    gap_before = before[primary_gap]
    gap_after = after[primary_gap]
    if gap_before <= 0:
        return "no_improvement"
    shrunk = gap_after < gap_before
    shrunk_20 = shrunk and (gap_before - gap_after) / gap_before >= 0.20
    acc_ok = True
    if before.get("accuracy") is not None and after.get("accuracy") is not None:
        acc_ok = (before["accuracy"] - after["accuracy"]) < 0.03
    other_worsened = any(
        before.get(m) is not None and after.get(m) is not None and after[m] - before[m] > 0.02
        for m in GAP_METRICS if m != primary_gap)
    if shrunk_20 and acc_ok and not other_worsened:
        return "improved"
    if shrunk:
        return "mixed"
    return "no_improvement"


# --------------------------------------------------------------------------
# Threshold selection
# --------------------------------------------------------------------------

def group_tpr(y_true: np.ndarray, hits: np.ndarray) -> float | None:
    pos = int((y_true == 1).sum())
    if pos == 0:
        return None
    return float(((y_true == 1) & hits).sum()) / pos


def group_fpr(y_true: np.ndarray, hits: np.ndarray) -> float | None:
    neg = int((y_true == 0).sum())
    if neg == 0:
        return None
    return float(((y_true == 0) & hits).sum()) / neg


VALID_OBJECTIVES = ("equal_opportunity", "equalized_odds")


def select_thresholds(
    y_true,
    prob,
    groups,
    objective: str = "equal_opportunity",
) -> dict[str, float]:
    """Per-group threshold selection on validation rows.

    - ``equal_opportunity``: brings validation TPR close to the mean TPR.
    - ``equalized_odds``: jointly minimizes ``|TPR - target_TPR| + |FPR - target_FPR|``.
    """
    obj = (objective or "equal_opportunity").strip().lower()
    if obj not in VALID_OBJECTIVES:
        warnings.append(f"unknown mitigation_objective {obj!r}; falling back to equal_opportunity")
        obj = "equal_opportunity"

    default_tpr: dict[str, float] = {}
    default_fpr: dict[str, float] = {}
    for g in np.unique(groups):
        m = groups == g
        hits = prob[m] >= 0.5
        tpr = group_tpr(y_true[m], hits)
        if tpr is not None:
            default_tpr[str(g)] = tpr
        fpr = group_fpr(y_true[m], hits)
        if fpr is not None:
            default_fpr[str(g)] = fpr
    target_tpr = float(np.mean(list(default_tpr.values()))) if default_tpr else 0.5
    target_fpr = float(np.mean(list(default_fpr.values()))) if default_fpr else 0.0

    grid = np.linspace(0.01, 0.99, 99)
    thresholds: dict[str, float] = {}
    for g in np.unique(groups):
        m = groups == g
        has_pos = (y_true[m] == 1).sum() > 0
        has_neg = (y_true[m] == 0).sum() > 0
        if obj == "equal_opportunity" and not has_pos:
            warnings.append(f"group {g!r} has no positives on validation; threshold kept at 0.5")
            thresholds[str(g)] = 0.5
            continue
        if obj == "equalized_odds" and not has_pos and not has_neg:
            warnings.append(f"group {g!r} has no usable rows on validation; threshold kept at 0.5")
            thresholds[str(g)] = 0.5
            continue

        best_t, best_err = 0.5, 1e9
        for t in grid:
            hits = prob[m] >= t
            tpr = group_tpr(y_true[m], hits)
            if obj == "equal_opportunity":
                if tpr is None:
                    continue
                err = abs(tpr - target_tpr)
            else:
                fpr = group_fpr(y_true[m], hits)
                err = (abs(tpr - target_tpr) if tpr is not None else 0.0) + (
                    abs(fpr - target_fpr) if fpr is not None else 0.0
                )
            if err < best_err:
                best_t, best_err = t, err
        thresholds[str(g)] = round(float(best_t), 4)
    return thresholds


def split_and_adjust(
    preds: pd.DataFrame,
    seed: int = SEED,
    objective: str = "equal_opportunity",
):
    """Seed-42 30/70 validation/evaluation split + per-group thresholds.

    Returns (thresholds, val_idx, ev_idx). The validation rows are the 30% used
    to pick thresholds; evaluation rows are the untouched 70%."""
    y_true = preds["y_true"].astype(int).to_numpy()
    prob = preds["y_prob"].astype(float).to_numpy()
    groups = preds["group"].astype(str).to_numpy()

    val_idx, ev_idx = train_test_split(
        np.arange(len(preds)), test_size=0.3, stratify=y_true, random_state=seed)
    thresholds = select_thresholds(
        y_true[val_idx], prob[val_idx], groups[val_idx], objective=objective
    )
    return thresholds, val_idx, ev_idx


def main() -> None:
    config = load_json("/data/config.json") or {}
    min_n = int(config.get("min_n", DEFAULT_MIN_N) or DEFAULT_MIN_N)
    preds = pd.read_csv("/data/predictions.csv")

    if "y_prob" not in preds.columns or preds["y_prob"].isna().all():
        # no scores: threshold adjustment is impossible -> report as skipped
        result = {
            "method": "threshold_adjustment",
            "primary_gap": None,
            "before": {}, "after": {}, "delta": {}, "seed_range": {},
            "accuracy_cost": None,
            "verdict": "no_improvement",
            "warnings": ["threshold_adjustment skipped: no score column supplied"],
            "caveat": "per-group thresholds may raise legal or policy concerns; "
                      "presented as a diagnostic, not a deployment recommendation.",
        }
        with open("/outputs/mitigation_results.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print("threshold_mitigate: skipped (no scores)")
        return

    flags = load_json("/data/flags.json") or {}
    primary = None
    if isinstance(flags.get("primary_gap"), dict):
        primary = flags["primary_gap"].get("metric")

    objective = (config.get("mitigation_objective") or "equal_opportunity").strip().lower()
    thresholds, val_idx, ev_idx = split_and_adjust(preds, objective=objective)

    ev = preds.iloc[ev_idx].reset_index(drop=True)
    ev_groups = ev["group"].astype(str).to_numpy()
    ev_prob = ev["y_prob"].astype(float).to_numpy()
    ev_true = ev["y_true"].astype(int).to_numpy()

    preds_before = pd.DataFrame({
        "y_true": ev_true, "y_pred": ev["y_pred"].astype(int).to_numpy(),
        "y_prob": ev_prob, "group": ev_groups, "row_id": ev["row_id"].to_numpy()})
    adjusted = np.array([ev_prob[i] >= thresholds[str(g)] for i, g in enumerate(ev_groups)],
                        dtype=int)
    preds_after = pd.DataFrame({
        "y_true": ev_true, "y_pred": adjusted, "y_prob": ev_prob,
        "group": ev_groups, "row_id": ev["row_id"].to_numpy()})

    before = _metric_vector(compute_group_metrics(preds_before, min_n))
    after = _metric_vector(compute_group_metrics(preds_after, min_n))
    delta = {m: (after[m] - before[m] if after[m] is not None and before[m] is not None else None)
             for m in before}

    result = {
        "method": "threshold_adjustment",
        "objective": objective if objective in VALID_OBJECTIVES else "equal_opportunity",
        "primary_gap": primary,
        "before": before,
        "after": after,
        "delta": delta,
        "seed_range": {"before": {m: ([before[m], before[m]] if before[m] is not None else None) for m in before},
                       "after": {m: ([after[m], after[m]] if after[m] is not None else None) for m in after},
                       "delta": {m: ([delta[m]] if delta[m] is not None else None) for m in delta}},
        "accuracy_cost": (round(before["accuracy"] - after["accuracy"], 6)
                          if before["accuracy"] is not None and after["accuracy"] is not None else None),
        "verdict": verdict_for(before, after, primary),
        "warnings": warnings,
        "thresholds": thresholds,
        "caveat": "per-group thresholds may raise legal or policy concerns; "
                  "presented as a diagnostic, not a deployment recommendation.",
    }
    with open("/outputs/mitigation_results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"threshold_mitigate: verdict={result['verdict']} "
          f"eq {before.get('equal_opportunity')} -> {after.get('equal_opportunity')} "
          f"thresholds={thresholds}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)
