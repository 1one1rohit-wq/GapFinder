"""Gap Map metrics and AI audit explanations.

Two responsibilities:

1. `compute_gap_map` reads the run's real predictions.csv (y_true, y_pred,
   y_prob, group) and computes the extended per-group metric matrix — the
   static group_metrics.json only carries selection rate / recall / precision /
   fpr, so the interactive Gap Map derives the full set (TPR, FPR, FNR, AUROC,
   statistical parity difference, disparate impact, equalized odds) from the
   same validated predictions file. No metric is ever faked.

2. Explanation generation. `generate_explanation` passes a compact, aggregated
   summary of the real audit results to the LLM and, on any failure, returns a
   deterministic `template_explanation` that also reads real numbers. The core
   fairness audit never requires an API key.
"""

from __future__ import annotations

import math
import os

import pandas as pd

from agent import llm


# --------------------------------------------------------------------------
# Gap Map metric computation
# --------------------------------------------------------------------------

def _safe(v):
    """None-safe finite float."""
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _rates(sub: pd.DataFrame, with_auroc: bool) -> dict:
    yt = sub["y_true"].astype(int)
    yp = sub["y_pred"].astype(int)
    n = int(len(sub))
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    out = {
        "n": n,
        "selection_rate": _safe((tp + fp) / n) if n else None,
        "tpr": _safe(tp / (tp + fn)) if (tp + fn) else None,
        "fpr": _safe(fp / (fp + tn)) if (fp + tn) else None,
        "fnr": _safe(fn / (fn + tp)) if (fn + tp) else None,
        "tnr": _safe(tn / (tn + fp)) if (tn + fp) else None,
    }
    auroc = None
    if with_auroc and "y_prob" in sub.columns and sub["y_prob"].notna().any():
        prob = sub["y_prob"].astype(float)
        mask = prob.notna()
        if mask.sum() >= 2 and yt[mask].nunique() == 2:
            try:
                from sklearn.metrics import roc_auc_score  # local import keeps startup fast
                auroc = _safe(roc_auc_score(yt[mask], prob[mask]))
            except Exception:
                auroc = None
    out["auroc"] = auroc
    return out


def compute_gap_map(preds: pd.DataFrame, *, min_n: int = 30) -> dict:
    """Per-group rates and the metrics available for the interactive Gap Map."""
    if not {"y_true", "y_pred", "group"}.issubset(preds.columns):
        raise ValueError("predictions.csv missing required columns (y_true, y_pred, group)")
    has_auroc = "y_prob" in preds.columns and preds["y_prob"].notna().any()
    groups: dict[str, dict] = {}
    for g, sub in preds.groupby("group", sort=True):
        key = str(g)
        groups[key] = _rates(sub, has_auroc)
        groups[key]["unreliable"] = groups[key]["n"] < min_n
    return {"groups": groups, "has_auroc": has_auroc, "min_n": min_n}


_METRIC_LABELS = {
    "selection_rate": "Positive prediction rate",
    "tpr": "True positive rate (recall)",
    "fpr": "False positive rate",
    "fnr": "False negative rate",
    "auroc": "AUROC",
    "statistical_parity": "Statistical parity difference",
    "disparate_impact": "Disparate impact ratio",
    "equal_opportunity": "Equal opportunity difference",
    "fpr_difference": "False-positive rate difference",
    "equalized_odds": "Equalized odds difference",
}

_METRIC_INTERP = {
    "selection_rate": "Share of rows the model predicted as the positive class.",
    "tpr": "Share of true positives the model caught.",
    "fpr": "Share of true negatives the model mislabelled as positive.",
    "fnr": "Share of true positives the model missed.",
    "auroc": "Ranking quality (0.5 = random, 1.0 = perfect).",
    "statistical_parity": "Selection rate minus the reference group's selection rate.",
    "disparate_impact": "Selection rate divided by the reference group's selection rate.",
    "equal_opportunity": "TPR minus the reference group's TPR.",
    "fpr_difference": "FPR minus the reference group's FPR.",
    "equalized_odds": "Average of |TPR diff| and |FPR diff| vs the reference group.",
}

_RATE_METRICS = ("selection_rate", "tpr", "fpr", "fnr", "auroc")


def metric_matrix(groups: dict, metrics: list[str], ref_group: str | None, mode: str) -> pd.DataFrame:
    """Build a group x metric matrix. mode in {'raw','diff'}.

    - raw: cell = the group's own value for rate metrics, or 0 for diff
      metrics (diff metrics need a reference, so raw is not defined for them).
    - diff: for rate metrics, value - reference value; for diff metrics,
      group's comparison to reference; disparate_impact is a ratio.
    """
    labels = [g for g in groups.keys()]
    rows: dict[str, list] = {}
    for g in labels:
        row = []
        for m in metrics:
            if m == "disparate_impact":
                base = groups[g].get("selection_rate")
                if mode == "diff" and ref_group and ref_group in groups:
                    ref = groups[ref_group].get("selection_rate")
                    val = (base / ref) if (base is not None and ref) else None
                else:
                    val = base
            elif m in _RATE_METRICS:
                val = groups[g].get(m)
                if mode == "diff" and ref_group and ref_group in groups and val is not None:
                    ref = groups[ref_group].get(m)
                    if ref is not None:
                        val = val - ref
            else:  # comparison metric computed in diff mode
                if mode == "diff" and ref_group and ref_group in groups:
                    if m == "statistical_parity":
                        base, ref = groups[g].get("selection_rate"), groups[ref_group].get("selection_rate")
                        val = (base - ref) if (base is not None and ref is not None) else None
                    elif m == "equal_opportunity":
                        base, ref = groups[g].get("tpr"), groups[ref_group].get("tpr")
                        val = (base - ref) if (base is not None and ref is not None) else None
                    elif m == "fpr_difference":
                        base, ref = groups[g].get("fpr"), groups[ref_group].get("fpr")
                        val = (base - ref) if (base is not None and ref is not None) else None
                    elif m == "equalized_odds":
                        tg, rg = groups[g].get("tpr"), groups[ref_group].get("tpr")
                        fg, fr = groups[g].get("fpr"), groups[ref_group].get("fpr")
                        t = abs(tg - rg) if (tg is not None and rg is not None) else 0.0
                        f = abs(fg - fr) if (fg is not None and fr is not None) else 0.0
                        val = (t + f) / 2 if (tg is not None and rg is not None) or (fg is not None and fr is not None) else None
                    else:
                        val = None
                else:
                    val = None
            row.append(val)
        rows[g] = row
    return pd.DataFrame(rows, index=labels, columns=metrics)


def metric_label(m: str) -> str:
    return _METRIC_LABELS.get(m, m)


def metric_interpretation(m: str) -> str:
    return _METRIC_INTERP.get(m, "")


def metric_unit(m: str) -> str:
    """Display unit for a metric (ratio vs rate vs difference)."""
    if m == "disparate_impact":
        return "ratio"
    if m in _RATE_METRICS:
        return "rate"
    return "difference"


# --------------------------------------------------------------------------
# AI explanation (grounded in real facts, deterministic fallback)
# --------------------------------------------------------------------------

def _fmt_rate(v, nd=1) -> str:
    return "n/a" if v is None else f"{float(v) * 100:.{nd}f}%"


def _fmt_diff(v, nd=3) -> str:
    return "n/a" if v is None else f"{float(v):.{nd}f}"


def _gap_label(metric: str) -> str:
    return {
        "equal_opportunity": "equal opportunity (recall)",
        "demographic_parity": "demographic parity (selection rate)",
        "fpr_difference": "false-positive rate",
    }.get(metric, metric)


def template_explanation(facts: dict, config: dict | None = None) -> str:
    """Deterministic, metric-grounded explanation. No LLM involved."""
    gm = facts.get("group_metrics") or {}
    flags = facts.get("flags") or {}
    mit = facts.get("mitigation_results") or {}
    groups = gm.get("groups") or {}
    overall = gm.get("overall") or {}
    mode = (config or {}).get("mode", "train")

    lines: list[str] = []

    # 1. Executive summary
    acc = overall.get("accuracy")
    primary = flags.get("primary_gap") or {}
    if primary:
        summary = (
            f"The audit measured {_fmt_rate(acc)} overall accuracy across "
            f"{len(groups)} group(s). The largest flagged gap is "
            f"{_gap_label(primary.get('metric'))} at {_fmt_diff(primary.get('gap'))} "
            f"({primary.get('severity', 'MEDIUM')} severity), where "
            f"{primary.get('worse_group')} trails {primary.get('better_group')}."
        )
    else:
        summary = (
            f"The audit measured {_fmt_rate(acc)} overall accuracy across "
            f"{len(groups)} group(s) and flagged no metric gap above the threshold."
        )
    lines.append("## 1. Executive summary")
    lines.append(summary)
    lines.append("")

    # 2. Key findings
    lines.append("## 2. Key findings")
    fl = flags.get("flags") or []
    if fl:
        for f in fl:
            lines.append(
                f"- **{_gap_label(f.get('metric'))}**: gap {_fmt_diff(f.get('gap'))} "
                f"({f.get('severity')}); worse group {f.get('worse_group')}, better "
                f"group {f.get('better_group')}."
            )
    else:
        lines.append("- No flagged gap above the threshold.")
    for w in (gm.get("warnings") or [])[:3]:
        lines.append(f"- Warning: {w}")
    lines.append("")

    # 3. Group-level disparities
    lines.append("## 3. Group-level disparities")
    lines.append("")
    lines.append("| Group | n | Selection rate | Recall (TPR) | FPR |")
    lines.append("|---|---|---|---|---|")
    for g, m in groups.items():
        note = " ⚠ small group" if m.get("n", 0) < 30 else ""
        lines.append(
            f"| {g} | {m.get('n')} | {_fmt_rate(m.get('selection_rate'))} | "
            f"{_fmt_rate(m.get('recall'))} | {_fmt_rate(m.get('fpr'))} |{note}"
        )
    lines.append("")

    # 4. Issues to investigate
    lines.append("## 4. Potential issues to investigate")
    shap = facts.get("shap_summary") or {}
    proxies = [t for t in (shap.get("top_features") or []) if t.get("possible_proxy")][:3]
    if proxies:
        lines.append("Features associated with the sensitive column may be acting as proxies:")
        for t in proxies:
            lines.append(
                f"- **{t.get('feature')}** (association {t.get('association')})"
            )
    else:
        lines.append(
            "Review the SHAP feature importances and check whether any driving feature "
            "is correlated with the sensitive column."
        )
    lines.append(
        "Also check group sizes: small groups (n < 30) produce noisy estimates."
    )
    lines.append("")

    # 5. Suggested mitigation experiments
    lines.append("## 5. Suggested mitigation experiments")
    if mit and mit.get("method"):
        lines.append(
            f"The run already tested **{mit.get('method')}** (verdict: {mit.get('verdict')}). "
            f"{_fmt_diff(mit.get('accuracy_cost'))} accuracy cost was recorded."
        )
    if mode == "predictions":
        lines.append(
            "This is a bring-your-own-predictions audit, so the model itself was not "
            "retrained; reweighting/SHAP were skipped by design."
        )
    else:
        lines.append(
            "A next step is sample reweighting by (group, class) during training, evaluated "
            "on the same held-out set, and comparing the before/after metric set."
        )
    lines.append("")

    # 6. Limitations
    lines.append("## 6. Limitations and uncertainty")
    lines.append(
        "These are observed differences in the evaluated dataset. They do not prove "
        "discrimination or establish a cause. Fairness metrics can conflict, and results "
        "on one dataset do not generalize automatically."
    )
    return "\n".join(lines)


def _explanation_user_prompt(facts: dict, config: dict) -> str:
    gm = facts.get("group_metrics") or {}
    flags = facts.get("flags") or {}
    mit = facts.get("mitigation_results") or {}
    shap = facts.get("shap_summary") or {}
    return (
        "Explain this fairness audit to an ML practitioner who is not a fairness specialist.\n\n"
        "group_metrics.json:\n" + _json(gm) + "\n\n"
        "flags.json:\n" + _json(flags) + "\n\n"
        "shap_summary.json:\n" + _json(shap) + "\n\n"
        "mitigation_results.json:\n" + _json(mit) + "\n\n"
        "config:\n" + _json(config) + "\n\n"
        "Write six sections: '## 1. Executive summary', '## 2. Key findings', "
        "'## 3. Group-level disparities', '## 4. Potential issues to investigate', "
        "'## 5. Suggested mitigation experiments', '## 6. Limitations and uncertainty'.\n"
        "Hard rules:\n"
        "- Use ONLY numbers present in the JSON. Never invent or recompute metrics.\n"
        "- Quote group sample sizes (n).\n"
        "- Say 'observed difference', never 'bias' or 'discrimination' as a conclusion.\n"
        "- Never claim causation.\n"
        "- If a value is missing, say it could not be computed."
    )


def _json(obj) -> str:
    import json
    return json.dumps(obj or {}, indent=2)


def generate_explanation(facts: dict, config: dict | None = None, *, chat=None) -> tuple[str, str]:
    """Return (markdown, source) where source is 'llm' or 'template'.

    Falls back to the deterministic template if no API key is present or the
    LLM call fails. The template always uses real metrics.
    """
    config = config or {}
    has_key = bool(os.getenv("NEBIUS_API_KEY"))
    if not chat and not has_key:
        return template_explanation(facts, config), "template"
    chat_fn = chat or llm.chat
    system = (
        "You write clear, cautious fairness-audit explanations. Use only the numbers "
        "provided. Distinguish observed results from possible causes. Never claim bias "
        "or causation. Always report group sample sizes."
    )
    try:
        user = _explanation_user_prompt(facts, config)
        text = chat_fn("super", system, user, purpose="reporter", max_tokens=1536)
        return text.strip(), "llm"
    except Exception:
        return template_explanation(facts, config), "template"