"""SHAP explainability + proxy-feature check for the baseline model.

Rebuilds the model exactly like baseline.py (same preprocessing, same 70/30
seed-42 split, same best-model rule) so the model being explained IS the one
that produced the audited predictions. SHAP runs on at most 500 seeded test
rows. If `shap` is not importable, falls back to scikit-learn permutation
importance and records the choice.

Contains functions for direct use in tests (sample index, association
measures); `/data`-mapped paths only appear inside main().
"""

from __future__ import annotations

import csv as _csv
import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
EXPLAIN_SEED = 20250925
MAX_ROWS = 500

warnings: list[str] = []


def load_config():
    try:
        with open("/data/config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def safe_dtype(series):
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    return series.astype(str)


def to_binary_01(values, warn):
    uniq = pd.unique(values)
    if len(uniq) != 2:
        raise ValueError(f"target must be binary, found {len(uniq)} classes")
    uniq = sorted(pd.Series(uniq).astype(str).tolist())
    mapping = {v: 1 if i == 1 else 0 for i, v in enumerate(uniq)}
    if all(isinstance(v, str) for v in uniq):
        warn.append(f"target labels encoded as 0/1: {uniq[0]} -> 0, {uniq[1]} -> 1")
    return np.array([mapping[str(v)] for v in values], dtype=int)


def build_model_and_data(data_path: str, config: dict):
    """Preprocess + split exactly like baseline.py; returns everything needed."""
    target_col = config.get("target_col", "target") or "target"
    sensitive_col = config.get("sensitive_col", "group") or "group"
    exclude_extra = config.get("exclude_columns", []) or []

    df = pd.read_csv(data_path)
    with open(data_path, "r", encoding="utf-8", errors="replace") as fh:
        raw_header = next(_csv.reader(fh))
    dup_header = [c for c in raw_header if raw_header.count(c) > 1]
    if dup_header:
        raise ValueError(f"duplicate column names are not supported: {dup_header}")
    y = to_binary_01(df[target_col], warnings)
    if sensitive_col not in df.columns:
        sensitive_col = df.select_dtypes(include="object").columns[0]
    groups = df[sensitive_col].astype(str)

    exclude = {"target", "group", "row_id", "id", target_col}
    exclude = exclude | set(exclude_extra)
    if sensitive_col not in exclude:
        exclude.add(sensitive_col)
    feature_cols = [c for c in df.columns if c not in exclude]

    miss_total = int(df[feature_cols].isna().sum().sum())
    if miss_total:
        warnings.append(
            f"imputed {miss_total} missing value(s) in numeric columns with the column median")

    # Track which original column each model column came from (one-hot prefix).
    col_source = {}
    X_all = pd.DataFrame(index=df.index)
    for c in feature_cols:
        s = safe_dtype(df[c])
        if s.dtype == object:
            dummies = pd.get_dummies(s, prefix=c).astype(float)
            for dc in dummies.columns:
                col_source[dc] = c
            X_all = pd.concat([X_all, dummies], axis=1)
        else:
            num = s.fillna(s.median()).astype(float)
            if num.isna().all():  # entirely-missing numeric column
                warnings.append(f"dropped column {c!r}: all values are missing")
                continue
            X_all[c] = num
            col_source[c] = c

    row_ids = df["row_id"].astype(str) if "row_id" in df.columns else df.index.astype(str)
    try:
        Xtr, Xte, ytr, yte, grp_tr, grp_te, rid_tr, rid_te = train_test_split(
            X_all, y, groups, row_ids, test_size=0.3, stratify=y, random_state=SEED
        )
    except ValueError as exc:
        warnings.append(f"stratified split failed ({exc}); using unstratified split")
        Xtr, Xte, ytr, yte, grp_tr, grp_te, rid_tr, rid_te = train_test_split(
            X_all, y, groups, row_ids, test_size=0.3, random_state=SEED
        )

    return {
        "X_train": Xtr, "X_test": Xte, "y_train": ytr, "y_test": yte,
        "groups_test": grp_te.astype(str).reset_index(drop=True),
        "col_source": col_source, "sensitive_col": sensitive_col,
    }


def fit_best_model(Xtr, ytr, Xte, yte):
    models = {}
    lr = Pipeline([("scale", StandardScaler()),
                   ("lr", LogisticRegression(max_iter=2000, random_state=SEED))]).fit(Xtr, ytr)
    gb = GradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr)
    models["logistic_regression"] = lr
    models["gradient_boosting"] = gb
    accs = {n: accuracy_score(yte, m.predict(Xte)) for n, m in models.items()}
    aurocs = {}
    for n, m in models.items():
        try:
            aurocs[n] = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
        except ValueError as exc:
            warnings.append(f"AUROC for {n} unavailable: {exc}")
            aurocs[n] = None

    def score_val(name):
        return aurocs[name] if aurocs[name] is not None else accs[name]

    best = max(models, key=score_val)
    return models[best], best


# --------------------------------------------------------------------------
# Association measures (neutral language; returned as a float, no causation)
# --------------------------------------------------------------------------

def association_numeric_categorical(values: np.ndarray, categories: np.ndarray) -> float:
    """Point-biserial-style |correlation| via ANOVA eta: treats numeric vs binary."""
    cats = pd.Series(categories)
    vals = pd.Series(np.asarray(values, dtype=float))
    if cats.nunique() < 2 or vals.nunique() < 2:
        return 0.0
    try:
        f, p = sp_stats.f_oneway(*[vals[cats == c] for c in cats.unique()])
        n = len(vals)
        k = cats.nunique()
        if f < 0:
            return 0.0
        eta_sq = f * (k - 1) / (f * (k - 1) + n - k) if n > k else 0.0
        return float(np.sqrt(max(0.0, eta_sq)))
    except Exception:
        return 0.0


def association_cat_cat(a: np.ndarray, b: np.ndarray) -> float:
    """Cramer's V between two categorical vectors."""
    table = pd.crosstab(pd.Series(a), pd.Series(b)).to_numpy()
    if table.shape[0] < 2 or table.shape[1] < 2 or table.sum() == 0:
        return 0.0
    n = table.sum()
    try:
        chi2 = sp_stats.chi2_contingency(table, correction=False)[0]
    except Exception:
        return 0.0
    k_min = min(table.shape) - 1
    if k_min == 0:
        return 0.0
    return float(np.sqrt(max(0.0, chi2 / (n * k_min))))


def association_numeric_numeric(a: np.ndarray, b: np.ndarray) -> float:
    m = ~(np.isnan(a) & np.isnan(b))
    a, b = np.asarray(a, float)[m], np.asarray(b, float)[m]
    if len(a) < 5:
        return 0.0
    r, _ = sp_stats.pearsonr(a, b)
    if np.isnan(r):
        return 0.0
    return float(abs(r))


def association_with_sensitive(feature_series, sensitive_series) -> float:
    feat = np.asarray(feature_series)
    sens = np.asarray(sensitive_series)
    if pd.api.types.is_numeric_dtype(feature_series) and pd.api.types.is_numeric_dtype(sensitive_series):
        return association_numeric_numeric(feat, sens)
    if pd.api.types.is_numeric_dtype(feature_series):
        return association_numeric_categorical(feat, sens.astype(str))
    if pd.api.types.is_numeric_dtype(sensitive_series):
        return association_numeric_categorical(sens.astype(float), feat.astype(str))
    return association_cat_cat(feat.astype(str), sens.astype(str))


def _mean_abs_shap(model, X_sample: pd.DataFrame):
    """Return per-column mean |SHAP|, or None if shap is unusable."""
    try:
        import shap
    except Exception as exc:
        warnings.append(f"shap unavailable ({exc}); using permutation importance")
        return None
    try:
        samples = X_sample.to_numpy()
        if isinstance(model, Pipeline) and "lr" in model.named_steps:
            # Linear explainer works in the scaled space; column order is unchanged.
            scaled = model.named_steps["scale"].transform(samples)
            explainer = shap.LinearExplainer(model.named_steps["lr"], scaled)
            values = explainer(scaled)
        else:
            explainer = shap.TreeExplainer(model)
            values = explainer(samples)
        raw = np.asarray(values.values)
        if raw.ndim == 3:
            raw = raw[:, :, 1]
        mean_abs = np.abs(raw).mean(axis=0)
    except Exception as exc:
        warnings.append(f"shap computation failed ({exc}); using permutation importance")
        return None
    return mean_abs


def permutation_importance_fallback(model, Xtr, ytr, Xte, yte, feature_names):
    try:
        res = permutation_importance(model, Xte, yte, n_repeats=5, random_state=EXPLAIN_SEED,
                                     scoring="roc_auc", n_jobs=1)
        return dict(zip(feature_names, res.importances_mean))
    except Exception as exc:
        warnings.append(f"permutation importance failed ({exc}); returning empty summary")
        return {}


def make_summary(best, ctx, importance_map, x_sample: pd.DataFrame, sens_sample) -> dict:
    feature_series = {c: x_sample[c] for c in x_sample.columns}
    cols = [c for c in feature_series if c in importance_map]
    top = sorted(cols, key=lambda c: importance_map[c], reverse=True)[:10]
    top_features = []
    for c in top:
        source = ctx["col_source"].get(c, c)
        assoc = association_with_sensitive(feature_series[c], sens_sample)
        top_features.append({
            "feature": c,
            "source_column": source,
            "value": float(importance_map[c]),
            "association": round(float(assoc), 4),
            "possible_proxy": bool(assoc >= 0.3),
        })
    return {"model": best, "top_features": top_features, "warnings": warnings}


OUT_PNG = "/outputs/shap_bar.png"


def save_bar_plot(top_features, method: str = "shap") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feat = [f["feature"] for f in top_features][::-1]
    val = [f["value"] for f in top_features][::-1]
    colors = ["#c44e52" if f["possible_proxy"] else "#4c78a8" for f in top_features][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=110)
    ax.barh(feat, val, color=colors)
    ax.set_xlabel("Importance (mean |SHAP|)" if method == "shap" else "Importance (permutation)")
    ax.set_title("What most influences the model")
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = load_config()
    csvs = [p for p in glob.glob("/data/*.csv") if "predictions" not in p]
    if len(csvs) != 1:
        raise ValueError(f"expected exactly one dataset CSV in /data, found {csvs}")
    data_path = csvs[0]

    ctx = build_model_and_data(data_path, config)
    model, best = fit_best_model(ctx["X_train"], ctx["y_train"], ctx["X_test"], ctx["y_test"])

    # Sensitive column for proxy check: group labels for the same test rows.
    sens = ctx["groups_test"] if ctx.get("groups_test") is not None else pd.Series(
        np.repeat("?", len(ctx["X_test"])))
    n = len(ctx["X_test"])
    if n > MAX_ROWS:
        rng = np.random.default_rng(EXPLAIN_SEED)
        sample_idx = np.sort(rng.choice(n, size=MAX_ROWS, replace=False))
        X_sample = ctx["X_test"].iloc[sample_idx]
        sens_sample = sens.iloc[sample_idx]
    else:
        X_sample, sens_sample, sample_idx = ctx["X_test"], sens, np.arange(n)

    mean_abs = _mean_abs_shap(model, X_sample)
    method = "shap"
    if mean_abs is not None:
        importance_map = dict(zip(ctx["X_test"].columns, mean_abs))
    else:
        method = "permutation"
        importance_map = permutation_importance_fallback(
            model, ctx["X_train"], ctx["y_train"], ctx["X_test"], ctx["y_test"],
            list(ctx["X_test"].columns))
        if not importance_map:
            raise RuntimeError("explain failed: no importance values")

    summary = make_summary(best, ctx, importance_map, X_sample, sens_sample)
    with open("/outputs/shap_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    if summary["top_features"]:
        save_bar_plot(summary["top_features"], method=method)

    proxies = [f["feature"] for f in summary["top_features"] if f["possible_proxy"]]
    print(f"explain: model={best}, top={summary['top_features'][0]['feature']}"
          f" proxies={proxies if proxies else 'none'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)