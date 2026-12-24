# Task 04 - Explainability and Gap Flagging (Day 4, Sep 25)

**Read first:** `00-master-context.md`, `docs/04-explainability.md`
**Depends on:** Task 03 complete

## Goal

Show why a gap might exist, and flag gaps with deterministic rules.

## Build

1. `templates/explain.py`
   - TreeExplainer for gradient boosting, LinearExplainer for logistic regression.
   - Sample at most 500 test rows (seeded) to bound runtime.
   - Output `shap_summary.json`: top 10 features by mean absolute SHAP, with the values.
   - Save `shap_bar.png` (clean, labeled, readable on a phone screen).
   - **Proxy check:** for each top feature, compute association with the sensitive column (correlation for numeric, Cramer's V or mutual information for categorical). Flag features above 0.3 as `possible_proxy`.
   - Stretch (skip if behind): per-group top 5 features.
2. `templates/flag.py` (pure Python, no LLM)
   - Reads `group_metrics.json` and thresholds from `config.json` (defaults: MEDIUM at 0.05, HIGH at 0.10).
   - Output `flags.json` with `flags` (metric, gap, severity, worse_group, better_group) and `warnings` (small groups, null metrics).
   - Sorted by severity then gap size. Also states `primary_gap`: the single largest flagged gap, which the mitigation step targets.
3. If `shap` is unavailable in the sandbox, implement permutation importance instead and record the change in `docs/platform-notes.md`.

## Acceptance tests

- [ ] On the synthetic planted-gap data, `flags.json` marks equal opportunity as HIGH with the correct worse group
- [ ] Threshold edge cases: gap of exactly 0.05 is MEDIUM, 0.049 is OK, 0.10 is HIGH
- [ ] `primary_gap` is the largest gap
- [ ] Top SHAP features on synthetic data include the feature you planted as important
- [ ] A synthetic proxy feature (correlated 0.8 with the sensitive column) is flagged `possible_proxy`
- [ ] `shap_bar.png` exists, is under 300 KB, and has readable labels (view it and confirm)
- [ ] Runtime on UCI Adult is under 60 seconds for the explain step
- [ ] No language in the outputs claims causation; keep field names neutral (`association`, not `cause`)

## Report format when done

Contents of `flags.json` for UCI Adult, the SHAP plot, proxy findings, runtime.
