# 04 - Explainability and Gap Flagging (Day 4, Sep 25)

**Goal:** Show *why* a gap may exist, and flag gaps automatically with deterministic rules.

## Tasks

- [ ] **4.1 SHAP overall**
  - TreeExplainer for gradient boosting; LinearExplainer for logistic regression.
  - Sample up to 500 test rows to keep runtime low.
  - Output top 10 features by mean absolute SHAP value to `shap_summary.json`.
- [ ] **4.2 SHAP bar plot**
  - Save `shap_bar.png` (a simple, readable plot).
- [ ] **4.3 SHAP per group (stretch)**
  - Top 5 features per group; note features whose importance differs a lot between groups.
  - **Cut this first if time is short.**
- [ ] **4.4 Proxy feature check**
  - For each top feature, compute its correlation (or mutual information) with the sensitive column.
  - Flag features that may act as proxies for the sensitive attribute.
- [ ] **4.5 Deterministic gap flagging**
  - Rules, not LLM judgment:

| Condition | Severity |
|---|---|
| gap >= 0.10 | HIGH |
| 0.05 <= gap < 0.10 | MEDIUM |
| gap < 0.05 | LOW / OK |

  - Also flag: any group with n < 30, and any group with recall of null.
  - Output `flags.json`:

```json
{
  "flags": [
    {"metric": "equal_opportunity", "gap": 0.14, "severity": "HIGH",
     "worse_group": "Female", "better_group": "Male"}
  ],
  "warnings": ["Group 'X' has only 22 samples"]
}
```

- [ ] **4.6 Threshold configurability**
  - Read thresholds from `config.json` with the defaults above.

## Honest-Language Rules

- Say "the model performs worse for X on metric Y", not "the model is biased/discriminatory".
- Note that fairness metrics can conflict; satisfying one may worsen another.
- Note that SHAP shows model behavior, not causation.

## Done When

`flags.json` correctly lists the largest gap with the worse and better group, and `shap_summary.json` plus the plot exist.
