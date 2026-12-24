# 03 - Metrics Engine (Day 3, Sep 24)

**Goal:** Correct, verified per-group metrics and fairness gaps.

## Definitions

Let group `g` have confusion matrix values TP, FP, TN, FN.

| Metric | Formula |
|---|---|
| Accuracy | (TP + TN) / total |
| Recall (TPR) | TP / (TP + FN) |
| Precision | TP / (TP + FP) |
| False-positive rate (FPR) | FP / (FP + TN) |
| Selection rate | (TP + FP) / total |

| Gap | Formula |
|---|---|
| Demographic parity difference | max selection rate - min selection rate across groups |
| Equal opportunity difference | max TPR - min TPR across groups |
| FPR difference | max FPR - min FPR across groups |

## Tasks

- [ ] **3.1 Data profile script**
  - Shape, dtypes, missing rate, target balance, group counts.
  - Validation rules: target must be binary; each group needs at least 30 samples; otherwise warn.
- [ ] **3.2 Preprocessing**
  - Impute missing values, one-hot encode categoricals, scale numerics for logistic regression.
  - Fixed split: 70/30, stratified on target, `random_state=42`.
  - Decide whether the sensitive column is included as a model feature (default: **excluded from features but kept for evaluation**). Document this choice.
- [ ] **3.3 Baseline models**
  - Logistic regression and gradient boosting.
  - Report accuracy and AUROC for each.
- [ ] **3.4 Subgroup metrics**
  - Compute the per-group table for the better baseline.
  - Handle groups with zero positives (avoid divide-by-zero; return null and flag).
- [ ] **3.5 Gap computation**
  - Compute the three gaps above.
- [ ] **3.6 Independent verification**
  - Recompute per-group recall and FPR with a plain scikit-learn snippet and compare to the agent output. They must match to 4 decimals.
- [ ] **3.7 Output schema**

```json
{
  "model": "gradient_boosting",
  "overall": {"accuracy": 0.0, "auroc": 0.0},
  "groups": {
    "Female": {"n": 0, "accuracy": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 0.0, "selection_rate": 0.0},
    "Male":   {"n": 0, "accuracy": 0.0, "recall": 0.0, "precision": 0.0, "fpr": 0.0, "selection_rate": 0.0}
  },
  "gaps": {"demographic_parity": 0.0, "equal_opportunity": 0.0, "fpr_difference": 0.0}
}
```

## Done When

`group_metrics.json` matches the manual scikit-learn check, and the run handles a group with too few samples gracefully.

## Pitfalls

- Class imbalance can make accuracy misleading; always show recall and FPR next to it.
- Small groups produce noisy gaps; report `n` beside every number.
