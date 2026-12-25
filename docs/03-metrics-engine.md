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
  "overall": {"accuracy": 0.75, "auroc": 0.80},
  "groups": {
    "Female": {"n": 100, "accuracy": 0.75, "recall": 0.50, "precision": 0.70, "fpr": 0.10, "selection_rate": 0.30},
    "Male":   {"n": 100, "accuracy": 0.75, "recall": 0.60, "precision": 0.70, "fpr": 0.40, "selection_rate": 0.40},
    "Other":  {"n": 100, "accuracy": 0.75, "recall": 0.80, "precision": 0.70, "fpr": 0.20, "selection_rate": 0.50}
  },
  "gaps": {
    "demographic_parity": {
      "gap": 0.20,
      "worse_group": "Female",
      "better_group": "Other",
      "group_values": [
        {"group": "Female", "value": 0.30},
        {"group": "Male", "value": 0.40},
        {"group": "Other", "value": 0.50}
      ]
    },
    "equal_opportunity": {
      "gap": 0.30,
      "worse_group": "Female",
      "better_group": "Other",
      "group_values": [
        {"group": "Female", "value": 0.50},
        {"group": "Male", "value": 0.60},
        {"group": "Other", "value": 0.80}
      ]
    },
    "fpr_difference": {
      "gap": 0.30,
      "worse_group": "Male",
      "better_group": "Female",
      "group_values": [
        {"group": "Male", "value": 0.40},
        {"group": "Other", "value": 0.20},
        {"group": "Female", "value": 0.10}
      ]
    }
  }
}
```


### Multi-category subgroup ranking

Each gap retains the backward-compatible `gap`, `worse_group`, and
`better_group` fields. It may also include `group_values`, an optional list
containing every subgroup with a usable value for that metric.

Entries are ordered from worst to best:

- Demographic parity and equal opportunity: ascending metric value.
- FPR difference: descending metric value.
- Equal values use the group name as a deterministic tie-breaker.
- Groups whose metric is undefined are omitted from the ranking.
- If fewer than two usable values exist, the gap and extreme-group fields
  remain null; any available subgroup values may still be included.

The same optional `group_values` metadata is propagated into corresponding
flag entries and displayed in reports. Older data without this field remains
valid.

## Done When

`group_metrics.json` matches the manual scikit-learn check, and the run handles a group with too few samples gracefully.

## Pitfalls

- Class imbalance can make accuracy misleading; always show recall and FPR next to it.
- Small groups produce noisy gaps; report `n` beside every number.
