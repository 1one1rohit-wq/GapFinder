# Fairness Audit Report

## Headline
The audited model reaches 86.7% overall accuracy (AUROC 91.9%) on the test set (2 group(s)). The largest flagged gap is demographic parity (selection rate) at 0.167 (worse group: Female).

## 1. Model Performance
- **logistic_regression**: accuracy 85.1%, AUROC 90.4%
- **gradient_boosting** (best model, used for the audit): accuracy 86.7%, AUROC 91.9%
- Warning: target labels encoded as 0/1: <=50K -> 0, >50K -> 1

## 2. Subgroup Results

| Group | n | Accuracy | Recall (TPR) | Precision | FPR | Selection rate |
|---|---|---|---|---|---|---|
| Female | 4917 | 93.2% | 48.9% | 83.1% | 1.2% | 6.5% |
| Male | 9736 | 83.4% | 60.9% | 79.8% | 6.7% | 23.2% |


## 3. Flagged Gaps
| Metric | Gap | Severity | Worse group | Better group |
|---|---|---|---|---|
| demographic parity (selection rate) | 0.167 | HIGH | Female | Male |
| equal opportunity (recall) | 0.120 | HIGH | Female | Male |
| false-positive rate | 0.055 | MEDIUM | Male | Female |

## 4. What Drives the Gap (SHAP)
- **marital-status_Married-civ-spouse**: importance 1.032, association with the sensitive column 0.430 — possible proxy for the sensitive column
- **age**: importance 0.490, association with the sensitive column 0.061
- **capital-gain**: importance 0.349, association with the sensitive column 0.007
- **hours-per-week**: importance 0.260, association with the sensitive column 0.190
- **education_Bachelors**: importance 0.142, association with the sensitive column 0.039
- **occupation_Exec-managerial**: importance 0.119, association with the sensitive column 0.044
- **occupation_Prof-specialty**: importance 0.117, association with the sensitive column 0.057
- **occupation_Other-service**: importance 0.074, association with the sensitive column 0.144
- **capital-loss**: importance 0.071, association with the sensitive column 0.059
- **education_Masters**: importance 0.065, association with the sensitive column 0.027
- Note: SHAP shows model behavior, not causation.

## 5. Mitigation: Before vs After
Method: **reweighting**. Verdict: **mixed**.

| Metric | Before | After | Change |
|---|---|---|---|
| accuracy | 0.866 | 0.859 | -0.007 |
| equal_opportunity | 0.091 | 0.157 | 0.066 |
| demographic_parity | 0.165 | 0.080 | -0.085 |
| fpr_difference | 0.055 | 0.003 | -0.052 |

Accuracy cost of mitigation: 0.007 percentage points.
Seed range across runs (42, 43, 44) is reported in mitigation_results.json so a single lucky split cannot sell a win.
- Warning: target labels encoded as 0/1: <=50K -> 0, >50K -> 1
- Warning: target labels encoded as 0/1: <=50K -> 0, >50K -> 1
- Warning: target labels encoded as 0/1: <=50K -> 0, >50K -> 1

## 6. Limitations and Caveats
- Fairness metrics can conflict; improving one can worsen another.
- SHAP explains what the model relies on, not why the world works that way.
- One dataset and one mitigation are not a general guarantee.
- Small groups (n < 30) produce noisy estimates.

## 7. Reproducibility
- Random seed: 42 (multi-seed runs 42, 43, 44 for mitigation).
- Split: 70/30 stratified on the target.
- Models: logistic regression and gradient boosting (scikit-learn).
- Sensitive column: sex; target column: income.
- Run date: 2026-09-26.
- Input mode: train for me.
