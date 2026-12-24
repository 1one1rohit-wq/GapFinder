# Task 03 - Metrics Engine (Day 3, Sep 24)

**Read first:** `00-master-context.md`, `docs/03-metrics-engine.md`
**Depends on:** Task 02 complete

## Goal

Correct, independently verified per-group metrics and fairness gaps.

## Build

1. `templates/group_metrics.py`
   - Loads the trained model predictions from the baseline step (or retrains with the same seed and split).
   - Per group: `n`, accuracy, recall (TPR), precision, FPR, selection rate.
   - Gaps: demographic parity difference (selection rate), equal opportunity difference (TPR), FPR difference. Each gap is `max - min` across groups and also records `worse_group` and `better_group`.
   - Guards: a group with zero positives or zero negatives gives `null` for the affected metric plus an entry in `warnings`. Never divide by zero and never emit NaN.
   - Groups with `n < 30` get a warning `unreliable_group`.
2. `templates/baseline.py` update
   - Stratified 70/30 split, `random_state=42`.
   - Sensitive column **excluded from features but kept for evaluation** (configurable in `config.json`). Identifier-like columns excluded via the plan.
   - Saves test-set predictions and probabilities to `/outputs/predictions.csv` (columns: `y_true`, `y_pred`, `y_prob`, `group`, `row_id`) so later steps evaluate the same rows.
3. `tests/test_metrics.py`
   - Independent reference implementation using plain `sklearn.metrics.confusion_matrix` on synthetic data with a **known planted gap**.

## Synthetic test data (build this)

Create `tests/make_synthetic.py` that generates a dataset where group B has a deliberately lower true-positive rate (for example 0.85 vs 0.65) so you know the answer in advance. Use it to prove the engine finds the planted gap within tolerance.

## Acceptance tests

- [ ] Per-group recall and FPR match the reference implementation to 4 decimals
- [ ] The planted gap is detected: `worse_group == "B"` and equal opportunity gap within 0.03 of the planted value
- [ ] A group with all-negative labels returns `null` recall plus a warning, and no NaN appears anywhere in the JSON
- [ ] A group with `n = 20` gets `unreliable_group`
- [ ] Output JSON exactly matches the schema in `docs/03-metrics-engine.md`
- [ ] Runs through `run_step` (generated or template) end to end on the synthetic data
- [ ] Runs on real UCI Adult data (download into `data/adult.csv`); print the per-group table

## Mode B compatibility (design now, wire up in Task 06b)

`group_metrics.py` must read only `predictions.csv` (`y_true`, `y_pred`, `y_prob`, `group`, `row_id`) and must not depend on any trained model object. Test this by running it on a hand-made `predictions.csv` with no baseline step. `y_prob` may be empty in Mode B without scores; AUROC is then reported as `null` with a warning.

## Pitfalls to check explicitly

- Class imbalance: accuracy alone misleads, so always print recall and FPR beside it
- Group labels with different casing or whitespace (`"Male"` vs `"male "`)
- Sensitive column with many rare categories: merge or warn, do not crash

## Report format when done

The per-group table for UCI Adult (sex), the planted-gap test result, and any surprises.
