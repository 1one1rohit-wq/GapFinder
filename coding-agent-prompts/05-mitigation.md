# Task 05 - Mitigation and Before/After Evidence (Day 5, Sep 26)

**Read first:** `00-master-context.md`, `docs/05-mitigation.md`
**Depends on:** Task 04 complete

## Goal

Apply reweighting, re-measure everything on the same untouched test set, and produce honest before/after evidence. This is the core proof of impact.

## Method

Sample weights from the **training set only**:

```
w(g, y) = P(g) * P(y) / P(g, y)
```

Retrain the same model type with the same seed and hyperparameters using `sample_weight`. Evaluate on the identical test rows from `predictions.csv`.

## Build

1. `templates/mitigate.py`
   - Computes weights; skips and warns on empty group-outcome cells.
   - Retrains, then reuses the exact metric code from Task 03 (import or copy it; do not reimplement differently).
   - Runs with 3 seeds (42, 43, 44) using different train/test splits; reports the **mean and range** of each before/after metric.
   - Output `mitigation_results.json` with `method`, `before`, `after`, `delta`, `seed_range`, `verdict`, `warnings`.
2. Verdict rule (pure Python):
   - `improved`: the primary gap shrinks by at least 20% AND accuracy drops by less than 3 points AND no other gap worsens by more than 0.02
   - `mixed`: the primary gap shrinks but the accuracy cost or another gap fails the above
   - `no_improvement`: otherwise
3. Fallback method: `threshold_adjustment`. Choose per-group thresholds on a **validation split** (never the test set) to equalize TPR. Implement it, but only enable it via config or if reweighting returns `no_improvement`.
4. `tests/test_mitigation.py`

## Acceptance tests

- [ ] Weights computed from the training set only (test by asserting no test row index is used)
- [ ] On synthetic planted-gap data, the equal opportunity gap shrinks after reweighting
- [ ] The evaluation rows are identical before and after (same `row_id` set)
- [ ] With a dataset that has no gap, the verdict is not `improved` (the system must not manufacture wins)
- [ ] Multi-seed range is reported; a single lucky seed cannot produce `improved` on its own if the others disagree (define the rule: use the mean)
- [ ] Empty group-outcome cell is handled without a crash
- [ ] UCI Adult run: print before/after table, verdict, accuracy cost

## Honesty checks

- Never tune anything on the test set.
- If the result is `no_improvement`, the pipeline must say so and continue; a truthful negative result is a valid output.
- The report must include the accuracy cost and any gap that got worse.

## Decision checkpoint (end of Day 5)

If neither method gives a truthful improvement on UCI Adult, try COMPAS or German Credit. Tell the developer before changing the demo dataset.

## Report format when done

Before/after table with seed ranges, the verdict, and the honest trade-off in one sentence.
