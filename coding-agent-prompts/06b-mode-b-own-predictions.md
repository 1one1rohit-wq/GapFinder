# Task 06b - Mode B: Bring Your Own Predictions (Day 6, Sep 27; do only after Tasks 01-06 pass)

**Read first:** `00-master-context.md`, `docs/10-input-modes.md`
**Depends on:** Tasks 03 to 06 complete and Mode A working end to end
**Priority:** optional stretch. If you are behind the plan, skip this task and record it in `FUTURE.md`.

## Goal

Let a user audit a model they already have by uploading a CSV that contains the true labels and the model's predictions. Reuse the existing metrics, flagging, and reporting code with minimal new code.

## Build

1. `templates/ingest_predictions.py` (replaces `baseline` in this mode)
   - Reads the uploaded CSV plus config: `target_col`, `pred_col`, optional `score_col`, `sensitive_col`, `positive_label`.
   - Validates per `docs/10-input-modes.md`: binary predictions, matching label sets, scores in [0, 1], no missing values in required columns, non-constant predictions.
   - Encodes labels so the positive class is 1.
   - Writes `/outputs/predictions.csv` with columns `y_true`, `y_pred`, `y_prob` (empty if no scores), `group`, `row_id`.
   - Writes `ingest_report.json` with rows kept and dropped, and any warnings.
2. `templates/threshold_mitigate.py` (only if scores exist)
   - Seeded 30% validation split, 70% evaluation split.
   - Choose per-group thresholds on validation to equalize TPR; evaluate on the 70% only.
   - Output `mitigation_results.json` in the same schema as reweighting, with `method: "threshold_adjustment"` and the same deterministic verdict rule.
   - Include a caveat field: per-group thresholds may raise legal or policy concerns.
3. Planner and pipeline
   - `config.mode` in {"train", "predictions"}.
   - In predictions mode the plan is `profile -> ingest_predictions -> group_metrics -> flag -> [threshold_mitigate]`. Never include `baseline`, `explain`, or `mitigate`.
   - Update `agent/planner.py` validation for the new step names and errors (`prediction_not_binary`).
4. Report
   - Add a "Scope of this audit" section listing every skipped analysis (SHAP, reweighting, AUROC when no scores) with the reason. The number validator must still pass.
   - Add the held-out warning: results reflect only the uploaded predictions and assume they came from data the model was not trained on.
5. UI: enable the mode selector and predictions-mode fields (see Task 07).

## Acceptance tests

- [ ] Synthetic file with planted gap (from Task 03) converted to predictions format: the same gap is detected as in Mode A
- [ ] Mode B metrics equal Mode A metrics when fed the same predictions (compare to 4 decimals)
- [ ] Non-binary prediction column: clear error, no compute
- [ ] Prediction labels as strings ("yes"/"no") with a chosen positive class: encoded correctly, and the report states the positive class
- [ ] No score column: AUROC is `null`, threshold step is skipped, and the report says so
- [ ] With scores: threshold adjustment shrinks the planted gap on the evaluation split; the evaluation rows never overlap the validation rows (assert on `row_id`)
- [ ] Constant predictions produce a degenerate-metrics warning, not a crash and not NaN
- [ ] The report in Mode B contains no SHAP section, no reweighting claim, and lists them under "Scope of this audit"
- [ ] `group_metrics.py` and `flag.py` run unmodified on `predictions.csv` (no model object needed)
- [ ] The number validator passes on a Mode B report

## Honesty checks

- Never imply the tool inspected the user's model. It audited predictions only.
- Never present threshold adjustment as a recommended fix; present it as a diagnostic.
- Do not run reweighting or SHAP in this mode under any configuration.

## Report format when done

Mode A vs Mode B metric comparison on the same data, the list of skipped analyses as shown in the report, and validation error messages for three bad inputs.
