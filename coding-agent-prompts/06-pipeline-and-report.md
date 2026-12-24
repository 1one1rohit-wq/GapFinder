# Task 06 - Planner, Reporter, and Number Validator (Day 6, Sep 27, morning)

**Read first:** `00-master-context.md`, `prompts/planner.md`, `prompts/reporter.md`
**Depends on:** Task 05 complete

## Goal

Wire the whole pipeline end to end: profile -> plan -> steps -> report, with a hard guarantee that report numbers are traceable.

## Build

1. `agent/planner.py`
   - Input: `profile.json` + `config.json`. Output: validated JSON plan.
   - Allowed steps: profile, baseline, group_metrics, explain, flag, mitigate.
   - On invalid JSON, retry once, then use the default plan.
   - Handles `target_not_binary` and `single_group` errors by returning a clear message to the UI.
2. `agent/pipeline.py`
   - `run_audit(csv_path, config) -> RunResult` executes the plan through `run_step`, writes everything to `outputs/<run_id>/`, and emits progress events (a callback or generator) for the UI.
3. `reporting/report.py`
   - Sends only the JSON facts to the reporter model.
   - Then runs the number validator (below).
   - Fallback: `template_report()` fills a fixed markdown template directly from JSON with no LLM, used if validation fails twice.
4. `reporting/number_validator.py`
   - Extract all numbers from the report text (ints, decimals, percentages).
   - Build the allowed set from all input JSON values (with rounding to 3 decimals and percentage conversion).
   - Allow: section numbers, years, seed values, and counts of groups. Keep this allowlist explicit and small.
   - Return `unmatched: list[str]`. Empty means valid.
5. Charts (`reporting/charts.py`): recall/FPR by group bar chart; before/after gap chart. Both must be readable on a phone.

## Acceptance tests

- [ ] Full pipeline runs on `adult.csv` with no manual steps and produces `report.md`
- [ ] Number validator catches a planted fake number (add `"accuracy of 99.9%"` to a report; it must be flagged)
- [ ] Validator accepts a correct report (no false positives on the demo run; tune the allowlist if needed)
- [ ] When the reporter is mocked to always invent numbers, the template fallback produces a valid report
- [ ] Report contains: headline, per-group table with n, flags, SHAP drivers, before/after with accuracy cost, limitations, reproducibility
- [ ] The report never uses "biased" or "discriminatory" as a conclusion (add a test that greps for them)
- [ ] Invalid input cases (non-binary target, one group) produce clear errors, not stack traces
- [ ] Total run time and token cost are logged; print them

## Report format when done

The generated `report.md` for UCI Adult, validator result, total runtime and token cost per run.
