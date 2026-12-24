# 00 - Workflow: How It Works

## Big Picture

The system is a **pipeline of stages**, each producing a file that the next stage reads. The agent loop (generate, run, repair) wraps every stage that executes code.

```
Input -> Plan -> [Profile -> Baseline -> Metrics -> Explain -> Mitigate] -> Report
                      (each step = generate, run, repair)
```

**Two input modes** (see `docs/10-input-modes.md`):
- **Mode A, Train for me:** the agent trains baseline models on the CSV (the path shown above).
- **Mode B, Bring your own predictions:** the CSV already holds the model's predictions. The `ingest_predictions` step replaces `baseline`, and SHAP and reweighting are skipped (the model is not available). Threshold adjustment is used instead if scores are supplied.

Both modes write the same `predictions.csv`, so every step after ingestion is shared.

## Stage-by-Stage

### Stage 0: Input
- User uploads a CSV.
- User selects: **target column** (binary outcome), **sensitive column** (e.g., sex, age group), optional feature exclusions.
- Config saved as `config.json`.

### Stage 1: Plan (Planner)
- Nemotron Super/Ultra reads a *data profile* (columns, types, missing values, class balance) and the config.
- Returns a short ordered plan as JSON: steps to run and which metrics to compute.
- Prompt: `prompts/planner.md`.

### Stage 2: Profile
- Generated script inspects the CSV: shape, dtypes, missing rate, target balance, group sizes.
- Output: `profile.json`.
- Sanity checks: target is binary, sensitive column has 2+ groups with enough samples (min 30 per group, otherwise warn).

### Stage 3: Baseline Models (Mode A) or Ingest Predictions (Mode B)
**Mode B:** validate the prediction and score columns, encode labels, and write `predictions.csv` (`y_true`, `y_pred`, `y_prob`, `group`, `row_id`). No model is trained.

**Mode A:**
- Trains logistic regression and gradient boosting with a fixed train/test split (seeded).
- Output: `model_metrics.json`, saved model files.

### Stage 4: Subgroup Metrics
- For each sensitive group: accuracy, recall (TPR), precision, false-positive rate, selection rate.
- Gaps: demographic parity difference, equal opportunity difference (TPR gap), FPR gap.
- Output: `group_metrics.json`.

### Stage 5: Explainability
- SHAP values overall and, if time allows, per group.
- Output: `shap_summary.json` plus a plot image.

### Stage 6: Gap Flagging
- Deterministic rule (not LLM): flag a gap if absolute difference exceeds a threshold (default 0.05 for warnings, 0.10 for high severity).
- Output: `flags.json`.

### Stage 7: Mitigation
- Reweighting: compute sample weights so each group-outcome combination is balanced, retrain, re-evaluate.
- Output: `mitigation_results.json` containing **before** and **after** numbers.

### Stage 8: Report
- Report Writer receives all JSON files and writes a plain-language report.
- Rule: every number must appear in the JSON inputs. A validator script checks this.
- Output: `report.md` and `report.html`.

## The Agent Loop (used in Stages 2-7)

```
attempt = 0
script = Coder.generate(step_description, context)
while attempt < 3:
    result = Sandbox.run(script)
    if result.exit_code == 0 and expected_output_exists(result):
        break
    script = Repair.fix(script, result.stderr, result.stdout)
    attempt += 1
if still failing:
    fall back to the pre-written template for that step
    log the failure in run_log.json
```

**Why the fallback matters:** hardcoded template scripts guarantee the demo finishes even if the model struggles. The model fills in and repairs the details; the skeleton is fixed.

## Data Contracts (files passed between stages)

| File | Written by | Read by |
|---|---|---|
| `config.json` | UI | All |
| `profile.json` | Stage 2 | Planner, Report |
| `model_metrics.json` | Stage 3 | Stage 4, Report |
| `group_metrics.json` | Stage 4 | Stage 6, 7, Report |
| `shap_summary.json` | Stage 5 | Report |
| `flags.json` | Stage 6 | Stage 7, Report |
| `mitigation_results.json` | Stage 7 | Report |
| `predictions.csv` | Stage 3 (either mode) | Stages 4-7 |
| `run_log.json` | Agent loop | UI (show live progress) |
| `report.md/html` | Stage 8 | User |

## Model Routing (credit-friendly)

| Task | Model tier |
|---|---|
| Plan the audit | Super or Ultra |
| Write scripts | Nano or Super |
| Repair errors | Super |
| Write the report | Super or Ultra |

## Sequence Diagram

```
User        UI         Planner     Coder     Sandbox    Reporter
 |  upload   |            |          |          |           |
 |---------->|            |          |          |           |
 |           |--profile-->|          |          |           |
 |           |<---plan----|          |          |           |
 |           |----------------step---->         |           |
 |           |            |          |--script->|           |
 |           |            |          |<-result--|           |
 |           |            |          |(repair if error)     |
 |           |------------------ all JSON ---------------->  |
 |<------------------------ report -------------------------|
```

## Definition of Done (whole system)

A user uploads the demo CSV and, without touching code, gets a report that (a) shows subgroup metrics, (b) flags at least one real gap, (c) shows before/after results of mitigation, and (d) contains only numbers traceable to sandbox output.
