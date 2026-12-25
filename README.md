# GapFinder

**Find the hidden gap in your model. Then test whether the fix works.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-170%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://docs.astral.sh/ruff/)

> An autonomous tabular ML fairness-auditing agent that writes and repairs its own analysis code in an isolated sandbox, explains drivers with SHAP, applies a mitigation, and reports **measured** before/after evidence—with every number verified against executed JSON output.

---

## Problem Statement & Why GapFinder

Teams routinely ship binary classifiers judged by a single headline number—overall accuracy. Yet a model can score **86%+ overall** while silently underperforming for a specific subgroup:

- **Equal-Opportunity Gap:** One group's true-positive rate (recall) is substantially lower than another's, meaning the model misses positive cases for that cohort.
- **Demographic-Parity Gap:** One group is predicted positive far less often than another, even when base rates are comparable.

Fairness auditing is often skipped because it requires specialist knowledge, custom boilerplate, and follow-through. **GapFinder** removes all three barriers:

1. **No specialist knowledge:** Upload a CSV, pick a target and sensitive column, and get an actionable audit report.
2. **Self-healing sandboxed execution:** An LLM agent writes analysis scripts, runs them inside an isolated sandbox, and repairs its own errors (falling back to deterministic templates if retries exhaust).
3. **Zero-hallucination number validation:** Every number in the final `report.md` is extracted by [`reporting/number_validator.py`](reporting/number_validator.py) and checked against sandbox-produced JSON files. If an LLM fabricates or misquotes a metric, the report is regenerated or replaced by a deterministic template report.
4. **Closed-loop mitigation:** GapFinder does not stop at detection—it applies a mitigation, re-evaluates on the **exact same untouched test rows**, and reports both the gap reduction and the honest accuracy cost or metric conflicts.

---

## Architecture

```
 CSV + Config (Mode A or Mode B)
       │
       ▼
 [Planner] ──────────────────────────────► Audit Plan (JSON)
       │
       ▼
 [Coder] ────────────────────────────────► Python Script
       │
       ▼
 [Sandbox (Contree Remote / Local)] ─────► stdout / stderr / JSON & PNG artifacts
       │                     ▲
       │ error / schema fail │ repaired script (max 3 retries)
       └──────► [Repair Loop]┘ (falls back to known-good templates/*.py)
       │
       ▼
 [Deterministic Metrics & Gap Detector] ─► [SHAP + Proxy Check] ─► [3-Seed Mitigation]
       │
       ▼
 [Reporter] ──► [Number Validator] ──────► report.md (0 unmatched numbers)
       │
       ▼
 [FastAPI + SSE Web UI / CLI / ZIP Bundle]
```

---

## Key Features

- **Mode A ("Train for me"):** Given features, target, and sensitive column, trains Logistic Regression and Gradient Boosting on a seeded 70/30 split (`random_state=42`), keeps the best model by AUROC (excluding the sensitive attribute from training features), and runs the full audit pipeline.
- **Mode B ("Bring your own predictions"):** Given true labels, predictions, and optional probability scores, audits your existing model without seeing its weights—skipping SHAP/reweighting and offering per-group threshold adjustment when scores are provided.
- **Self-Healing Agent Loop + Template Fallback:** Each pipeline stage runs through `agent/loop.py` (`generate → static safety check → sandbox → deep StepSpec post-check → repair up to 3x → template fallback`), logging every attempt to `run_log.json`.
- **SHAP & Proxy Detection:** Computes top-10 feature attributions (`TreeExplainer` / `LinearExplainer`, with permutation-importance fallback) and flags features with correlation or Cramér's V > 0.3 against the sensitive column as `possible_proxy`.
- **Multi-Seed Reweighting & Threshold Adjustment:** Computes inverse-probability sample weights $w(g, y) = P(g)P(y)/P(g,y)$ across seeds `42, 43, 44`, reporting mean and min–max range alongside a deterministic verdict (`improved`, `mixed`, or `no_improvement`).
- **Zero-Hallucination Number Validator:** Cross-checks every numeric token and percentage in `report.md` against run JSON artifacts.

---

## Benchmark Results (UCI Adult)

Measured end-to-end on the **UCI Adult** dataset (`target=income`, `sensitive=sex`, `n = 48,842`, 70/30 seeded split, Gradient Boosting selected). All values below are directly traceable to [`outputs/adult_full/`](outputs/adult_full/):

### Baseline Subgroup Audit (`group_metrics.json`)

| Metric | Overall | Female (`n = 4,917`) | Male (`n = 9,736`) | Gap (`max − min`) | Severity |
|---|---:|---:|---:|---:|---|
| **Accuracy** | **86.7%** | 93.2% | 83.4% | — | — |
| **AUROC** | **91.9%** | — | — | — | — |
| **Recall (TPR)** | — | 48.9% | 60.9% | **0.120** (Equal Opportunity) | **HIGH** |
| **Selection Rate** | — | 6.5% | 23.2% | **0.167** (Demographic Parity) | **HIGH** |
| **False Positive Rate** | — | 1.2% | 6.7% | **0.055** (FPR Difference) | **MEDIUM** |

### 3-Seed Reweighting Mitigation (`mitigation_results.json`, seeds `42, 43, 44`)

| Metric | Before (Mean) | After (Mean) | Change | Outcome |
|---|---:|---:|---:|---|
| **Demographic Parity Gap** | 0.165 | 0.080 | **−51.6%** | Primary gap shrank |
| **Overall Accuracy** | 86.6% | 85.9% | **−0.7 pts** | Honest accuracy cost |
| **Equal Opportunity Gap** | 0.091 | 0.157 | **+0.066** | Widened (fairness conflict) |
| **Deterministic Verdict** | — | — | — | **`mixed`** |

---

## Quickstart

### 1. Installation

Using `pip`:
```bash
git clone https://github.com/kanishkksinghh/GapFinder.git
cd GapFinder
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or using `uv`:
```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Run Offline Local Audit (No API Keys Required)

```bash
# Linux / macOS
export SANDBOX_MODE=local
python scripts/run_audit.py data/toy.csv --target target --sensitive group --run-id my_run

# Windows PowerShell
$env:SANDBOX_MODE="local"
python scripts/run_audit.py data/toy.csv --target target --sensitive group --run-id my_run
```

The validated report is written to `outputs/my_run/report.md`.

To try **Mode B ("Bring your own predictions")** offline on the included pre-scored example [`data/mode_b_example.csv`](data/mode_b_example.csv):

```bash
python scripts/run_audit.py data/mode_b_example.csv \
    --mode predictions --target y_true --sensitive group \
    --pred pred --score score --run-id mode_b_demo
```

See [`docs/10-input-modes.md`](docs/10-input-modes.md) for the full Mode B walkthrough and `Scope of this audit` output.

### 3. Launch the Interactive Web UI

```bash
# Optional: preload cached demo results instantly
export DEMO_MODE=1               # PowerShell: $env:DEMO_MODE="1"
python scripts/run_ui.py --port 8000
```
Open `http://127.0.0.1:8000/` in your browser to upload CSVs, watch live stage/repair progress over SSE, inspect charts, and download the audit ZIP bundle.

ZIP downloads are available from running, results, and report views. Downloads
preserve the current page and live event stream; packaging runs in a worker
thread and leaves artifacts unchanged. A ZIP requested during an active audit
contains the files available when packaged, so download again after completion
for the final bundle. Errors appear inline and can be retried. The browser
buffers the archive as a Blob before offering it for download.

In agentic mode, each repair attempt includes a collapsible, syntax-highlighted
unified diff against the original Coder script (attempt 0). Diffs remain available
in results and after SSE reconnects. The optional `script_diff` field in
`run_log.json` contains normalized Python with string/number literals redacted
and comments removed; no input files or sandbox output are added to this field.
Literal-only changes may therefore show no visible differences. Missing, invalid,
or oversized scripts show an unavailable message; large diffs are truncated.
Template-only runs and older logs continue to display without diff panels.

### 4. Run Live Agentic Mode (Nebius Token Factory + Contree)

```bash
cp .env.example .env             # Fill in NEBIUS_API_KEY and NEBIUS_PROJECT_ID
python scripts/run_audit.py data/credit.csv --target default --sensitive sex --agentic --run-id live_credit
```

### Per-stage usage and costs

Each attempt in `run_log.json` now includes disjoint prompt/completion token
counts, estimated USD cost and latency, plus `stage_totals` covering all attempts
of that stage. The final **Reproducibility & Cost** table includes planning and
report generation, along with the audit stages. The reporter's own calls are
included after generation finishes. Parallel stage durations overlap and must
not be added to infer total run wall time.

Set `LLM_PRICING_JSON` to a JSON map from exact model IDs (including purpose
overrides) to `prompt_per_million` and `completion_per_million` USD rates; see
`.env.example` for the format. The supplied rates are saved with each call in
`usage.json` for reproducibility. Missing or invalid pricing is **unknown**,
not free. Template-only stages record zero tokens and zero model cost. Missing
API token counts also display as unknown. Sandbox charges are not estimated.

### 5. Run the Test Suite

```bash
python -m pytest tests -q
```

---

## Repository Structure

| Path | Description |
|---|---|
| [`agent/`](agent/) | Core agent loop (`loop.py`), planner, coder, repair, LLM client, Contree/local sandbox, static safety checks (`code_utils.py`), and `StepSpec` validators |
| [`templates/`](templates/) | Deterministic, known-good stage scripts (`profile.py`, `baseline.py`, `ingest_predictions.py`, `group_metrics.py`, `explain.py`, `flag.py`, `mitigate.py`, `threshold_mitigate.py`) |
| [`reporting/`](reporting/) | Report generation (`report.py`), zero-hallucination `number_validator.py`, and matplotlib charts (`charts.py`) |
| [`ui_server/`](ui_server/) & [`ui/`](ui/) | FastAPI + SSE reactive backend (`ui_server/server.py`), static frontend, and pure UI data/run helpers |
| [`scripts/`](scripts/) | CLI entrypoint (`run_audit.py`), UI launcher (`run_ui.py`), reliability benchmark (`reliability.py`), and sandbox image setup |
| [`tests/`](tests/) | 170+ offline pytest tests including synthetic planted-gap, Mode B, edge-case, and safety-check suites |
| [`outputs/`](outputs/) | Curated reference runs (`outputs/adult_full`, `outputs/live_toy5`) |
| [`docs/`](docs/) | Architecture specs, metrics contracts, platform notes, and reliability benchmarks |

---

## Documentation & Community

- **Workflow & Contracts:** [`docs/00-workflow.md`](docs/00-workflow.md), [`docs/03-metrics-engine.md`](docs/03-metrics-engine.md), [`docs/05-mitigation.md`](docs/05-mitigation.md), [`docs/10-input-modes.md`](docs/10-input-modes.md)
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Security & Privacy:** [`SECURITY.md`](SECURITY.md)
- **Code of Conduct:** [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **License:** [MIT](LICENSE)
