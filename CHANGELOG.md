# Changelog

All notable changes to **GapFinder** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Keep the current view and SSE connection intact when downloading audit ZIPs. Fetch downloads as Blobs, package ZIPs off the event loop, and stream bounded chunks without modifying run artifacts or state.

### Changed
- Persist per-stage prompt/completion tokens, model cost estimates and latency in `run_log.json`, including repair and reporter calls. Render a traceable Reproducibility & Cost report table with configurable per-model USD rates and strict cell validation.

### Added
- Structured, exact search/replace repair responses with atomic application and one automatic full-script fallback. Repaired scripts pass the existing static safety check before sandbox execution.

## [0.1.0] - 2026-10-26

### Added
- **Agentic Audit Loop (`agent/`):** Planner → Coder → Sandbox → Repair (up to 3 retries) → deterministic Template fallback (`agent/loop.py`, `agent/planner.py`, `agent/coder.py`, `agent/repair.py`, `agent/specs.py`).
- **Two Input Modes (`templates/`):**
  - **Mode A (Train for me):** Trains Logistic Regression and Gradient Boosting on a seeded 70/30 split, selects the best model by AUROC, runs SHAP + proxy-feature detection, flags gaps, and tests 3-seed reweighting (`42, 43, 44`).
  - **Mode B (Bring your own predictions):** Audits pre-computed predictions and optional probability scores with per-group threshold adjustment fallback and explicit scope reporting.
- **Zero-Hallucination Number Validator (`reporting/number_validator.py`):** Verifies every numeric claim in LLM-generated reports against sandbox-produced JSON artifacts, falling back to a deterministic template report on mismatch.
- **Static Sandbox Safety Checks (`agent/code_utils.py`, `agent/sandbox.py`):** Blocks network imports, subprocess calls, dynamic execution, and writes outside `/outputs`; supports both remote Contree sandboxes and offline `SANDBOX_MODE=local`.
- **Reactive Web UI (`ui_server/server.py`, `scripts/run_ui.py`):** FastAPI + Server-Sent Events (SSE) live pipeline progress viewer, charts, and ZIP artifact download.
- **UCI Adult Benchmark (`outputs/adult_full`):** Verified 86.7% overall accuracy, 0.120 equal-opportunity gap, 0.167 demographic-parity gap, and 3-seed reweighting trade-offs (`-51%` demographic parity at `-0.7` accuracy points, `mixed` verdict).
- **Offline Test Suite (`tests/`):** 170 pytest tests covering safety checks, local sandbox, repair/template loop, scikit-learn metric parity, planted-gap detection, Mode B, edge cases, and UI helpers.
