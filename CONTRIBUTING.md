# Contributing to GapFinder

Thank you for considering contributing to **GapFinder**! We welcome bug fixes, fairness-engine enhancements, UI improvements, documentation updates, and tests.

## 1. Development Environment Setup

```bash
git clone https://github.com/kanishkksinghh/GapFinder.git
cd GapFinder

# Using venv + pip
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Or using uv
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Copy environment template for offline local runs
cp .env.example .env             # Windows: copy .env.example .env
```

All tests and CLI audits run completely offline when `SANDBOX_MODE=local` is set (the default in `.env.example`).

## 2. Branch Naming Convention

Use descriptive branch names with one of the following prefixes:

- `feat/<short-description>` — new features or ML/agent capabilities
- `fix/<short-description>` — bug fixes or edge-case hardening
- `docs/<short-description>` — documentation, README, or example updates
- `test/<short-description>` — test coverage or benchmark additions
- `chore/<short-description>` — CI, tooling, or dependency maintenance

## 3. Running Tests & Linting

Before opening a pull request, verify that the full test suite and linter pass:

```bash
# Run the full offline test suite
python -m pytest tests -q

# Run critical lint checks (Ruff)
ruff check --select E9,F63,F7,F82 .
```

To run Ruff linting and formatting automatically before every commit, install the pre-commit hooks defined in `.pre-commit-config.yaml`:

```bash
pip install pre-commit
pre-commit install
```

## 4. Rules for Modifying `templates/*.py` and `StepSpec` Schemas

GapFinder's reliability depends on strict contracts between pipeline stages:

1. **Preserve JSON Output Contracts:** Every template (`profile.py`, `baseline.py`, `ingest_predictions.py`, `group_metrics.py`, `explain.py`, `flag.py`, `mitigate.py`, `threshold_mitigate.py`) writes deterministic JSON/CSV artifacts to `/outputs`. Never rename or remove existing top-level keys without updating `agent/specs.py`, `agent/validate.py`, `reporting/report.py`, and `docs/03-metrics-engine.md`.
2. **Update `StepSpec.post_check`:** If you add or modify nested schema fields, update the corresponding `post_check` validator in `agent/specs.py` so malformed LLM-generated scripts are caught and repaired automatically.
3. **Sandbox Safety Compatibility:** All scripts in `templates/*.py` must pass `agent/code_utils.py` static safety checks (no network imports, no `subprocess`, no `eval`/`exec`, and all file writes confined to `/outputs`).
4. **No `NaN` or `Infinity` in JSON:** Always guard division by zero and serialize undefined metrics as `null` (`None` in Python) with an explanatory warning.
5. **Deterministic Seeding:** Use `random_state=42` (or seeds `42, 43, 44` for multi-seed mitigation) so results remain reproducible across runs.

## 5. Pull Request Checklist

- [ ] Branch is up to date with `main` and follows the branch naming convention.
- [ ] `python -m pytest tests -q` passes with zero failures or skipped assertions.
- [ ] New features or bug fixes include unit/regression tests in `tests/`.
- [ ] Any changes to `templates/*.py` or `StepSpec` are reflected in `agent/specs.py` and `docs/`.
- [ ] No `.env`, API keys, or temporary `outputs/` artifacts are committed.
- [ ] `CHANGELOG.md` or relevant documentation is updated if user-facing behavior changed.
