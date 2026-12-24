# 01 - Setup (Day 1, Sep 22)

**Goal:** One prompt goes to a Nemotron model on Token Factory, generates code, runs in a sandbox, and returns output.

## Tasks

- [ ] **1.1 Accounts and access**
  - Create/confirm Nebius account and Token Factory access.
  - Generate API keys. Store in `.env` (never commit).
  - Confirm credits and rate limits.
- [ ] **1.2 Model access**
  - Test one call each: Nemotron Nano, Super, Ultra.
  - Note model IDs, latency, and cost per call in `docs/model-notes.md`.
- [ ] **1.3 Sandbox hello world**
  - Create a sandbox, run `print("hello")`, read stdout.
  - Test file upload into the sandbox and file download out.
  - Test `pip install` inside the sandbox; if blocked, find the preinstalled packages list.
- [ ] **1.4 Fixed environment**
  - Required packages: `pandas`, `numpy`, `scikit-learn`, `shap`, `matplotlib`, `fairlearn` (optional).
  - Pin versions in `requirements.txt`.
  - Confirm all import successfully inside the sandbox.
- [ ] **1.5 Project skeleton**
  ```
  gapfinder-agent/
    agent/          # loop, planner, coder, repair
    templates/      # fallback scripts per stage
    data/           # demo CSVs
    outputs/        # per-run results
    ui/             # streamlit or gradio app
    docs/  prompts/
  ```
- [ ] **1.6 Demo dataset chosen**
  - Primary: a public health/clinical dataset with a sensitive attribute.
  - Backup: UCI Adult income (sex, race columns).
  - Download and store under `data/`.

## Environment Variables

```
NEBIUS_API_KEY=...
TOKEN_FACTORY_BASE_URL=...
MODEL_PLANNER=...
MODEL_CODER=...
MODEL_REPAIR=...
MODEL_REPORTER=...
```

## Done When

A Python script sends "write code that prints the mean of [1,2,3]" to the coder model, executes the returned code in the sandbox, and prints `2.0`.

## Common Pitfalls

- Sandbox has no internet: preinstall or bundle dependencies.
- Package missing in sandbox: find a substitute early, since it may force a metric change.
- Model wraps code in markdown fences: strip them in a helper function.
