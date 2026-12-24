# Task 07 - UI and Deployment (Day 6, Sep 27, afternoon)

**Read first:** `00-master-context.md`, `docs/06-ui-deploy.md`
**Depends on:** Task 06 complete

## Goal

A public URL where a non-technical user uploads a CSV and gets the report, with the agent's repair loop visible live.

## Build

1. `ui/app.py` (Streamlit or Gradio; pick one and stay with it)
   - Upload CSV (size limit 50 MB, CSV only)
   - Mode selector: **Train for me** / **Bring your own predictions** (predictions mode appears only after Task 06b is done)
   - Dropdowns for target and sensitive column populated from the file's columns; in predictions mode also the prediction column, optional score column, positive-class label, and a required checkbox: "These predictions come from data the model was not trained on"
   - Show a data preview of 5 rows and a validation summary (binary target? group sizes?)
   - "Run audit" button
   - **Live progress panel** streaming `run_log.json` events: step name, attempt, success or failure, and error snippet, so viewers see the agent fail and repair
   - Result tabs: Summary, Group Metrics, Explainability, Mitigation, Full Report
   - Download buttons: `report.md`, `report.html`, raw JSON bundle (zip)
   - A visible privacy note: data is processed in an isolated sandbox and deleted after the run
2. `Dockerfile` and start command. Secrets only via environment variables, never in the image.
3. Deployment on Nebius Serverless Endpoints. Consult the official docs for exact steps; do not guess. Record the steps in `docs/deploy-notes.md`.
4. Long runs: if the UI would block, use a background worker (or Serverless Jobs) and poll for progress.
5. `scripts/prewarm.py`: hits the endpoint so demo day has no cold start.
6. **Demo mode toggle** (`DEMO_MODE=1`): loads a cached successful run for `adult.csv` so the UI can show results instantly if the live service fails.

## Acceptance tests

- [ ] Local run: full flow works with `adult.csv`
- [ ] Non-CSV upload and oversized file are rejected with clear messages
- [ ] A non-binary target shows a friendly error before any compute starts
- [ ] Two consecutive runs do not leak state between them
- [ ] Container builds and runs locally with only environment variables for secrets
- [ ] Public URL works from a different device and network
- [ ] **Sandbox scope on the deployed endpoint (carried forward from Task 01):** confirm whether the deployed endpoint reuses the Task 01 token or provisions a separate service credential for sandbox spawning; if separate, confirm that credential already has the `spawn`/`spawn_disposable` scope (or repeat the manual dashboard fix there). Re-run the equivalent of `scripts/hello_chain.py` against the **deployed** endpoint — not just locally — before marking this task done.
- [ ] Live progress visibly shows at least one repair when the forced-failure flag is set (`FORCE_FIRST_FAILURE=1`), which is your demo trigger
- [ ] Layout is usable at phone width (check with browser dev tools)

## Cuts if behind

Skip the extra charts, skip the threshold sliders, skip Jobs. Never cut the live progress panel or the demo mode.

## Report format when done

Public URL, screenshots of each tab, and the results of the acceptance checklist.
