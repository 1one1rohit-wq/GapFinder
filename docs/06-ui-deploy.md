# 06 - UI, Report, and Deployment (Day 6, Sep 27)

**Goal:** A public URL where a non-technical user uploads a CSV and gets the report.

## Tasks

- [ ] **6.1 UI layout (Streamlit or Gradio)**
  1. Upload CSV.
  2. Mode selector: **Train for me** or **Bring your own predictions**.
  3. Dropdowns: target column, sensitive column. In predictions mode also: prediction column, optional score column, positive-class label, and a checkbox confirming the predictions are from held-out data.
  3. Optional: threshold sliders.
  4. "Run audit" button.
  5. Live progress panel streaming `run_log.json` (this shows the agent writing, failing, and repairing code).
  6. Results tabs: Summary, Group Metrics, Explainability, Mitigation, Full Report.
  7. Download buttons: `report.md`, `report.html`, raw JSON.
- [ ] **6.2 Input validation in the UI**
  - Reject non-CSV and files above a size limit (for example 50 MB).
  - Warn if the target is not binary or a group is too small.
  - Show a privacy notice: data is processed in an isolated sandbox and deleted after the run.
- [ ] **6.3 Report generation**
  - Reporter model receives all JSON outputs and `prompts/reporter.md`.
  - Structure: Headline finding, Model performance, Subgroup results table, Flags, Explanation, Mitigation before/after, Limitations, Reproducibility (seed, model versions).
- [ ] **6.4 Number validator**
  - Script extracts every number from the report and confirms each appears in the JSON inputs (allowing rounding). Reject and regenerate the report if any number is unmatched.
- [ ] **6.5 Charts**
  - Grouped bar chart of recall and FPR by group; before/after gap chart.
- [ ] **6.6 Deploy**
  - Package the app in a container.
  - Deploy on Nebius Serverless Endpoints.
  - Set secrets as environment variables, not in the image.
  - Optional: use Serverless Jobs for the long-running audit so the UI stays responsive.
- [ ] **6.7 Smoke test on the public URL**
  - Full run on the demo dataset from a different device or network.

## Report Skeleton

```
# Fairness Audit Report
## Headline
## 1. Model Performance
## 2. Subgroup Results
## 3. Flagged Gaps
## 4. What Drives the Gap (SHAP)
## 5. Mitigation: Before vs After
## 6. Limitations and Caveats
## 7. Reproducibility
```

## Done When

The public URL completes an end-to-end run on the demo dataset and offers a downloadable report that passes the number validator.

## Cuts If Behind

Skip charts beyond one, skip threshold sliders, and skip the Jobs integration. Keep live progress, since it is your best demo moment.
