# Demo Video Script (target 2–3 minutes)

Record at 1080p. Keep a backup video of a successful run. Zoom in on numbers.

## 0:00–0:20 — The problem
> "A loan model can look excellent overall — 87% accurate — while silently
> under-serving one group. Finding that gap normally takes a specialist and a
> day of custom code. GapFinder does it in minutes and then checks whether a
> fix actually works."

Visual: headline stat from `outputs/<run_id>/report.md` on screen.

## 0:20–0:40 — Upload and configure
> "I'll upload the UCI Adult dataset, pick the target column, income, and the
> sensitive column, sex."

Visual: file uploader, dropdowns, **Run audit** button.

## 0:40–1:20 — Live agent loop (the money shot)
> "GapFinder's agent now plans the audit, writes Python, and runs it in an
> isolated sandbox. When a script fails, it reads the error and repairs itself."

Visual: live progress panel. Use `FORCE_FIRST_FAILURE=1` so the panel shows a
real failure → repair transition.

## 1:20–1:50 — The report
> "Overall accuracy is 86.7%. But recall for Female applicants is 48.9% versus
> 60.9% for Male — an equal-opportunity gap of 0.120, flagged HIGH. The
> explanation shows which features drive the model, and which may be proxies
> for the sensitive column."

Visual: Subgroup Results tab, Flagged Gaps, SHAP bar chart.

## 1:50–2:20 — Mitigation before/after
> "GapFinder then retrains with reweighting and re-measures on the same test
> rows. The gap shrinks — at a measured accuracy cost. You see the honest
> trade-off: what the fix gains and what it costs."

Visual: Mitigation tab before/after table + chart.

## 2:20–2:40 — Impact and honesty
> "Every number in that report is traceable to the sandbox output — nothing is
> invented. Limitations are stated plainly: one dataset, one mitigation, no
> causal claims."

Visual: Limitations section; close with tagline.

## Close-up shots to include
- The repair loop error → repaired transition (best demo moment).
- The per-group table with `n` beside every number.
- The accuracy cost line in the mitigation section.
- The download buttons (`report.md`, zip).

## Fallbacks
- If live service fails: switch to `DEMO_MODE=1` (cached run).
- If shap is slow: the report still works via permutation importance.