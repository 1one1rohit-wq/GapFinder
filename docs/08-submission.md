# 08 - Submission (Day 8, Sep 29; buffer Sep 30)

**Goal:** Submit a complete, honest package with a strong Potential Impact case.

## Checklist

- [x] Public repository with clean README
- [ ] Live URL (Nebius Serverless Endpoint) working
- [ ] Demo video uploaded and linked
- [x] Model usage documented (which Nemotron tier for which task, and why)
- [x] Sandbox usage documented
- [x] `requirements.txt`, `.env.example` (no real keys)
- [x] License file (MIT)
- [ ] Submission form filled and confirmed received

## Potential Impact Section (template)

Answer the criterion directly: *a credible, specific case for a real problem and audience, and a solution that addresses it as demonstrated.*

**Problem.** Applied ML teams ship tabular models judged by overall accuracy. Subgroup gaps go unchecked because auditing needs specialist knowledge and hours of custom code.

**Audience.** Applied ML engineers, clinical-AI researchers, and student teams without a responsible-AI specialist. Hospital review boards and regulators increasingly ask for subgroup evidence.

**Solution.** GapFinder turns a CSV into a subgroup audit in minutes, with self-repairing analysis code executed in isolated sandboxes.

**Evidence from the demo.** (All numbers traceable to `outputs/adult_full/*.json`.)

| Number | Value | Source file |
|---|---|---|
| Overall accuracy | 86.7% | `group_metrics.json` → overall.accuracy |
| AUROC | 91.9% | `group_metrics.json` → overall.auroc |
| Female recall vs Male recall | 48.9% vs 60.9% (n = 4,917 vs 9,736) | `group_metrics.json` → groups |
| Equal-opportunity gap | 0.120, HIGH, worse group Female | `group_metrics.json` → gaps, `flags.json` |
| Demographic-parity gap | 0.167, HIGH, worse group Female | `group_metrics.json` → gaps |
| After reweighting: demographic parity | 0.165 → 0.080 (−51%) | `mitigation_results.json` → before/after |
| After reweighting: accuracy | 86.6% → 85.9% (cost 0.7 pts) | `mitigation_results.json` → before/after/delta/accuracy_cost |
| Equal opportunity after | 0.091 → 0.157 (widened) → verdict **mixed** | `mitigation_results.json` → before/after/verdict |
| Repair loop | 10/10 offline runs succeeded; 100% of steps used the guaranteed template fallback; all 10 reports passed the number validator | `docs/reliability.md` |
| Cost per audit (offline) | 0 tokens (offline run); live cost = Nano/Super usage logged in `outputs/<run_id>/usage.json` | `usage.json` |

**Why it addresses the problem.** It removes each barrier (expertise, time, and follow-through) and closes the loop by testing whether a fix works — and by reporting the honest trade-off (here, a fairness-metric conflict) rather than a manufactured win.

**Honest limitations.** Tabular binary classification only; one mitigation; fairness metrics can conflict; SHAP explains model behavior, not causation; results on one dataset do not generalize automatically.

## Judging Alignment

| Criterion | Where you show it |
|---|---|
| Potential Impact | Real dataset, measured gap, before/after with an honest trade-off |
| Technical execution | Agent loop, sandbox, number validator, template fallback |
| Use of platform | Token Factory models, Sandboxes, Serverless Endpoints/Jobs |
| Demo quality | Live repair loop and readable numbers |

## Final Steps

1. Submit on Sep 29, not Sep 30.
2. Re-open the live URL and run it once more after submission.
3. Keep the backup video link ready.
