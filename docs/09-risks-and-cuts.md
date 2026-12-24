# 09 - Risks and Cuts

## Risk Register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Sandbox lacks a needed package (shap, etc.) | Medium | High | Test on Day 1; find a substitute (e.g., permutation importance) |
| 2 | Model writes buggy code repeatedly | High | Medium | Fixed script skeletons, 3-retry repair, template fallback |
| 3 | Model invents numbers in the report | Medium | High | Number validator; only pass JSON facts to the reporter |
| 4 | Reweighting shows no improvement | Medium | High | Report honestly; try threshold adjustment; try a dataset with a clearer gap |
| 5 | Endpoint cold start or timeout on demo day | Medium | High | Pre-warm; Jobs for long runs; recorded backup video |
| 6 | Credits run out | Low | High | Route cheap tasks to Nano; cache plan and profile calls; cap tokens |
| 7 | Deployment problems on Day 6 | Medium | High | Deploy a stub on Day 3 to test the pipeline early |
| 8 | Dataset has no visible gap | Medium | Medium | Preselect a dataset with a known gap; test on Day 1 |
| 9 | Small groups give noisy gaps | Medium | Medium | Show n beside every number; multi-seed range |
| 10 | Scope creep | High | High | Enforce the MVP list; log new ideas as "future work" |
| 11 | Mode B users upload training-set predictions, hiding real gaps | Medium | Medium | Required held-out checkbox; caveat in the report |
| 12 | Mode B takes time from Mode A polish | Medium | High | Mode B is the first item cut; Mode A must be finished first |

## Cut Order (drop in this sequence if behind)

0. **Mode B (bring your own predictions)** - cut this first if Mode A is not fully working by end of Day 5
1. Per-group SHAP
2. Second dataset
3. Extra charts and threshold sliders
4. Serverless Jobs integration
5. HTML report (keep markdown)
6. Proxy feature check

## Never Cut

- Sandbox execution with the repair loop
- Per-group metrics with gaps
- Mitigation before/after
- Number validator
- Live public URL and demo video

## Decision Checkpoints

| When | Question | If no |
|---|---|---|
| End of Day 2 | Does the loop run a baseline end to end? | Use fixed templates and let the model only fill in parameters |
| End of Day 4 | Is a real gap flagged on the demo data? | Switch dataset immediately |
| End of Day 5 | Does mitigation produce a truthful result? | Try threshold adjustment |
| End of Day 6 | Is the public URL working? | Spend Day 7 on deployment, skip the second dataset |

## Ethics and Safety Notes

- Do not upload real patient-identifiable data; use public datasets.
- Do not present fairness results as legal or medical certification.
- Data is processed in isolated sandboxes; state the retention policy clearly.
