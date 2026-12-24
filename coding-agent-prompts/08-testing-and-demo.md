# Task 08 - Testing, Hardening, and Demo Assets (Day 7, Sep 28)

**Read first:** `00-master-context.md`, `docs/07-testing-demo.md`, `docs/09-risks-and-cuts.md`
**Depends on:** Task 07 complete

## Goal

Prove it works on more than one dataset, harden the weak spots, and produce the assets for the demo video.

## Build and verify

1. **Second dataset run** (heart disease or German Credit): full pipeline, compare results, and note any code changes needed.
2. **Edge-case suite** (`tests/test_edge_cases.py`):

| Case | Expected |
|---|---|
| Non-binary target | Clear error, no compute |
| Sensitive column with one group | Clear error |
| Group with n < 30 | Warning, metrics marked unreliable |
| Heavy missing values | Imputed, noted in report |
| Column names with spaces or odd characters | Handled |
| Target with string labels ("yes"/"no", "<=50K"/">50K") | Encoded correctly, positive class stated in report |
| Very wide dataset (200+ columns) | Completes or rejects with a clear message |
| Duplicate column names | Handled or rejected clearly |
| Mode B: prediction column not binary | Clear error |
| Mode B: prediction labels differ from target labels | Asks for positive class or errors clearly |
| Mode B: scores outside [0, 1] | Rejected or ignored with a warning |
| Mode B: constant predictions (all 0) | Warning that metrics are degenerate |
| Mode B: no score column | Threshold adjustment and AUROC skipped, and the report says so |

3. **Reliability measurement**: run the full pipeline 10 times on the demo dataset. Record: success rate, repair rate, template fallback rate, mean runtime, mean token cost. Save to `docs/reliability.md`. Report honestly.
4. **Number audit**: manually compare 10 numbers in a report against raw JSON.
5. **Security pass**: no secrets in the repo (`git log -p | grep -i key`), sandbox scripts cannot reach the network, uploaded files are deleted after each run.
6. **Demo assets**
   - `demo/script.md`: the 2 to 3 minute video script with timings (see `docs/07-testing-demo.md`)
   - A cached backup run and screenshots of every UI tab
   - A one-page architecture image (reuse the diagrams in `diagrams/`)

## Acceptance tests

- [ ] All edge cases produce the expected behavior
- [ ] 10-run reliability table exists with real numbers
- [ ] Second dataset completes, and its report passes the number validator
- [ ] Zero unmatched numbers in 10 reports
- [ ] `pytest` passes fully from a clean checkout in one command
- [ ] Cold start test: fresh browser, public URL, complete run

## Decision checkpoint

If reliability is below 8 of 10 clean runs, prioritize fixing the failing step over any new feature, and consider making the templates the default path with the LLM as an enhancer.

## Report format when done

Reliability table, list of bugs found and fixed, remaining known issues (list them honestly for the README).
