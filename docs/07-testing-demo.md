# 07 - Testing and Demo Video (Day 7, Sep 28)

**Goal:** Prove it works on more than one dataset, fix rough edges, and record a clean demo.

## Testing Tasks

- [ ] **7.1 Second dataset**
  - Run on a different dataset (for example UCI Adult if the first was clinical) to show generality.
- [ ] **7.2 Edge cases**

| Case | Expected behavior |
|---|---|
| Target not binary | Clear error message |
| Sensitive column with 1 group | Clear error message |
| Tiny group (n < 30) | Warning, metrics marked unreliable |
| Missing values everywhere | Imputation works, noted in report |
| Column names with spaces | Handled |
| Large file | Rejected or sampled with notice |

- [ ] **7.3 Agent-loop stress**
  - Run 5 times; record repair rate and fallback rate. Report these honestly.
- [ ] **7.4 Number-validator audit**
  - Manually compare 10 report numbers to raw JSON.
- [ ] **7.5 Cold-start test**
  - Fresh browser, public URL, no prior state.

## Demo Video Plan (target: 2 to 3 minutes)

| Time | Content |
|---|---|
| 0:00-0:20 | The problem: model looks fine overall, hides a subgroup gap. One concrete sentence. |
| 0:20-0:40 | Upload CSV, choose target and sensitive column |
| 0:40-1:20 | Live run: agent writes code, hits an error, repairs it (show the progress panel) |
| 1:20-1:50 | Report: overall accuracy vs the subgroup gap; SHAP drivers |
| 1:50-2:20 | Mitigation: before/after numbers, including the accuracy cost |
| 2:20-2:40 | Impact statement plus limitations, honestly stated |

## Demo Tips

- Do a dry run first; keep a recorded backup of a successful run.
- Pre-warm the endpoint so it does not cold-start on camera.
- Zoom in on the numbers; judges must be able to read them.
- Show the repair loop even if you have to trigger it deliberately.

## Done When

A recorded video under 3 minutes shows the full flow, with the gap and the before/after clearly readable.
