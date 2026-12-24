# Task 09 - Documentation and Submission (Day 8, Sep 29; buffer Sep 30)

**Read first:** `00-master-context.md`, `docs/08-submission.md`
**Depends on:** Task 08 complete

## Goal

A complete, honest, well-presented submission that answers the Potential Impact criterion directly.

## Build

1. `README.md` (final): tagline, problem, audience, solution, architecture diagram, quick start, live URL, demo video link, model usage table (which Nemotron tier for which task, and why), sandbox usage, limitations, future work.
2. **Potential Impact section**: fill the template in `docs/08-submission.md` using **real numbers from an actual run**. Pull them from `outputs/<run_id>/*.json`; do not paste anything from memory. Include:
   - Overall accuracy and the subgroup gap it hides (with n per group)
   - Before/after gap and the accuracy cost, with the seed range
   - Reliability: repair rate and fallback rate from the 10-run test
   - Cost per audit run
3. **Honest limitations**: binary tabular only, one mitigation, fairness metrics can conflict, SHAP shows model behavior not causation, small groups are noisy, results on a dataset do not generalize automatically.
4. `LICENSE`, `.env.example`, `requirements.txt`, `FUTURE.md`.
5. **Final verification**
   - Fresh clone, follow the README quick start, and confirm it works
   - Open the live URL and run a full audit
   - Confirm the demo video link plays
6. Submission form checklist in `docs/08-submission.md`, all boxes ticked.

## Acceptance tests

- [ ] Every number in the Potential Impact section is traceable to a JSON file (list the source file beside each number in a hidden comment or appendix)
- [ ] README quick start works from a fresh clone in under 10 minutes
- [ ] No exaggerated claims; each claim has evidence or is removed
- [ ] The word "bias" appears only in careful phrasing; the report language rules are respected
- [ ] Submitted on Sep 29 with the confirmation saved

## Final rule

If anything in the submission cannot be backed by a real run, remove it. Judges reward specific, verified claims over big ones.

## Report format when done

Submission confirmation, live URL, video URL, and a list of anything that is still a known gap.
