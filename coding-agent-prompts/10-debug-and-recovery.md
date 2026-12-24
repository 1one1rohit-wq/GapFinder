# Debug and Recovery Prompt (use any time something breaks)

Paste this when a task fails, a test will not pass, or you are running behind.

```
Stop adding features. We are debugging.

Follow this order:
1. REPRODUCE: give me the exact command and the exact error. If you cannot reproduce it, say so.
2. ISOLATE: find the smallest input or step that fails. Check which stage, which file, which line.
3. HYPOTHESIZE: list at most 3 likely root causes, most likely first, with the evidence for each.
4. TEST ONE AT A TIME: change one thing, rerun, and record the result. No shotgun fixes.
5. FIX THE ROOT CAUSE: no blanket try/except, no hardcoded values to make a test pass, no disabling a test.
6. ADD A REGRESSION TEST for this bug.
7. REPORT: what was wrong, what fixed it, what test now guards it, and whether anything else could be affected.

Rules:
- Never claim it is fixed without pasting the passing output.
- If the cause is in the platform (sandbox, Token Factory, Nebius), say so and show the evidence. Do not work around it silently.
- If we are more than half a day behind the plan in `docs/09-risks-and-cuts.md`, tell me and propose which item to cut, using the cut order in that file.
```

---

# Index of Coding Agent Prompts

| File | Day | Purpose |
|---|---|---|
| `00-master-context.md` | all | Attach to every session; rules, constraints, layout |
| `01-setup-and-clients.md` | 1 | LLM client, sandbox wrapper, hello chain |
| `02-agent-loop.md` | 2 | Generate, run, repair loop with fallbacks |
| `03-metrics-engine.md` | 3 | Per-group metrics and gaps with planted-gap tests |
| `04-explain-and-flag.md` | 4 | SHAP, proxy check, deterministic flags |
| `05-mitigation.md` | 5 | Reweighting, multi-seed before/after, honest verdict |
| `06-pipeline-and-report.md` | 6 am | Planner, pipeline, reporter, number validator |
| `06b-mode-b-own-predictions.md` | 6 (stretch) | Audit a user's own predictions; skip if behind |
| `07-ui-and-deploy.md` | 6 pm | UI, live progress, deployment, demo mode |
| `08-testing-and-demo.md` | 7 | Edge cases, reliability, second dataset, demo assets |
| `09-docs-and-submission.md` | 8 | README, Potential Impact evidence, submit |
| `10-debug-and-recovery.md` | any | Structured debugging when stuck |

## How to use these with a coding agent

1. Start each session by attaching `00-master-context.md` plus the task file for that day.
2. Tell the agent: "Do Task NN. Follow the file exactly, and show test output as proof."
3. Review the agent's report before moving to the next task. Do not stack tasks blindly.
4. If a task is done early, use the spare time on reliability, not new features.

## Why this approach works better than one big prompt

- **Small, testable tasks.** Each ends with acceptance tests the agent can run itself.
- **Ground truth first.** A planted-gap synthetic dataset means you know the right answer before touching real data.
- **No invented facts.** The master file forces the agent to verify platform details instead of guessing.
- **Built-in honesty.** Verdicts are deterministic, the number validator blocks invented figures, and negative results are allowed.
- **Checkpoints.** Each day has a decision point so problems surface early.
