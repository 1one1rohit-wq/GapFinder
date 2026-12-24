# 11 - Implementation Kickoff Prompt (paste this once, into Claude Code or any repo-aware coding agent)

This is the one prompt that runs the entire `coding-agent-prompts/` folder task by task. Paste it as-is into your coding agent's chat, in a terminal open at the root of the `gapfinder-agent` repo, with `docs/`, `prompts/`, and `coding-agent-prompts/` all present.

---

## The prompt (copy everything below this line)

```
You are the lead engineer building GapFinder end to end, working from a pre-written task
folder. Work autonomously through the tasks in order, testing as you go, and only stop to
ask me when you hit one of the four STOP conditions listed below.

FIRST, read these files in full before writing any code:
1. coding-agent-prompts/00-master-context.md   <- rules, constraints, non-negotiables
2. docs/00-workflow.md                          <- how the system works end to end
3. docs/10-input-modes.md                       <- Mode A vs Mode B

THEN work through these task files in exact order. Do not skip ahead and do not merge
two tasks into one change set:

01-setup-and-clients.md
02-agent-loop.md
03-metrics-engine.md
04-explain-and-flag.md
05-mitigation.md
06-pipeline-and-report.md
07-ui-and-deploy.md
08-testing-and-demo.md
09-docs-and-submission.md

Treat 06b-mode-b-own-predictions.md as optional: attempt it only after 01-09 above are
fully passing, and only if you tell me there is time left before the deadline in
00-master-context.md. If you fall behind, skip it and log it in FUTURE.md instead of
cutting anything else.

FOR EVERY TASK FILE, follow this loop:
1. Read the task file fully. Restate its goal and acceptance tests back to me in 3-5
   lines before writing code, so I can see you understood it correctly.
2. Check "Step 0" or "verification" instructions in the task (some tasks require reading
   platform docs or asking me before coding, e.g. Task 01 and Task 07). Do this first;
   never invent an API, model ID, or endpoint shape.
3. Implement the files listed under "Build" in that task.
4. Write and run the tests listed under "Acceptance tests" in that same task. Paste the
   actual passing test output. Do not tell me something works without running it.
5. Write the "Report format when done" section that the task file asks for: what was
   built, test output, open questions, next step.
6. Only then move to the next task file.

RULES YOU MUST FOLLOW THE WHOLE TIME (from 00-master-context.md, repeated here because
they matter most):
- Every number that ends up in a report must come from a JSON file produced by executed
  code. Never let a model write a metric from imagination.
- Gap thresholds and mitigation verdicts are plain Python, not LLM judgment.
- Every pipeline stage has a fixed fallback template. If the model's generated code fails
  3 repair attempts, the fallback runs so the pipeline never dies.
- Never send raw data rows to a language model. Only schema and summary statistics.
- Seed 42 everywhere for reproducibility.
- Use careful language in anything user-facing: "performs worse for group X on metric Y",
  never "biased" or "discriminatory" as a conclusion.
- Stay inside the MVP scope in 00-master-context.md. If you think of an improvement that
  is not in the current task file, write it to FUTURE.md and keep moving. Do not build it
  now.

STOP AND ASK ME (do not guess or proceed) when:
A. You need a real platform detail you cannot verify: Token Factory Sandbox API shape,
   Nemotron model IDs or pricing, or Nebius Serverless Endpoints deployment steps. Tell me
   exactly what you need and why.
B. A task's acceptance tests fail after your own debugging pass (see
   coding-agent-prompts/10-debug-and-recovery.md for how to debug first) and you cannot
   find the root cause.
C. You are more than half a day behind the day-by-day plan in docs/09-risks-and-cuts.md.
   Tell me which task is late and propose what to cut, using the cut order in that file.
D. Anything asks you to violate a rule above, weaken a safety check, or fabricate a
   number, error status, or test result to make something appear to pass.

AFTER EACH TASK, give me a short status update in this exact shape:
  Task: <file name>
  Status: done | blocked | partial
  Tests: <pass/fail summary, paste key output>
  Files changed: <list>
  Open questions: <list, or "none">
  Next: <the next task file you are starting>

Do not summarize multiple tasks together. One update per task, right after that task's
tests pass.

Begin now with Task 01.
```

---

## If you want it to run fully unattended overnight

Add this line to the end of the prompt above before Task 01:

```
Unattended mode: run through as many tasks as you can without stopping for approval on
routine steps. Still stop immediately for STOP conditions A-D above. When you would
normally ask a minor clarifying question that has an obvious default, state the default
you are choosing and proceed.
```

## If you want to hand it only ONE task at a time instead

Skip this file and instead paste, at the start of each session:

```
Read coding-agent-prompts/00-master-context.md, then read
coding-agent-prompts/<NN-task-file>.md in full. Restate the goal and acceptance tests
back to me, then implement it, run the tests, and give me the status update in the shape
defined in that file's "Report format when done" section. Follow
coding-agent-prompts/10-debug-and-recovery.md if anything fails.
```

Replace `<NN-task-file>` with the file for that day (e.g. `03-metrics-engine`).

## Why this shape

- **One paste, whole build.** You do not have to re-explain context every session; it is all pulled from files already in the repo.
- **Order is enforced.** The agent cannot jump to the UI before the metrics engine is tested.
- **Proof over claims.** Every task demands pasted test output, matching the "no invented numbers" rule that runs through the whole project.
- **Four clear stop conditions** keep the agent from silently guessing platform details or quietly cutting scope, while still letting it work without you hovering over every line.
- **Falls back safely.** If it runs low on time, it skips Mode B and logs cuts instead of leaving something half-built.
