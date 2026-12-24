# 02 - Agent Loop (Day 2, Sep 23)

**Goal:** A reusable function `run_step(step)` that generates code, runs it in the sandbox, repairs failures, and falls back to a template if needed.

## Design

```python
def run_step(step, context, max_retries=3):
    script = coder.generate(step, context)
    for attempt in range(max_retries + 1):
        result = sandbox.run(script, files=context.files)
        ok = result.exit_code == 0 and all(f in result.files for f in step.expected_outputs)
        log(step, attempt, ok, result)
        if ok:
            return result
        if attempt < max_retries:
            script = repair.fix(script, result.stderr, result.stdout, step)
    return sandbox.run(load_template(step.name))   # fallback
```

## Tasks

- [ ] **2.1 Step spec format**
  - Each step defines: `name`, `description`, `inputs` (files), `expected_outputs` (files), `template_path`.
- [ ] **2.2 Coder wrapper**
  - Calls the coder model with `prompts/coder.md`.
  - Strips markdown fences; rejects empty output.
  - Enforces rules in the prompt: read inputs from `/data`, write outputs as JSON to `/outputs`, fixed random seed, no network calls.
- [ ] **2.3 Sandbox wrapper**
  - Uploads input files, runs script with timeout (e.g., 120 s), collects stdout, stderr, exit code, and output files.
- [ ] **2.4 Repair wrapper**
  - Sends failing script plus stderr to `prompts/repair.md`.
  - Includes only the last error, not the full history, to save tokens.
- [ ] **2.5 Output validation**
  - Check expected files exist and parse as valid JSON with required keys.
- [ ] **2.6 Fallback templates**
  - Write a known-good script for each stage (start with profile and baseline).
- [ ] **2.7 Run log**
  - Append every attempt to `run_log.json`: step, attempt number, success flag, error snippet, model used, duration.
  - The UI will stream this to show the self-repair loop live.
- [ ] **2.8 Forced-failure test**
  - Inject a bug (wrong column name) and confirm the loop repairs it.

## Guardrails

- Hard cap on retries (3) and total steps per run.
- Timeout on every sandbox call.
- Never send the full dataset to the model. Send only profile summaries and schema.

## Done When

The agent trains a baseline on the demo dataset end to end, and the forced-failure test shows a repaired script succeeding on attempt 2 or 3, recorded in `run_log.json`.
