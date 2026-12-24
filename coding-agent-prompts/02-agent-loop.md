# Task 02 - Agent Loop: Generate, Run, Repair (Day 2, Sep 23)

**Read first:** `00-master-context.md`, `docs/02-agent-loop.md`, `prompts/coder.md`, `prompts/repair.md`
**Depends on:** Task 01 complete (llm.py, sandbox.py, code_utils.py)

## Goal

A reusable `run_step()` that produces verified output files for any stage, with self-repair and a guaranteed fallback.

## Design (follow exactly)

```python
@dataclass
class StepSpec:
    name: str
    description: str
    input_files: list[str]
    expected_outputs: dict[str, list[str]]   # filename -> required JSON keys
    template_path: str                        # known-good fallback script
    timeout_s: int = 120

def run_step(spec, context, max_retries=3) -> StepResult: ...
```

Flow: generate script -> `is_safe` -> sandbox run -> validate outputs -> on failure repair (max 3) -> on final failure run the template. Every attempt is appended to `run_log.json`.

## Build

1. `agent/loop.py` implementing `run_step` as above.
2. `agent/coder.py`: builds the prompt from `prompts/coder.md` plus the schema and step spec. Sends **schema only**, never data rows.
3. `agent/repair.py`: builds the prompt from `prompts/repair.md`. Includes only the last error (last 30 lines of stderr, 20 of stdout), not the full history.
4. `agent/validate.py`: `validate_outputs(files, expected_outputs)` checks the files exist, parse as JSON, and contain the required keys. Rejects NaN and Infinity values.
5. Run log entry schema:
   `{"step", "attempt", "source": "generated|repaired|template", "ok", "error_snippet", "model", "duration_s", "tokens_in", "tokens_out"}`
6. `templates/profile.py` and `templates/baseline.py`: complete, known-good scripts. These are your ground truth, so write them carefully with guards for missing values and non-binary targets.
7. A tiny demo CSV in `data/toy.csv` (about 200 rows) for fast tests.

## Acceptance tests

- [ ] Happy path: `profile` step runs on `toy.csv` and produces valid `profile.json`
- [ ] Repair path: inject a wrong column name into a generated script (via a test hook); the loop repairs it in 1 to 3 attempts, and `run_log.json` shows `failed -> repaired`
- [ ] Fallback path: mock the coder to always return broken code; after 3 repairs the template runs and the log shows `source: template`
- [ ] Unsafe script (network import) is rejected before reaching the sandbox and counts as a failed attempt
- [ ] Timeout: an infinite loop script is killed and reported, not hung
- [ ] `baseline` step trains both models on the toy data and writes `model_metrics.json` with accuracy and AUROC
- [ ] Unit tests use mocks for `llm.chat` and `sandbox.run` so they run offline and fast; one integration test uses the real services

## Decision checkpoint (end of Day 2)

If the loop cannot run a baseline end to end, switch to **template-first mode**: run the template, and use the model only to adjust parameters (column names, exclusions). Report this to the developer immediately.

## Report format when done

Pasted test output, one real `run_log.json` showing a repair, token usage of the run, open issues.
