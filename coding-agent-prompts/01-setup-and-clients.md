# Task 01 - Setup, LLM Client, and Sandbox Wrapper (Day 1, Sep 22)

**Read first:** `00-master-context.md`, `docs/01-setup.md`

## Goal

Prove the full chain works: prompt goes to a Nemotron model on Token Factory, code comes back, runs in the sandbox, output returns.

## Step 0: verification before coding (do not skip)

Read the official Token Factory and Sandbox documentation (or ask the developer to paste the relevant pages). Write down in `docs/platform-notes.md`:
- Model IDs and base URL for Nano, Super, Ultra
- How to create and run a sandbox, upload files, download files
- Timeouts, memory limits, and network access inside the sandbox
- Which Python packages are preinstalled; whether pip works

If any of this is unknown, **stop and ask**. Do not guess API shapes.

## Build

1. `agent/llm.py`
   - `chat(model_tier, system, user, max_tokens, temperature=0.0) -> str`
   - `model_tier` in {"nano", "super", "ultra"} mapped from environment variables
   - Retries with backoff on 429 and 5xx (max 3). Timeout on every call.
   - Logs token usage per call to `outputs/<run_id>/usage.json` (for the cost report).
2. `agent/sandbox.py`
   - `run(script: str, files: dict[str, bytes], timeout: int = 120) -> SandboxResult`
   - `SandboxResult`: `exit_code`, `stdout`, `stderr`, `files: dict[str, bytes]`, `duration_s`
   - Always cleans up the sandbox, even on exceptions.
3. `agent/code_utils.py`
   - `strip_fences(text)` removes markdown code fences
   - `is_safe(script)` rejects scripts using `requests`, `urllib`, `socket`, `subprocess`, `os.system`, `eval`, `exec`, or writing outside `/outputs`
4. `.env.example`, `requirements.txt` (pinned), `.gitignore` (ignore `.env`, `outputs/`)
5. `scripts/hello_chain.py`: asks the coder model for code that prints the mean of [1, 2, 3], strips fences, safety-checks, runs in the sandbox, prints the result.

## Acceptance tests

- [ ] `pytest tests/test_code_utils.py` passes: fences stripped from three formats; unsafe scripts rejected; safe scripts accepted
- [ ] `python scripts/hello_chain.py` prints `2.0`
- [ ] All required packages (`pandas`, `numpy`, `scikit-learn`, `shap`, `matplotlib`) import inside the sandbox; the result is recorded in `docs/platform-notes.md`
- [ ] A deliberate exception in a script returns `exit_code != 0` with stderr captured, and does not crash the wrapper
- [ ] No secrets appear in code, logs, or git history

## If `shap` is unavailable in the sandbox

Record it and propose permutation importance as the substitute. Do not silently change the design.

## Report format when done

What was built, test output pasted, open questions, and the next task.
