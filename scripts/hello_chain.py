"""Task 01 acceptance: prove the LLM -> safety-check -> sandbox chain end to end.

Asks the coder model for code that computes the mean of [1,2,3], strips
fences, safety-checks, runs it in the sandbox, and prints the result (2.0).

Requires NEBIUS_API_KEY for the LLM call. The sandbox may run remotely
(SANDBOX_MODE=remote) or locally (SANDBOX_MODE=local).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import code_utils, llm, sandbox

CODER_SYSTEM = (
    "You write short, self-contained Python programs. Hard rules:\n"
    "- Standard library and numpy only.\n"
    "- No file I/O, no network calls, no subprocess, no eval/exec.\n"
    "- Only print the result to stdout.\n"
    "- Output the program alone, wrapped in ```python fences.\n"
)

USER_PROMPT = "Write Python that computes and prints the mean of the numbers in [1, 2, 3]."


def run_hello(*, chat=llm.chat, sandbox_run=sandbox.run) -> str:
    raw = chat("super", CODER_SYSTEM, USER_PROMPT, purpose="coder", max_tokens=512)
    script = code_utils.strip_fences(raw)
    if not code_utils.is_safe(script):
        raise sandbox.SandboxError("generated code failed safety checks; aborting")
    result = sandbox_run(script, timeout=60)
    if result.timed_out:
        raise sandbox.SandboxError("sandbox run timed out")
    if result.exit_code != 0:
        raise sandbox.SandboxError(f"sandbox exited {result.exit_code}: {result.stderr[:500]}")
    return result.stdout.strip()


def main() -> int:
    if not os.getenv("NEBIUS_API_KEY"):
        print(
            "hello_chain needs NEBIUS_API_KEY to call the model.\n"
            "Copy .env.example to .env and set NEBIUS_API_KEY (and NEBIUS_PROJECT_ID\n"
            "for remote sandbox mode), then run: python scripts/hello_chain.py",
            file=sys.stderr,
        )
        return 1
    try:
        out = run_hello()
    except Exception as exc:  # noqa: BLE001 - report and exit non-zero
        print(f"hello_chain failed: {exc}", file=sys.stderr)
        return 1
    print(out)
    if out != "2.0":
        print(f"unexpected result (expected 2.0): {out!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())