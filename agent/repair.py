"""Repair wrapper: build the repair prompt from prompts/repair.md + the failing
script + last error tail, call the repair model, and return the corrected script.

Only the last error is sent (30 lines of stderr, 20 of stdout) to save tokens.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import code_utils, llm


class RepairError(RuntimeError):
    """Raised when repair returns an empty script."""


def _extract_section(heading: str, text: str) -> str | None:
    idx = text.find(f"## {heading}")
    if idx < 0:
        return None
    rest = text[idx:]
    m = re.search(r"```\n(.*?)\n```", rest, re.DOTALL)
    return m.group(1).strip() if m else None


def load_repair_prompts() -> tuple[str, str]:
    path = Path(__file__).resolve().parent.parent / "prompts" / "repair.md"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        system = _extract_section("System Prompt", text)
        user = _extract_section("User Prompt Template", text)
        if system and user:
            return system, user
    system = (
        "You fix Python scripts that failed inside a sandbox. You receive the script, the error, "
        "and the step specification.\n"
        "Rules:\n"
        "- Output ONLY the complete corrected Python script. No prose, no markdown fences.\n"
        "- Fix the root cause of the error; do not just wrap everything in try/except.\n"
        "- Keep the same input paths (/data), output paths (/outputs), and output JSON keys.\n"
        "- Keep the random seed at 42.\n"
        "- Do not add network calls or new dependencies.\n"
        "- If a column name in the error does not exist, check the schema provided and use the correct name.\n"
        "- Never hardcode or fabricate metric values to make the script pass."
    )
    user = (
        "Step: {step_name}\n"
        "Expected outputs: {expected_outputs}\n"
        "\n"
        "Schema:\n"
        "{schema}\n"
        "\n"
        "Script that failed:\n"
        "{script}\n"
        "\n"
        "Error (last 30 lines of stderr):\n"
        "{stderr_tail}\n"
        "\n"
        "Stdout (last 20 lines):\n"
        "{stdout_tail}\n"
        "\n"
        "Attempt {attempt} of 3. Return the corrected script."
    )
    return system, user


def _tail(text: str | None, n: int) -> str:
    if not text:
        return ""
    return "\n".join(text.splitlines()[-n:])


def fix(script: str, error: object, spec, context, attempt: int, *, tier: str = "super") -> str:
    """Return a corrected full script for `attempt` (1-based within 1..3)."""
    system, user_tpl = load_repair_prompts()
    stderr = _tail(getattr(error, "stderr", "") or str(error), 30)
    stdout = _tail(getattr(error, "stdout", ""), 20)
    user = user_tpl.format(
        step_name=spec.name,
        expected_outputs=", ".join(spec.expected_outputs.keys()),
        schema=_format_schema(context.get("schema", {})),
        script=script,
        stderr_tail=stderr,
        stdout_tail=stdout,
        attempt=attempt,
    )
    raw = llm.chat(tier, system, user, purpose="repair", max_tokens=2048)
    fixed = code_utils.strip_fences(raw)
    if not fixed.strip():
        raise RepairError("repair returned an empty script")
    return fixed


def _format_schema(schema: dict[str, str]) -> str:
    return "\n".join(f"{col}: {dtype}" for col, dtype in schema.items())