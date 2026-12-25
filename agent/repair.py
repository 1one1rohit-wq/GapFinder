"""Repair wrapper: build the repair prompt from prompts/repair.md + the failing
script + last error tail, call the repair model, and return the corrected script.

Prefer exact search/replace edits to reduce output tokens and preserve untouched
code. An invalid patch triggers one full-script request against the original.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import code_utils, llm


class RepairError(RuntimeError):
    """Raised when neither a patch nor the full-script fallback is usable."""


PATCH_RULES = (
    'Return ONLY JSON: {"edits": [{"search": "exact existing code", '
    '"replace": "corrected code"}]}. Use the smallest complete fix. '
    "Each search must be nonempty and occur exactly once, including whitespace. "
    "Edits apply in order. Use at most 32 edits; an empty replacement deletes code. "
    "Do not rewrite unrelated code. If a patch is unsuitable, return the complete "
    "corrected Python script, optionally in a python fence."
)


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
        f"- {PATCH_RULES}\n"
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
        "Attempt {attempt} of 3. Return minimal search/replace edits."
    )
    return system, user


def _tail(text: str | None, n: int) -> str:
    if not text:
        return ""
    return "\n".join(text.splitlines()[-n:])


def _validate_python(script: str) -> str:
    if not script.strip():
        raise RepairError("repair returned an empty script")
    try:
        # Compile without executing: ast.parse alone accepts constructs such as
        # top-level return/break that Python will reject in the sandbox.
        compile(script, "<repair>", "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise RepairError("repair did not produce valid Python") from exc
    return script


def _apply_edits(script: str, payload: object) -> str:
    """Apply exact, unambiguous edits atomically in memory; never touch files."""
    if not isinstance(payload, dict) or set(payload) != {"edits"}:
        raise RepairError("expected an edits object")
    edits = payload["edits"]
    if not isinstance(edits, list) or not 1 <= len(edits) <= 32:
        raise RepairError("expected 1 to 32 edits")
    candidate = script
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"search", "replace"}:
            raise RepairError("each edit requires search and replace")
        search, replace = edit["search"], edit["replace"]
        if not isinstance(search, str) or not search or not isinstance(replace, str):
            raise RepairError("search must be nonempty text and replace must be text")
        start = candidate.find(search)
        if start < 0 or candidate.find(search, start + 1) >= 0:
            raise RepairError("search must match exactly once")
        candidate = candidate.replace(search, replace, 1)
    if candidate == script:
        raise RepairError("patch made no changes")
    return _validate_python(candidate)


def _decode_response(script: str, raw: str, *, allow_patch: bool = True) -> str:
    text = code_utils.strip_fences(raw)
    if text.startswith(("{", "[")):
        if not allow_patch:
            raise RepairError("full-script fallback returned another patch")
        try:
            payload = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise RepairError("invalid patch JSON") from exc
        return _apply_edits(script, payload)
    # Legacy full-file responses remain supported, including Python fences.
    return _validate_python(text)


def fix(script: str, error: object, spec, context, attempt: int, *, tier: str = "super") -> str:
    """Return patched Python, or retry once for a full script on patch failure.

    The caller must run code_utils.is_safe on this result before execution;
    loop.run_step does this for every generated/repaired attempt.
    """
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
    try:
        return _decode_response(script, raw)
    except RepairError as exc:
        # Always retry against the original, never a partially applied patch.
        fallback_system = (
            "You fix Python scripts that failed inside a sandbox. "
            "Return ONLY the complete corrected Python script, no JSON or patches. "
            "Preserve /data inputs, /outputs paths, output keys, and seed 42. "
            "Do not add network calls or dependencies, fabricate metrics, or "
            "hide failures with blanket try/except."
        )
        fallback_user = user + (
            f"\n\nPatch application failed: {exc}. "
            "Override the edit-format instruction above: return the complete "
            "corrected Python script for the ORIGINAL script, not another patch."
        )
        raw = llm.chat(tier, fallback_system, fallback_user,
                       purpose="repair", max_tokens=2048)
        return _decode_response(script, raw, allow_patch=False)


def _format_schema(schema: dict[str, str]) -> str:
    return "\n".join(f"{col}: {dtype}" for col, dtype in schema.items())
