"""Coder wrapper: build the coder prompt from prompts/coder.md + step spec +
schema, call the model, strip fences, and return the script.

Only schema and summaries reach the model — never data rows.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import code_utils, config, llm


class CoderError(RuntimeError):
    """Raised when no usable script can be generated."""


def _extract_section(heading: str, text: str) -> str | None:
    """Return the first fenced block under `## {heading}`."""
    idx = text.find(f"## {heading}")
    if idx < 0:
        return None
    rest = text[idx:]
    m = re.search(r"```\n(.*?)\n```", rest, re.DOTALL)
    return m.group(1).strip() if m else None


def load_coder_prompts() -> tuple[str, str]:
    path = Path(__file__).resolve().parent.parent / "prompts" / "coder.md"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        system = _extract_section("System Prompt", text)
        user = _extract_section("User Prompt Template", text)
        if system and user:
            return system, user
    # Fallback embedded copies mirror prompts/coder.md.
    system = (
        "You write Python scripts that run inside an isolated sandbox for a fairness-audit agent.\n"
        "Hard rules:\n"
        "- Output ONLY Python code. No prose, no markdown fences.\n"
        "- Read input files from /data. Write ALL results as JSON to /outputs.\n"
        "- Use only: pandas, numpy, scikit-learn, shap, matplotlib.\n"
        "- Set random seed 42 everywhere (numpy, sklearn, train_test_split).\n"
        "- No network calls, no pip installs, no interactive input.\n"
        "- Never print or save raw data rows. Print only short progress messages.\n"
        "- Handle missing values explicitly. Guard against divide-by-zero in metrics.\n"
        "- Write exactly the output files listed in the step spec, with the exact keys requested.\n"
        "- If something cannot be computed, write null for that value and add a 'warnings' list. Do not invent values.\n"
        "- Exit with a non-zero status on real failure (let exceptions propagate)."
    )
    user = (
        "Step: {step_name}\n"
        "Description: {step_description}\n"
        "\n"
        "Schema (column -> dtype):\n"
        "{schema}\n"
        "\n"
        "Config:\n"
        "target = {target}\n"
        "sensitive = {sensitive}\n"
        "excluded columns = {excluded}\n"
        "\n"
        "Input files: {input_files}\n"
        "Expected output files and keys:\n"
        "{expected_outputs}\n"
        "\n"
        "Write the script."
    )
    return system, user


def format_schema(
    schema: dict[str, str],
    *,
    max_cols: int = 40,
    priority_cols: set[str] | None = None,
) -> str:
    """Format column -> dtype mapping, compacting wide schemas to save tokens."""
    if len(schema) <= max_cols:
        return "\n".join(f"{col}: {dtype}" for col, dtype in schema.items())

    priority = priority_cols or set()
    kept: list[tuple[str, str]] = []
    rest: list[tuple[str, str]] = []
    for col, dtype in schema.items():
        if col in priority:
            kept.append((col, dtype))
        else:
            rest.append((col, dtype))

    room = max(0, max_cols - len(kept))
    shown = kept + rest[:room]
    omitted = rest[room:]
    lines = [f"{col}: {dtype}" for col, dtype in shown]
    if omitted:
        by_dtype: dict[str, list[str]] = {}
        for col, dtype in omitted:
            by_dtype.setdefault(str(dtype), []).append(col)
        summary_parts = [
            f"{dt}: {len(cols)} (e.g. {', '.join(cols[:3])})"
            for dt, cols in by_dtype.items()
        ]
        lines.append(
            f"# ... plus {len(omitted)} more columns ({'; '.join(summary_parts)})"
        )
    return "\n".join(lines)


def generate(spec, context, *, tier: str = "nano") -> str:
    """Ask the coder model for a script, strip fences, and return pure Python.

    Raises CoderError on empty output. The caller (loop) checks `is_safe`.
    """
    system, user_tpl = load_coder_prompts()
    priority_cols = {
        str(c)
        for c in (
            context.get("target"),
            context.get("sensitive"),
            *(context.get("excluded") or []),
        )
        if c
    }
    user = user_tpl.format(
        step_name=spec.name,
        step_description=spec.description,
        schema=format_schema(context.get("schema", {}), priority_cols=priority_cols),
        target=context.get("target", "?"),
        sensitive=context.get("sensitive", "?"),
        excluded=", ".join(context.get("excluded", [])),
        input_files=", ".join(spec.input_files),
        expected_outputs=_expected(spec.expected_outputs),
    )
    raw = llm.chat(tier, system, user, purpose="coder", max_tokens=2048)
    script = code_utils.strip_fences(raw)
    if not script.strip():
        raise CoderError("coder returned an empty script")
    return script


def _expected(expected_outputs: dict[str, list[str]]) -> str:
    lines = []
    for fname, keys in expected_outputs.items():
        lines.append(f"  {fname} -> keys {keys}" if keys else f"  {fname} -> existence only")
    return "\n".join(lines)