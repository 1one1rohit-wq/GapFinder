"""Bounded, privacy-filtered code previews; never include sandbox output or files."""

from __future__ import annotations

import ast
import difflib

MAX_SCRIPT_CHARS = 64_000
MAX_DIFF_CHARS = 32_000


class _RedactLiterals(ast.NodeTransformer):
    def visit_Constant(self, node):
        # Even numbers and docstrings can contain data copied from an error.
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant(value="<redacted>"), node)
        if isinstance(node.value, bytes):
            return ast.copy_location(ast.Constant(value=b"<redacted>"), node)
        if type(node.value) in (int, float, complex):
            return ast.copy_location(ast.Constant(value=0), node)
        return node

    def visit_JoinedStr(self, node):
        # Redact the entire f-string, including embedded expressions.
        return ast.copy_location(ast.Constant(value="<redacted>"), node)


def preview(script: str) -> str | None:
    """Normalize Python, remove comments and redact literals before diffing.

    Invalid/oversized source is withheld rather than falling back to raw text.
    Identifiers/operators remain visible; literal-only fixes may appear unchanged.
    """
    if not script.strip() or len(script) > MAX_SCRIPT_CHARS:
        return None
    try:
        tree = _RedactLiterals().visit(ast.parse(script))
        return ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def repair_diff(original: str | None, repaired: str, attempt: int) -> dict:
    """Compare every repair to Coder attempt 0, never to the previous repair."""
    metadata = {"base_attempt": 0, "attempt": attempt, "redacted": True}
    current = preview(repaired)
    if original is None or current is None:
        return {**metadata, "unavailable": True}
    diff = "".join(difflib.unified_diff(
        original.splitlines(keepends=True), current.splitlines(keepends=True),
        fromfile="Coder (attempt 0)", tofile=f"Repair (attempt {attempt})", n=3,
    ))
    truncated = len(diff) > MAX_DIFF_CHARS
    if truncated:
        diff = diff[:MAX_DIFF_CHARS].rsplit("\n", 1)[0] + "\n"
    return {**metadata, "unified": diff, "truncated": truncated}
