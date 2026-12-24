"""Output validation: files exist, parse as JSON, contain required keys,
and never contain NaN or Infinity values.

Nan/Infinity are rejected because they are non-numbers smuggled into a
"measured" number: the report must only contain values that are literally in
the produced JSON, and a NaN is not a real measured value.
"""

from __future__ import annotations

import json
import math


def _find_nonfinite(value, path="", out=None):
    if out is None:
        out = []
    if isinstance(value, float):
        if not math.isfinite(value):
            out.append(f"{path} (={value})")
    elif isinstance(value, dict):
        for k, v in value.items():
            _find_nonfinite(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _find_nonfinite(v, f"{path}[{i}]", out)
    return out


def _csv_column_errors(content: bytes, required: list[str]) -> list[str]:
    """Check a CSV's header row contains the required columns."""
    if not content:
        return [f"empty CSV file"]
    header = content.decode("utf-8", errors="replace").splitlines()[0] if content else ""
    cols = [c.strip() for c in header.split(",")]
    missing = [c for c in required if c not in cols]
    return [f"predictions.csv missing required column {c!r}" for c in missing]


def validate_outputs(files: dict[str, bytes], expected_outputs: dict[str, list[str]]) -> tuple[bool, list[str]]:
    """Check that all expected outputs exist and are well-formed.

    Returns (ok, errors). For JSON outputs, `expected_outputs[name]` lists the
    required top-level keys; passes with those present. NaN/Infinity anywhere in
    a JSON output is an error. Non-JSON outputs (e.g. csv) are existence-checked
    only if their key list is empty; if a CSV's key list is non-empty the keys
    are treated as required column names and its header row is checked.
    """
    errors: list[str] = []
    for fname, keys in expected_outputs.items():
        if fname not in files:
            errors.append(f"missing output file {fname!r}")
            continue
        content = files[fname]
        if not keys:
            continue  # existence-only checks
        if fname.lower().endswith(".csv"):
            errors.extend(_csv_column_errors(content, keys))
            continue
        try:
            parsed = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"{fname} is not valid JSON: {exc}")
            continue
        if not isinstance(parsed, dict):
            errors.append(f"{fname} must be a JSON object, got {type(parsed).__name__}")
            continue
        missing = [k for k in keys if k not in parsed]
        if missing:
            errors.append(f"{fname} missing required keys: {missing}")
        for bad in _find_nonfinite(parsed):
            errors.append(f"{fname} contains non-finite number at {bad}")
    return (not errors, errors)


def make_file_map(expected_outputs: dict[str, list[str]]) -> dict[str, str]:
    """Map output filename -> absolute sandbox path (for output_paths)."""
    return {fname: f"/outputs/{fname}" for fname in expected_outputs}