"""Small pure helpers for handling LLM output: fence stripping and safety checks.

`safety_checks` is deliberately heuristic (static text analysis), with clear
unit tests in tests/test_code_utils.py. The agent loop calls `is_safe` BEFORE
any sandbox interaction so an unsafe script counts as a failed attempt without
ever reaching the sandbox.
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"^[ \t]*```[a-zA-Z0-9_\-]*[ \t]*$")

# ---- banned constructs (network, process spawning, dynamic execution) ----
_BANNED_IMPORTS = ("requests", "urllib", "socket", "subprocess")
_BANNED_CALL = [
    r"\bos\.system\s*\(",
    r"\bsystem\s*\(",
    r"\beval\s*\(",
    r"\bexec\s*\(",
    r"\binput\s*\(",
]
_BANNED_STATEMENT = (
    "shutil.",
    "os.remove(",
    "os.rename(",
    "os.unlink(",
    "os.rmdir(",
    "os.removedirs(",
    "os.chmod(",
    "os.chown(",
    "os.link(",
    "os.symlink(",
)
_RE_BANNED_CALL = [re.compile(p) for p in _BANNED_CALL]

# ---- write detection ----
_CALL_WRITES = [
    re.compile(r"\.to_csv\s*\("),
    re.compile(r"\.to_json\s*\("),
    re.compile(r"\.to_pickle\s*\("),
    re.compile(r"\.savefig\s*\("),
]
# these take the target path as the *receiver*, not the first argument
_CALL_WRITES_RECEIVER = [
    re.compile(r"\.write_text\s*\("),
    re.compile(r"\.write_bytes\s*\("),
]
_OPEN_CALL = re.compile(r"\bopen\s*\(")

_ALLOWED_WRITE_PREFIX = "/outputs"


def strip_fences(text: str | None) -> str:
    """Strip a ```python ... ``` (or ``` ... ```) wrapper from raw LLM output.

    Returns the inner code trimmed. If no fence is found, returns the trimmed
    text unchanged.
    """
    if not text:
        return ""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if _FENCE.match(line):
            start = i
            break
    if start is None:
        return text.strip()
    end = None
    for j in range(start + 1, len(lines)):
        if _FENCE.match(lines[j]):
            end = j
            break
    body = lines[start + 1 : end if end is not None else None]
    return "\n".join(body).strip()


def _first_call_arg(src: str, open_paren: int) -> str:
    """Extract the raw text of the first argument of a call.

    Scans from just after the opening paren, honoring quotes and nesting, until
    the first argument is fully read (at a comma or closing paren at depth 0).
    """
    depth = 0
    quote: str | None = None
    i = open_paren + 1
    arg_chars: list[str] = []
    end = len(src)
    while i < end:
        ch = src[i]
        if quote is not None:
            arg_chars.append(ch)
            if ch == quote and src[i - 1] != "\\":
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            arg_chars.append(ch)
        elif ch == "(":
            depth += 1
            arg_chars.append(ch)
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
            arg_chars.append(ch)
        elif ch == "," and depth == 0:
            break
        else:
            arg_chars.append(ch)
        i += 1
    return "".join(arg_chars).strip()


def _args(src: str, open_paren: int) -> list[str]:
    """Split a balanced call's argument list into raw per-arg strings.

    `open_paren` is the index of the call's opening `(`; scanning starts just
    after it, so the closing paren at depth 0 terminates the call.
    """
    depth = 0
    quote: str | None = None
    current: list[str] = []
    args: list[str] = []
    i = open_paren + 1
    end = len(src)
    while i < end:
        ch = src[i]
        if quote is not None:
            current.append(ch)
            if ch == quote and src[i - 1] != "\\":
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            current.append(ch)
        elif ch == "(":
            depth += 1
            current.append(ch)
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail or not args:
        args.append(tail)
    return args


def _is_outputs_literal(arg: str) -> bool:
    """True when the arg is an absolute path literal directly under /outputs.

    Accepts "/outputs/x.yaml", "/outputs/sub/preds.csv", f-strings anchored at
    /outputs. Rejects "/outputs_other/...", "/data/...", relative paths.
    """
    raw = arg.lstrip(" \t'\"").strip()
    if not raw.startswith(_ALLOWED_WRITE_PREFIX):
        return False
    rest = raw[len(_ALLOWED_WRITE_PREFIX):]
    return rest == "" or rest.startswith("/") or rest.startswith("{")


_VAR_RE = re.compile(r"^[A-Za-z_]\w*$")
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$", re.MULTILINE)
_FORBIDDEN_IN_WRITE = ("/data", "..", "~", "<", ">")


def _resolve_var(arg: str, src: str) -> str | None:
    """If `arg` is a simple variable name, find its nearest assignment RHS
    (or function-parameter default) in src."""
    if not _VAR_RE.match(arg):
        return None
    pattern = re.compile(
        rf"^\s*{re.escape(arg)}\s*[:=]\s*(.+?)\s*$", re.MULTILINE
    )
    m = pattern.search(src)
    if m:
        return m.group(1).strip()
    # Fallback: a function parameter default, e.g. def f(out_path="/outputs/png").
    param = re.compile(
        rf"^\s*def\s+\w+\s*\([^)]*\b{re.escape(arg)}\s*=\s*("
        rf"''[^']*''|\"[^\"]*\"|'[^']*'|/outputs[\w./{{}}-]*)",
        re.MULTILINE,
    )
    m2 = param.search(src)
    return m2.group(1) if m2 else None


def _rhs_ok(rhs: str) -> bool:
    """True when an assignment RHS describes an /outputs path expression."""
    if "/outputs" not in rhs:
        return False
    for bad in _FORBIDDEN_IN_WRITE:
        if bad in rhs:
            return False
    return True


def _is_write_mode(mode_arg: str) -> bool:
    return bool(mode_arg) and any(m in mode_arg for m in ("w", "a", "x"))


def _write_target_ok(arg: str, src: str) -> bool:
    """Return True when `arg` (a first argument to a write call) resolves to
    an /outputs path, either as a literal string or via a variable binding."""
    if _is_outputs_literal(arg):
        return True
    rhs = _resolve_var(arg, src)
    return _rhs_ok(rhs) if rhs is not None else False


def _receiver_line_has_outputs(src: str, m: re.Match) -> bool:
    """For `.write_text`/`.write_bytes`, the target path lives in the receiver
    expression (everything on the line before the method name).
    Heuristic: the segment must mention /outputs, either directly in a literal
    or via a variable assignment visible earlier in the script.
    """
    seg_start = src.rfind("\n", 0, m.start()) + 1
    seg = src[seg_start:m.start()].strip()
    # Quick win: /outputs literal present in the line segment
    if "/outputs" in seg and "/data" not in seg:
        return True
    # The receiver might be a variable; try to resolve it.
    # Strip the outer call like Path(...) → Path or just the variable name.
    var_m = re.search(r"\b([A-Za-z_]\w*)\s*$", seg)
    if var_m:
        var_name = var_m.group(1)
        rhs = _resolve_var(var_name, src)
        if rhs is not None and _rhs_ok(rhs):
            return True
    # Allow any receiver expression that contains an "/outputs" substring
    # (catches f-strings and concatenations).
    return False


def is_safe(script: str | None) -> bool:
    """Static safety check: True when the script is allowed to run.

    Rules enforced:
      - no network-related imports (requests/urllib/socket), no subprocess
      - no os.system / eval / exec / input
      - no file deletion/mutation (os.remove, shutil, symlinks, ...)
      - writes go only to absolute paths under /outputs, never /data
      - reads via open() must not be in a write mode
    """
    if not script:
        return False
    if not script.strip():
        return False
    src = script
    for banned in _BANNED_IMPORTS:
        for kw in (f"import {banned}", f"from {banned}"):
            if kw in src:
                return False
    for pattern in _RE_BANNED_CALL:
        if pattern.search(src):
            return False
    for stmt in _BANNED_STATEMENT:
        if stmt in src:
            return False
    for pattern in _CALL_WRITES:
        for m in pattern.finditer(src):
            args = _args(src, m.end() - 1)
            if not args or not _write_target_ok(args[0], src):
                return False
    for pattern in _CALL_WRITES_RECEIVER:
        for m in pattern.finditer(src):
            if not _receiver_line_has_outputs(src, m):
                return False
    for m in _OPEN_CALL.finditer(src):
        args = _args(src, m.end() - 1)
        if not args:
            return False
        mode = args[1] if len(args) > 1 else ""
        if _is_write_mode(mode) and not _write_target_ok(args[0], src):
            return False
    return True