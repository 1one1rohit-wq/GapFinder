"""Agent loop runner: generate -> safety-check -> sandbox -> validate, with
self-repair and a guaranteed known-good template fallback.

Every attempt (generated / repaired / template) is appended to run_log.json,
which the UI streams to show the self-repair loop live.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field

from . import coder, code_utils, config, llm, repair, sandbox, validate, specs, script_diff, telemetry

log = logging.getLogger(__name__)

MAX_RETRIES = 3

# Parallel steps (pipeline) append to the same run_log.json and usage.json, so
# the read-append-write must be serialized to avoid torn JSON.
_runlog_lock = threading.Lock()


@dataclass
class StepResult:
    step: str
    ok: bool
    source: str  # generated | repaired | template
    files: dict[str, bytes] = field(default_factory=dict)  # basename -> bytes
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    attempts: int = 0
    duration_s: float = 0.0
    log: list[dict] = field(default_factory=list)


class _FailBox:
    """Stand-in for a sandbox result when there is no stdout/stderr to report."""

    def __init__(self, stderr: str = "", stdout: str = ""):
        self.stderr = stderr
        self.stdout = stdout


def _append_runlog(entry: dict) -> None:
    path = config.ensure_output_dir(llm.current_run_id()) / "run_log.json"
    data: list = []
    with _runlog_lock:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:  # pragma: no cover - corrupt log file
                data = []
        entry["stage_totals"] = telemetry.stage_totals(
            [e for e in data if e.get("step") == entry["step"]] + [entry])
        data.append(entry)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _tail(text: str | None, n: int) -> str:
    if not text:
        return ""
    return "\n".join(text.splitlines()[-n:])


def _normalize_files(result_files: dict[str, bytes]) -> dict[str, bytes]:
    """Strip the /outputs/ container prefix to bare filenames."""
    return {p.rsplit("/", 1)[-1]: b for p, b in result_files.items()}


def _model_for(tier: str) -> str:
    try:
        return llm.model_id_for(tier)
    except Exception:  # pragma: no cover - env fallback
        return tier


def _model_label(source: str) -> str:
    """Return the log's model label for an attempt by its source."""
    if source == "template":
        return "template"
    tier = "super" if source == "repaired" else "nano"
    return _model_for(tier)


def run_step(
    spec: specs.StepSpec,
    context: dict,
    max_retries: int = MAX_RETRIES,
    *,
    sandbox_func=None,
    use_template: bool = False,
    on_attempt=None,
) -> StepResult:
    """Run a stage with thread-local LLM usage attribution."""
    with llm.usage_scope(spec.name, context.get("run_id")) as usage_entries:
        return _run_step(spec, context, max_retries, sandbox_func=sandbox_func,
                         use_template=use_template, on_attempt=on_attempt,
                         usage_entries=usage_entries)


def record_stage(step: str, source: str, duration_s: float, usage_entries: list[dict], *, ok: bool = True) -> dict:
    """Record non-sandbox stages (planning/reporting) in the same log schema."""
    usage = telemetry.summarize_usage(usage_entries)
    entry = {"step": step, "attempt": 0, "source": source, "ok": ok,
             "model": ", ".join(usage["models"]) or "template",
             "duration_s": round(duration_s, 3), "tokens_in": usage["prompt_tokens"],
             "tokens_out": usage["completion_tokens"], **usage}
    _append_runlog(entry)
    return entry


def _run_step(
    spec: specs.StepSpec,
    context: dict,
    max_retries: int = MAX_RETRIES,
    *,
    sandbox_func=None,
    use_template: bool = False,
    on_attempt=None,
    usage_entries: list[dict],
) -> StepResult:
    """Run one pipeline step end to end.

    context keys: "files" (container path -> bytes), "schema" (dict),
    "target", "sensitive", "excluded". `sandbox_func` is injectable for tests.

    When `use_template` is True, the step executes its known-good template
    directly, skipping LLM code generation and the repair loop entirely. The
    templates are the validated audit logic (covered by the acceptance suite),
    so this is the fast, deterministic path and the default for a full audit.
    Set it False (or leave the generate->repair loop via the pipeline's
    GAPFINDER_TEMPLATE_MODE=0) for the agentic path.

    `on_attempt(entry)` is an optional callback fired after each attempt is
    logged, so a UI can stream generated/repaired/template attempts live.
    """
    sbx = sandbox_func or sandbox.run
    output_paths = tuple(f"/outputs/{f}" for f in spec.expected_outputs)

    started = time.monotonic()
    usage_start = 0
    step_log: list[dict] = []
    coder_preview = None

    def write_entry(attempt, source, ok, error_snippet, duration_s, model, tokens_in, tokens_out):
        entry = {
            "step": spec.name,
            "attempt": attempt,
            "source": source,
            "ok": ok,
            "error_snippet": (error_snippet or "")[:400],
            "model": model,
            "duration_s": round(duration_s, 3),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            **telemetry.summarize_usage(usage_entries[usage_start:]),
        }
        if source == "repaired":
            entry["script_diff"] = script_diff.repair_diff(coder_preview, script, attempt)
        step_log.append(entry)
        _append_runlog(entry)
        if on_attempt:
            try:
                on_attempt(dict(entry))
            except Exception:  # pragma: no cover - streaming must never break the step
                log.warning("on_attempt callback raised", exc_info=True)

    def tokens_since() -> tuple[int, int]:
        usage = telemetry.summarize_usage(usage_entries[usage_start:])
        return usage["prompt_tokens"], usage["completion_tokens"]

    if use_template:
        try:
            template = specs.load_template(spec.name)
        except FileNotFoundError as exc:
            return StepResult(spec.name, False, "template", stderr=str(exc), attempts=1,
                              duration_s=time.monotonic() - started, log=step_log)
        try:
            result = sbx(template, files=context.get("files", {}), timeout=spec.timeout_s,
                         output_paths=output_paths)
        except sandbox.SandboxError as exc:
            write_entry(0, "template", False, str(exc),
                        time.monotonic() - started, "template", 0, 0)
            return StepResult(spec.name, False, "template", stderr=str(exc), attempts=1,
                              duration_s=time.monotonic() - started, log=step_log)
        files_out = _normalize_files(result.files)
        valid, errors = validate.validate_outputs(files_out, spec.expected_outputs)
        if valid and spec.post_check is not None:
            try:
                semantic = spec.post_check(files_out)
            except Exception as exc:  # pragma: no cover - guard hooks
                semantic = [f"post-check raised: {exc}"]
            if semantic:
                valid = False
                errors = semantic
        write_entry(0, "template", valid, "" if valid else "; ".join(errors[:5]),
                    time.monotonic() - started, "template", 0, 0)
        return StepResult(spec.name, valid, "template", files=files_out,
                          stdout=result.stdout, stderr=result.stderr,
                          exit_code=result.exit_code, attempts=1,
                          duration_s=time.monotonic() - started, log=step_log)

    script = ""
    last_stderr, last_stdout = "", ""
    source = "generated"
    error_snippet, stderr, stdout = "", "", ""

    for attempt in range(max_retries + 1):
        t_attempt = time.monotonic()
        usage_start = len(usage_entries)
        if attempt == 0:
            try:
                script = coder.generate(spec, context, tier="nano")
                source = "generated"
            except Exception as exc:  # generation failure counts as one attempt
                script = ""
                last_stderr = f"generation failed: {exc}"
                source = "generated"

            coder_preview = script_diff.preview(script)
        else:
            source = "repaired"
            try:
                script = repair.fix(script, _FailBox(stderr or error_snippet, stdout),
                                    spec, context, attempt)
            except Exception as exc:
                last_stderr = f"repair failed: {exc}"
                script = ""

        error_snippet, stderr, stdout = "", "", ""
        ok, files_out = False, {}
        exit_code = None

        if not script.strip():
            error_snippet = last_stderr or "empty script from model"
        # Re-check the complete script on every attempt, including applied edits
        # and full-script repair fallbacks, before calling even an injected sbx.
        elif not code_utils.is_safe(script):
            error_snippet = (
                "script contains a banned construct (network/subprocess/eval); "
                "rejected before reaching the sandbox"
            )
        else:
            try:
                result = sbx(script, files=context.get("files", {}), timeout=spec.timeout_s,
                             output_paths=output_paths)
            except sandbox.SandboxError as exc:
                error_snippet = str(exc)
            except ValueError as exc:
                error_snippet = f"sandbox refused script: {exc}"
            else:
                stderr, stdout = result.stderr, result.stdout
                exit_code = result.exit_code
                if result.timed_out:
                    error_snippet = _tail(result.stderr, 30) or f"timed out after {spec.timeout_s}s"
                elif result.exit_code != 0:
                    error_snippet = _tail(result.stderr, 30) or f"exit code {result.exit_code}"
                else:
                    files_out = _normalize_files(result.files)
                    valid, errors = validate.validate_outputs(files_out, spec.expected_outputs)
                    if valid and spec.post_check is not None:
                        try:
                            semantic = spec.post_check(files_out)
                        except Exception as exc:  # pragma: no cover - guard hooks
                            semantic = [f"post-check raised: {exc}"]
                        if semantic:
                            valid = False
                            errors = semantic
                    if valid:
                        ti, to = tokens_since()
                        write_entry(attempt, source, True, "", time.monotonic() - t_attempt,
                                    _model_label(source), ti, to)
                        return StepResult(spec.name, True, source, files=files_out,
                                          stdout=stdout, stderr=stderr, exit_code=0,
                                          attempts=attempt + 1,
                                          duration_s=time.monotonic() - started,
                                          log=step_log)
                    error_snippet = "; ".join(errors[:5])

        ti, to = tokens_since()
        write_entry(attempt, source, False, error_snippet, time.monotonic() - t_attempt,
                    _model_label(source), ti, to)

    # Guaranteed fallback: the known-good template must always finish.
    template_started = time.monotonic()
    usage_start = len(usage_entries)
    try:
        template = specs.load_template(spec.name)
    except FileNotFoundError as exc:
        return StepResult(spec.name, False, "template", stderr=str(exc), attempts=1,
                          duration_s=time.monotonic() - started, log=step_log)
    try:
        result = sbx(template, files=context.get("files", {}), timeout=spec.timeout_s,
                     output_paths=output_paths)
    except sandbox.SandboxError as exc:
        write_entry(max_retries + 1, "template", False, str(exc),
                    time.monotonic() - template_started, "template", 0, 0)
        return StepResult(spec.name, False, "template", stderr=str(exc), attempts=max_retries + 2,
                          duration_s=time.monotonic() - started, log=step_log)
    files_out = _normalize_files(result.files)
    valid, errors = validate.validate_outputs(files_out, spec.expected_outputs)
    write_entry(max_retries + 1, "template", valid, "" if valid else "; ".join(errors[:5]),
                time.monotonic() - template_started, "template", 0, 0)
    return StepResult(spec.name, valid, "template", files=files_out,
                      stdout=result.stdout, stderr=result.stderr, exit_code=result.exit_code,
                      attempts=max_retries + 2, duration_s=time.monotonic() - started,
                      log=step_log)
