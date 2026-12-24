"""Sandbox execution wrapper for Token Factory Sandboxes (Contree).

WHAT RUNS WHERE — READ THIS BEFORE EDITING:

* THIS FILE runs on the LOCAL machine. It drives the `contree-sdk` client
  (`from contree_sdk import ContreeSync; client = ContreeSync()`), which talks
  to the Contree platform over HTTP. The Python SDK code in this module is
  NEVER pasted into or run inside a sandbox's own shell terminal — that
  terminal only understands shell/python commands, not `import contree_sdk`.
  If you ever see "Syntax error: ( unexpected" after pasting SDK code into a
  sandbox shell, that is this mistake, not a bug in the SDK.

* The `script` string passed to `run()` IS what executes INSIDE the sandbox:
  it is handed to the sandbox as `python -c <script>` and runs in a
  disposable (or non-disposable) remote container.

Remote mode uses the `contree-sdk` client: resolve an image, spawn a run with
the script as `python -c`, wait for it, read `.stdout`/`.stderr`/`.exit_code`,
and (for non-disposable runs) pull produced files back with `result.read()`.
Local mode is a dev/test emulator that runs the script in a temp dir (after
mapping /data and /outputs paths).

In both modes the script is safety-checked via `code_utils.is_safe` before
execution, so an unsafe script is rejected before touching the sandbox.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import code_utils, config

log = logging.getLogger(__name__)


class SandboxError(RuntimeError):
    """Raised for any failure that prevents a sandboxed run from completing."""


@dataclass
class SandboxResult:
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    files: dict[str, bytes] = field(default_factory=dict)
    duration_s: float = 0.0
    timed_out: bool = False


def run(
    script: str,
    files: dict[str, bytes] | None = None,
    *,
    timeout: float = 120.0,
    output_paths: tuple[str, ...] = (),
    mode: str | None = None,
) -> SandboxResult:
    """Execute `script` in the sandbox; local or remote per SANDBOX_MODE.

    `files` maps a container path (e.g. "/data/toy.csv") to raw bytes and is
    uploaded as inputs. `output_paths` lists container paths (under /outputs)
    whose contents are downloaded into `result.files`.
    """
    if not code_utils.is_safe(script):
        raise ValueError("script failed safety checks; refused before contacting the sandbox")
    mode = (mode or os.getenv("SANDBOX_MODE", "remote")).lower()
    if mode == "remote":
        return _run_remote(script, files or {}, timeout=timeout, output_paths=output_paths)
    if mode == "local":
        return _run_local(script, files or {}, timeout=timeout, output_paths=output_paths)
    if mode == "docker":
        return _run_docker(script, files or {}, timeout=timeout, output_paths=output_paths)
    raise ValueError(f"unknown SANDBOX_MODE {mode!r}; use 'remote', 'local', or 'docker'")


def _require_auth() -> None:
    key = os.getenv("NEBIUS_API_KEY")
    project = os.getenv("NEBIUS_PROJECT_ID")
    if not key or not project:
        raise SandboxError(
            "contree-sdk needs NEBIUS_API_KEY and NEBIUS_PROJECT_ID set; configure .env first.\n"
            "See docs/platform-notes.md section 2 for the confirmed SDK/auth layout."
        )


# --------------------------------------------------------------------------
# Remote mode (contree-sdk)
# --------------------------------------------------------------------------

def _image_ref() -> str:
    """Return the sandbox image tag WITHOUT a `tag:` prefix.

    `client.images.use()` parses OCI-style refs; the SDK itself re-adds the
    `tag:` prefix when it spawns (`image=f"tag:{tag}"`). Passing
    `tag:gapfinder/ml:3.11` straight to `use()` would double the prefix, so
    strip it here. `SANDBOX_IMAGE` may already be a bare ref.
    """
    ref = config.SANDBOX_IMAGE or "python:3.12-slim"
    if ref.startswith("tag:"):
        ref = ref[len("tag:"):]
    return ref


def _run_remote(
    script: str,
    files: dict[str, bytes],
    *,
    timeout: float,
    output_paths: tuple[str, ...],
) -> SandboxResult:
    _require_auth()
    from contree_sdk import ContreeSync
    from contree_sdk.sdk.exceptions import OperationTimedOutError

    client = ContreeSync()
    sandbox = client.images.use(_image_ref())

    # The provisioned image has no /outputs directory, and the platform only
    # creates parent dirs for paths it is handed as input files. Uploading a
    # sentinel under /outputs guarantees the directory exists so scripts can
    # `open('/outputs/...', 'w')` without an explicit mkdir. This keeps the
    # user's script byte-identical (error line numbers stay accurate for the
    # repair loop). /data is covered the same way by the real input files.
    uploads = dict(files or {})
    if "/outputs" not in uploads:
        uploads["/outputs/.gapfinder_keep"] = b""

    started = time.monotonic()
    try:
        result = sandbox.run(
            "python",
            args=["-c", script],
            files=uploads,
            timeout=timeout,
            disposable=not bool(output_paths),
        ).wait()
    except OperationTimedOutError:
        return SandboxResult(
            exit_code=None,
            timed_out=True,
            duration_s=time.monotonic() - started,
            stderr=f"timed out after {timeout}s",
        )
    except Exception as exc:  # noqa: BLE001 - surface any SDK failure as SandboxError
        raise SandboxError(f"sandbox run failed: {exc}") from exc

    elapsed = time.monotonic() - started
    result_files: dict[str, bytes] = {}
    if output_paths and result.exit_code == 0:
        for path in output_paths:
            try:
                result_files[path] = result.read(path)
            except Exception:  # noqa: BLE001 - missing file is not fatal
                pass
    return SandboxResult(
        exit_code=result.exit_code,
        stdout=result.stdout or "",
        stderr=result.stderr or "",
        files=result_files,
        duration_s=elapsed,
    )


# --------------------------------------------------------------------------
# Local mode (dev/test emulator)
# --------------------------------------------------------------------------

def _run_local(
    script: str,
    files: dict[str, bytes],
    *,
    timeout: float,
    output_paths: tuple[str, ...],
) -> SandboxResult:
    with tempfile.TemporaryDirectory(prefix="gapfinder-sbx-") as td:
        root = Path(td)
        data_dir, output_dir, app_dir = root / "data", root / "outputs", root / "app"
        for d in (data_dir, output_dir, app_dir):
            d.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            rel = path.lstrip("/")
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        main = app_dir / "main.py"
        body = script
        # map absolute sandbox paths onto the temp layout for the emulator.
        # Use forward slashes so backslashes never leak into string literals
        # in the rewritten script.
        body = (
            body.replace("/outputs", output_dir.as_posix())
            .replace("/data", data_dir.as_posix())
            .replace("/app", app_dir.as_posix())
        )
        main.write_text(body, encoding="utf-8")

        started = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, str(main)],
                cwd=str(app_dir),
                capture_output=True,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                timeout=timeout,
            )
            exited = True
        except subprocess.TimeoutExpired as exc:
            exited = False
            stdout = exc.stdout or b""
            stderr = exc.stderr or b""
            stdout = stdout.decode("utf-8", errors="replace")
            stderr = stderr.decode("utf-8", errors="replace")
        else:
            stdout = proc.stdout.decode("utf-8", errors="replace")
            stderr = proc.stderr.decode("utf-8", errors="replace")

        elapsed = time.monotonic() - started
        files_out: dict[str, bytes] = {}
        if exited and proc.returncode == 0:
            for path in output_paths:
                rel = path.lstrip("/")
                dest = root / rel
                if dest.is_file():
                    files_out[path] = dest.read_bytes()

        if not exited:
            return SandboxResult(exit_code=None, stdout=stdout, stderr=stderr,
                                 timed_out=True, duration_s=elapsed)
        return SandboxResult(exit_code=proc.returncode, stdout=stdout, stderr=stderr,
                             files=files_out, duration_s=elapsed)


# --------------------------------------------------------------------------
# Docker mode (isolated local container)
# --------------------------------------------------------------------------

def _docker_image() -> str:
    return (os.getenv("SANDBOX_DOCKER_IMAGE") or "").strip() or _image_ref()


def _build_docker_cmd(
    data_dir: Path,
    output_dir: Path,
    app_dir: Path,
    *,
    image: str,
) -> list[str]:
    memory = (os.getenv("SANDBOX_DOCKER_MEMORY") or "2g").strip()
    cpus = (os.getenv("SANDBOX_DOCKER_CPUS") or "2").strip()
    pids = (os.getenv("SANDBOX_DOCKER_PIDS") or "128").strip()
    return [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={memory}",
        f"--cpus={cpus}",
        f"--pids-limit={pids}",
        "-v",
        f"{data_dir.resolve()}:/data:ro",
        "-v",
        f"{output_dir.resolve()}:/outputs:rw",
        "-v",
        f"{app_dir.resolve()}:/app:ro",
        "-w",
        "/app",
        "-e",
        "PYTHONIOENCODING=utf-8",
        "-e",
        "MPLCONFIGDIR=/tmp",
        image,
        "python",
        "/app/main.py",
    ]


def _run_docker(
    script: str,
    files: dict[str, bytes],
    *,
    timeout: float,
    output_paths: tuple[str, ...],
) -> SandboxResult:
    if not shutil.which("docker"):
        raise SandboxError(
            "docker executable not found; install Docker or set SANDBOX_MODE=local"
        )

    with tempfile.TemporaryDirectory(prefix="gapfinder-docker-") as td:
        root = Path(td)
        data_dir, output_dir, app_dir = root / "data", root / "outputs", root / "app"
        for d in (data_dir, output_dir, app_dir):
            d.mkdir(parents=True, exist_ok=True)
        for path, content in files.items():
            rel = path.lstrip("/")
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
        (app_dir / "main.py").write_text(script, encoding="utf-8")

        cmd = _build_docker_cmd(data_dir, output_dir, app_dir, image=_docker_image())
        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout,
            )
            exited = True
        except subprocess.TimeoutExpired as exc:
            exited = False
            stdout = (exc.stdout or b"").decode("utf-8", errors="replace")
            stderr = (exc.stderr or b"").decode("utf-8", errors="replace")
        except OSError as exc:
            raise SandboxError(f"failed to invoke docker: {exc}") from exc
        else:
            stdout = proc.stdout.decode("utf-8", errors="replace")
            stderr = proc.stderr.decode("utf-8", errors="replace")

        elapsed = time.monotonic() - started
        if not exited:
            return SandboxResult(
                exit_code=None,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                duration_s=elapsed,
            )
        if proc.returncode == 125:
            raise SandboxError(
                f"docker daemon or container setup failed (exit 125): {stderr.strip()}"
            )

        files_out: dict[str, bytes] = {}
        if proc.returncode == 0:
            for path in output_paths:
                rel = path.lstrip("/")
                dest = root / rel
                if dest.is_file():
                    files_out[path] = dest.read_bytes()

        return SandboxResult(
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            files=files_out,
            duration_s=elapsed,
        )