"""Offline smoke tests for agent/sandbox.py (local mode only, no API key)."""

import pytest

from agent import sandbox


class TestSandboxLocal:
    def test_successful_run(self):
        script = "import numpy as np\nprint(np.mean([1,2,3]))\n"
        result = sandbox.run(script, mode="local", timeout=30)
        assert result.exit_code == 0
        assert result.stdout.strip() == "2.0"
        assert not result.timed_out

    def test_script_error_returns_nonzero(self):
        script = "import sys\nsys.exit(1)\n"
        result = sandbox.run(script, mode="local", timeout=10)
        assert result.exit_code == 1

    def test_script_exception_returns_nonzero(self):
        script = "raise ValueError('boom')\n"
        result = sandbox.run(script, mode="local", timeout=10)
        assert result.exit_code != 0
        assert "boom" in result.stderr

    def test_timeout_detected(self):
        script = "import time\ntime.sleep(5)\n"
        result = sandbox.run(script, mode="local", timeout=1)
        assert result.exit_code is None
        assert result.timed_out

    def test_file_inputs_available(self):
        files = {"/data/x.txt": b"hello\nworld"}
        script = "print(open('/data/x.txt').read().strip())\n"
        result = sandbox.run(script, files=files, mode="local", timeout=10)
        out = result.stdout.strip().replace("\r\n", "\n")
        assert out == "hello\nworld"

    def test_file_output_downloaded(self):
        script = "from pathlib import Path\nPath('/outputs/out.txt').write_text('done')\n"
        result = sandbox.run(script, output_paths=("/outputs/out.txt",), mode="local", timeout=10)
        assert result.exit_code == 0
        assert result.files.get("/outputs/out.txt") == b"done"

    def test_unsafe_script_rejected(self):
        script = "import subprocess\nsubprocess.run(['ls'])\n"
        with pytest.raises(ValueError, match="safety checks"):
            sandbox.run(script, mode="local", timeout=10)

    def test_unknown_mode(self):
        with pytest.raises(ValueError, match="unknown SANDBOX_MODE"):
            sandbox.run("print(1)", mode="bogus", timeout=10)


class TestSandboxDocker:
    def test_missing_docker_binary_raises_sandbox_error(self, monkeypatch):
        monkeypatch.setattr(sandbox.shutil, "which", lambda _name: None)
        with pytest.raises(sandbox.SandboxError, match="docker executable not found"):
            sandbox.run("print(1)", mode="docker", timeout=10)

    def test_docker_invokes_hardened_flags_and_collects_outputs(self, monkeypatch):
        monkeypatch.setattr(sandbox.shutil, "which", lambda _name: "/usr/bin/docker")
        monkeypatch.setenv("SANDBOX_DOCKER_IMAGE", "gapfinder/ml:3.11")
        monkeypatch.setenv("SANDBOX_DOCKER_MEMORY", "1g")
        monkeypatch.setenv("SANDBOX_DOCKER_CPUS", "1")
        seen: dict = {}

        def fake_run(cmd, capture_output=True, timeout=None):
            seen["cmd"] = cmd
            seen["timeout"] = timeout
            # Locate mounted /outputs host dir and write expected output file
            for i, arg in enumerate(cmd):
                if arg == "-v" and i + 1 < len(cmd) and cmd[i + 1].endswith(":/outputs:rw"):
                    host_out = cmd[i + 1][: -len(":/outputs:rw")]
                    from pathlib import Path
                    (Path(host_out) / "out.json").write_bytes(b'{"ok": true}')
            proc = type("Proc", (), {"returncode": 0, "stdout": b"hello\n", "stderr": b""})()
            return proc

        monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
        res = sandbox.run(
            "print('hello')",
            files={"/data/in.csv": b"a,b\n1,2\n"},
            output_paths=("/outputs/out.json",),
            mode="docker",
            timeout=15,
        )
        assert res.exit_code == 0
        assert res.stdout.strip() == "hello"
        assert res.files.get("/outputs/out.json") == b'{"ok": true}'
        cmd = seen["cmd"]
        assert "--network=none" in cmd
        assert "--read-only" in cmd
        assert "--cap-drop=ALL" in cmd
        assert "--security-opt=no-new-privileges" in cmd
        assert "--memory=1g" in cmd
        assert "--cpus=1" in cmd
        assert any(a.endswith(":/data:ro") for a in cmd)
        assert any(a.endswith(":/outputs:rw") for a in cmd)
        assert any(a.endswith(":/app:ro") for a in cmd)

    def test_docker_daemon_error_125_raises_sandbox_error(self, monkeypatch):
        monkeypatch.setattr(sandbox.shutil, "which", lambda _name: "/usr/bin/docker")

        def fake_run(cmd, capture_output=True, timeout=None):
            return type("Proc", (), {"returncode": 125, "stdout": b"", "stderr": b"daemon not running"})()

        monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
        with pytest.raises(sandbox.SandboxError, match="exit 125"):
            sandbox.run("print(1)", mode="docker", timeout=10)

    def test_docker_timeout_returns_timed_out_result(self, monkeypatch):
        monkeypatch.setattr(sandbox.shutil, "which", lambda _name: "/usr/bin/docker")

        def fake_run(cmd, capture_output=True, timeout=None):
            raise sandbox.subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output=b"part", stderr=b"")

        monkeypatch.setattr(sandbox.subprocess, "run", fake_run)
        res = sandbox.run("print(1)", mode="docker", timeout=2)
        assert res.timed_out is True
        assert res.exit_code is None
        assert res.stdout == "part"

    def test_docker_unsafe_script_rejected_before_docker(self, monkeypatch):
        called = {"ran": False}
        monkeypatch.setattr(sandbox.shutil, "which", lambda _name: called.__setitem__("ran", True) or "/usr/bin/docker")
        with pytest.raises(ValueError, match="safety checks"):
            sandbox.run("import socket", mode="docker", timeout=10)
        assert called["ran"] is False