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