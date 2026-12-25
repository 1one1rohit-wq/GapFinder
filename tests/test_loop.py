"""End-to-end-ish tests for agent/loop.run_step with an injected sandbox and a
stubbed LLM, so no network or real model is needed."""

import json

import pytest

from agent import config, llm, loop, specs
from agent.loop import StepResult

PROFILE_EXPECTED = specs.profile_spec("/data/toy.csv").expected_outputs
BASELINE_EXPECTED = specs.baseline_spec("/data/toy.csv").expected_outputs


class FakeSandboxResult:
    def __init__(self, stderr="", stdout="", exit_code=0, timed_out=False, files=None):
        self.stderr = stderr
        self.stdout = stdout
        self.exit_code = exit_code
        self.timed_out = timed_out
        self.files = files or {}


def _profile_json() -> bytes:
    return json.dumps(
        {"n_rows": 200, "n_columns": 6, "columns": {"age": "int64", "target": "int64"},
         "missing_rate": {"age": 0.0},
         "target_counts": {"0": 100, "1": 100},
         "group_counts": {"A": 100, "B": 100}, "valid": True, "warnings": []}
    ).encode()


def _baseline_files() -> dict:
    return {
        "/outputs/model_metrics.json": json.dumps(
            {"models": {}, "best_model": "lr", "warnings": []}
        ).encode(),
        "/outputs/predictions.csv": b"y_true,y_pred,y_prob,group,row_id\n1,0,0.1,A,0\n",
    }


SAFE_SCRIPT = "import pandas as pd\ndf = pd.read_csv('/data/toy.csv')\nprint(df.shape)\n"
UNSAFE_SCRIPT = "import requests\nrequests.get('http://x')\n"


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Direct outputs/ to tmp_path and pick a unique run id."""
    monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
    monkeypatch.setenv("GAPFINDER_RUN_ID", "testrun")
    monkeypatch.setattr(llm, "chat", _always_raise())
    yield tmp_path


def _always_raise():
    def _chat(*args, **kwargs):
        raise llm.LLMError("no model in tests")
    return _chat


def _stub_chat(monkeypatch, coder_scripts, repair_scripts=None, purpose_fn=None):
    """llm.chat returns from coder_scripts for purpose=coder, repair_scripts for repair."""
    calls = {"coder": 0, "repair": 0}

    def _chat(tier, system, user, **kwargs):
        purpose = kwargs.get("purpose")
        calls[purpose] += 1
        # hardening for the repair failure test: purpose_fn decides
        if purpose_fn is not None:
            return purpose_fn(tier, system, user, calls, **kwargs)
        if purpose == "coder":
            idx = min(calls["coder"] - 1, len(coder_scripts) - 1)
            return coder_scripts[idx]
        if purpose == "repair":
            idx = min(calls["repair"] - 1, len(repair_scripts or []) - 1)
            return (repair_scripts or [""])[idx]
        raise AssertionError(f"unexpected purpose {purpose}")

    monkeypatch.setattr(llm, "chat", _chat)
    return calls


class TestHappyPath:
    def test_generated_success(self, isolated, monkeypatch):
        _stub_chat(monkeypatch, coder_scripts=[SAFE_SCRIPT])

        def fake_sbx(script, files=None, timeout=None, output_paths=()):
            return FakeSandboxResult(stdout="197x6", files={"/outputs/profile.json": _profile_json()})

        result = run_with(isolated, "profile", fake_sbx)
        assert result.ok
        assert result.source == "generated"
        assert result.attempts == 1
        assert "profile.json" in result.files
        assert len(result.log) == 1
        assert result.log[0]["ok"] is True

    def test_output_paths_forwarded_to_sandbox(self, isolated, monkeypatch):
        _stub_chat(monkeypatch, coder_scripts=[SAFE_SCRIPT])
        seen = {}

        def fake_sbx(script, files=None, timeout=None, output_paths=()):
            seen["output_paths"] = output_paths
            return FakeSandboxResult(stdout="ok", files={"/outputs/profile.json": _profile_json()})

        run_with(isolated, "profile", fake_sbx)
        assert seen["output_paths"] == ("/outputs/profile.json",)

    def test_run_log_is_valid_json_list(self, isolated, monkeypatch):
        _stub_chat(monkeypatch, coder_scripts=[SAFE_SCRIPT])

        def fake_sbx(script, files=None, timeout=None, output_paths=()):
            return FakeSandboxResult(stdout="197x6", files={"/outputs/profile.json": _profile_json()})

        run_with(isolated, "profile", fake_sbx)
        log_path = isolated / "testrun" / "run_log.json"
        data = json.loads(log_path.read_text(encoding="utf-8"))
        assert isinstance(data, list)
        assert data[0]["step"] == "profile"
        assert data[0]["source"] == "generated"


class TestUnsafeScriptNeverHitsSandbox:
    def test_unsafe_rejected_then_template(self, isolated, monkeypatch):
        sandbox_calls = []
        _stub_chat(monkeypatch, coder_scripts=[UNSAFE_SCRIPT], repair_scripts=[UNSAFE_SCRIPT])

        def fake_sbx(*a, **kw):
            sandbox_calls.append(a[0])
            return FakeSandboxResult(stdout="ok", files={"/outputs/profile.json": _profile_json()})

        result = run_with(isolated, "profile", fake_sbx)
        # generated attempt + 3 repairs all unsafe -> template runs once
        assert result.ok
        assert result.source == "template"
        assert len(sandbox_calls) == 1  # only the template attempt reached the sandbox
        assert result.log[0]["source"] == "generated"
        assert all(not e["ok"] for e in result.log[1:-1])
        assert result.log[-1]["source"] == "template"


class TestRepairPath:
    def test_bad_first_then_repaired(self, isolated, monkeypatch):
        def purpose_fn(tier, system, user, calls, **kw):
            if kw.get("purpose") == "coder":
                return "import json\nwith open('/outputs/p.json','w') as f:\n    json.dump({'n_rows': 1}, f)\n"
            return PROFILE_FIXED

        _stub_chat(monkeypatch, coder_scripts=["placeholder"], purpose_fn=purpose_fn)
        calls = []

        def fake_sbx(script, files=None, timeout=None, output_paths=()):
            calls.append(script)
            if script == PROFILE_FIXED.strip():
                return FakeSandboxResult(stdout="x", files={"/outputs/profile.json": _profile_json()})
            return FakeSandboxResult(stdout="x", files={"/outputs/profile.json": json.dumps({"n_rows": 1}).encode()})

        result = run_with(isolated, "profile", fake_sbx)
        assert result.ok
        assert result.source == "repaired"
        assert result.attempts == 2
        assert result.log[0]["source"] == "generated"
        assert result.log[0]["ok"] is False
        assert result.log[1]["source"] == "repaired"
        assert result.log[1]["ok"] is True
        diff = result.log[1]["script_diff"]
        assert diff["base_attempt"] == 0
        assert diff["attempt"] == 1
        assert diff["redacted"] is True
        assert "@@" in diff["unified"]
        assert "script_diff" not in result.log[0]

    def test_diff_is_logged_and_streamed_for_failed_repairs(self, isolated, monkeypatch):
        _stub_chat(monkeypatch, coder_scripts=["broken()"], repair_scripts=["fix_one()", "fix_two()"])
        events = []

        def fake_sbx(script, **kwargs):
            if script in ("broken()", "fix_one()", "fix_two()"):
                return FakeSandboxResult(exit_code=1, stderr="failed")
            return FakeSandboxResult(files={"/outputs/profile.json": _profile_json()})

        result = loop.run_step(specs.profile_spec("/data/toy.csv"), {}, max_retries=2,
                               sandbox_func=fake_sbx, on_attempt=events.append)
        stored = json.loads((isolated / "testrun" / "run_log.json").read_text())
        assert stored == events == result.log
        assert "-broken()" in events[1]["script_diff"]["unified"]
        assert "-broken()" in events[2]["script_diff"]["unified"]
        assert "+fix_two()" in events[2]["script_diff"]["unified"]
        assert "script_diff" not in events[-1]  # template fallback


PROFILE_FIXED = (
    "import json\n"
    "with open('/outputs/profile.json','w') as f:\n"
    "    json.dump({'n_rows': 1, 'n_columns': 2, 'columns': {}, 'missing_rate': {}, 'target_counts': {}, 'group_counts': {}, 'valid': True, 'warnings': []}, f)\n"
)


class TestTimeouts:
    def test_all_timeouts_fall_back_to_template(self, isolated, monkeypatch):
        _stub_chat(monkeypatch, coder_scripts=[SAFE_SCRIPT], repair_scripts=[SAFE_SCRIPT])
        calls = []

        def fake_sbx(*a, **kw):
            calls.append(a[0])
            if len(calls) <= 4:  # generated + 3 repairs all hang
                return FakeSandboxResult(stderr="", exit_code=1, timed_out=True)
            return FakeSandboxResult(stdout="ok", files={"/outputs/profile.json": _profile_json()})

        result = run_with(isolated, "profile", fake_sbx)
        assert result.ok
        assert result.source == "template"
        assert any("timed out" in e["error_snippet"] for e in result.log)


class TestExitCodeFailure:
    def test_nonzero_exit_code_falls_back(self, isolated, monkeypatch):
        _stub_chat(monkeypatch, coder_scripts=[SAFE_SCRIPT], repair_scripts=[SAFE_SCRIPT])
        calls = []

        def fake_sbx(*a, **kw):
            calls.append(a[0])
            if len(calls) <= 4:
                return FakeSandboxResult(stderr="boom", exit_code=3)
            return FakeSandboxResult(stdout="ok", files={"/outputs/profile.json": _profile_json()})

        result = run_with(isolated, "profile", fake_sbx)
        assert result.ok
        assert result.source == "template"
        assert result.log[0]["error_snippet"]


class TestGenerationError:
    def test_llm_error_falls_back_to_template(self, isolated, monkeypatch):
        counter = {"n": 0}

        def _chat(*args, **kwargs):
            counter["n"] += 1
            raise llm.LLMError("API down")

        monkeypatch.setattr(llm, "chat", _chat)

        def fake_sbx(*a, **kw):
            return FakeSandboxResult(stdout="ok", files={"/outputs/profile.json": _profile_json()})

        result = run_with(isolated, "profile", fake_sbx)
        assert result.ok
        assert result.source == "template"
        assert result.log[0]["error_snippet"].startswith("generation failed")


def run_with(tmpdir_root, step_name, fake_sbx) -> StepResult:
    """Invoke run_step with the given fake sandbox into a unique run dir."""
    spec = specs.profile_spec("/data/toy.csv") if step_name == "profile" else specs.baseline_spec("/data/toy.csv")
    context = {
        "files": {},
        "schema": {},
        "target": "target",
        "sensitive": "group",
        "excluded": [],
    }
    return loop.run_step(spec, context, max_retries=3, sandbox_func=fake_sbx)
