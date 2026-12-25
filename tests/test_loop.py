"""End-to-end-ish tests for agent/loop.run_step with an injected sandbox and a
stubbed LLM, so no network or real model is needed."""

import json

import pytest

from agent import code_utils, config, llm, loop, repair, specs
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


class TestStructuredRepair:
    @staticmethod
    def patch(*edits):
        return json.dumps({"edits": [{"search": old, "replace": new} for old, new in edits]})

    def test_patch_preserves_unrelated_code_and_runs_on_first_repair(self, isolated, monkeypatch):
        original = SAFE_SCRIPT + "# preserve this comment\n"
        patched = original.replace("df.shape", "df.size")
        calls = _stub_chat(monkeypatch, [original], [self.patch(("df.shape", "df.size"))])
        seen = []

        def fake_sbx(script, **kwargs):
            seen.append(script)
            if "df.size" in script:
                return FakeSandboxResult(files={"/outputs/profile.json": _profile_json()})
            return FakeSandboxResult(exit_code=1, stderr="use size")

        result = run_with(isolated, "profile", fake_sbx)
        assert result.ok and result.source == "repaired" and result.attempts == 2
        # Coder strips outer whitespace; patch application preserves everything else.
        assert seen == [original.strip(), patched.strip()]
        assert calls == {"coder": 1, "repair": 1}

    def test_multiple_edits_apply_in_order_with_deletion(self, monkeypatch):
        source = "# keep\nx = 1\nprint(x)\n"
        patch = self.patch(("x = 1", "x = 2"), ("x = 2", "x = 3"), ("print(x)\n", ""))
        monkeypatch.setattr(llm, "chat", lambda *a, **kw: f"```json\n{patch}\n```")
        assert repair.fix(source, loop._FailBox("bad"), specs.profile_spec("x"), {}, 1) == "# keep\nx = 3\n"

    @pytest.mark.parametrize("response", [
        '{"edits":',
        '{"edits": []}',
        '{"edits": "not a list"}',
        '{"edits": [{"search": "", "replace": "x"}]}',
        '{"edits": [{"search": "missing", "replace": "x"}]}',
        '{"edits": [{"search": "1", "replace": "2"}]}',  # ambiguous
        '{"edits": [{"search": "x = 1", "replace": "x = 1"}]}',  # no-op
        '{"edits": [{"search": "x = 1", "replace": null}]}',
        '{"edits": [{"search": "x = 1"}]}',
        '{"unexpected": []}',
        '[{"search": "x = 1", "replace": "x = 2"}]',
        '{"edits": [{"search": "x = 1", "replace": "def ("}]}',
        '{"edits": [{"search": "x = 1", "replace": "return 1"}]}',
        '{"edits": [{"search": "x = 1", "replace": "break"}]}',
        "",  # empty response
        "--- a/script.py\n+++ b/script.py\n@@ -1 +1 @@\n-x = 1\n+x = 2",
    ])
    def test_invalid_patch_requests_full_script_once(self, monkeypatch, response):
        source = "x = 1\ny = 1\n"
        seen = []

        def chat(tier, system, user, **kwargs):
            seen.append((system, user, kwargs))
            return response if len(seen) == 1 else "```python\nx = 2\ny = 1\n```"

        monkeypatch.setattr(llm, "chat", chat)
        assert repair.fix(source, loop._FailBox("bad"), specs.profile_spec("x"), {}, 1) == "x = 2\ny = 1"
        assert len(seen) == 2
        assert source in seen[1][1]
        assert "ORIGINAL" in seen[1][1]
        assert all(call[2]["purpose"] == "repair" for call in seen)

    def test_partial_patch_is_discarded_before_fallback(self, monkeypatch):
        source = "x = 1\n"
        seen = []

        def chat(tier, system, user, **kwargs):
            seen.append(user)
            return self.patch(("x = 1", "x = 2"), ("missing", "pass")) if len(seen) == 1 else "x = 3"

        monkeypatch.setattr(llm, "chat", chat)
        assert repair.fix(source, loop._FailBox("bad"), specs.profile_spec("x"), {}, 1) == "x = 3"
        assert source in seen[1] and "x = 2" not in seen[1]

    def test_overlapping_search_matches_are_ambiguous(self):
        with pytest.raises(repair.RepairError, match="exactly once"):
            repair._apply_edits("aaa = 1", {"edits": [{"search": "aa", "replace": "b"}]})

    def test_edit_count_is_bounded(self):
        with pytest.raises(repair.RepairError, match="1 to 32"):
            repair._apply_edits("x = 1", {"edits": [{"search": "x", "replace": "y"}] * 33})

    @pytest.mark.parametrize("response", ["", "def (", "return 1", "break", '{"edits": []}'])
    def test_failed_full_script_fallback_is_bounded(self, monkeypatch, response):
        calls = []

        def chat(*args, **kwargs):
            calls.append(args)
            return response

        monkeypatch.setattr(llm, "chat", chat)
        with pytest.raises(repair.RepairError):
            repair.fix("x = 1", loop._FailBox("bad"), specs.profile_spec("x"), {}, 1)
        assert len(calls) == 2

    @pytest.mark.parametrize("replacement", ["import requests", "eval('1')", "open('/data/x', 'w')"])
    def test_patched_script_is_safety_checked_before_sandbox(self, isolated, monkeypatch, replacement):
        _stub_chat(monkeypatch, ["broken()"], [self.patch(("broken()", replacement))])
        safety_checks, sandbox_calls = [], []
        original_check = code_utils.is_safe

        def check(script):
            safety_checks.append(script)
            return original_check(script)

        def fake_sbx(script, **kwargs):
            sandbox_calls.append(script)
            if script == "broken()":
                return FakeSandboxResult(exit_code=1, stderr="bad")
            return FakeSandboxResult(files={"/outputs/profile.json": _profile_json()})

        monkeypatch.setattr(code_utils, "is_safe", check)
        result = loop.run_step(specs.profile_spec("/data/toy.csv"), {}, max_retries=1, sandbox_func=fake_sbx)
        assert result.ok and result.source == "template"
        assert replacement in safety_checks
        assert replacement not in sandbox_calls
        assert "banned construct" in result.log[1]["error_snippet"]

    def test_fallback_failure_returns_to_template_loop(self, isolated, monkeypatch):
        calls = _stub_chat(monkeypatch, ["broken()"], ['{"edits": []}'])

        def fake_sbx(script, **kwargs):
            if script == "broken()":
                return FakeSandboxResult(exit_code=1, stderr="bad")
            return FakeSandboxResult(files={"/outputs/profile.json": _profile_json()})

        result = loop.run_step(specs.profile_spec("/data/toy.csv"), {}, max_retries=1, sandbox_func=fake_sbx)
        assert result.ok and result.source == "template"
        assert calls["repair"] == 2
        assert "repair failed" in result.log[1]["error_snippet"]

    @pytest.mark.parametrize("unsafe", ["import requests", "eval('1')", "open('/data/x', 'w')"])
    def test_full_script_fallback_is_safety_checked(self, isolated, monkeypatch, unsafe):
        calls = _stub_chat(monkeypatch, ["broken()"], ['{"edits": []}', unsafe])
        executed = []

        def fake_sbx(script, **kwargs):
            executed.append(script)
            if script == "broken()":
                return FakeSandboxResult(exit_code=1, stderr="bad")
            return FakeSandboxResult(files={"/outputs/profile.json": _profile_json()})

        result = loop.run_step(specs.profile_spec("/data/toy.csv"), {},
                               max_retries=1, sandbox_func=fake_sbx)
        assert calls["repair"] == 2
        assert unsafe not in executed
        assert result.ok and result.source == "template"
        assert "banned construct" in result.log[1]["error_snippet"]

    def test_legacy_full_script_needs_no_second_request(self, monkeypatch):
        calls = []

        def chat(*args, **kwargs):
            calls.append(args)
            return "```python\nprint('fixed')\n```"

        monkeypatch.setattr(llm, "chat", chat)
        assert repair.fix("broken()", loop._FailBox("bad"), specs.profile_spec("x"), {}, 1) == "print('fixed')"
        assert len(calls) == 1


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
