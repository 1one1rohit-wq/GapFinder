"""Stage accounting stays disjoint across attempts, threads and reporter calls."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent import coder, config, llm, loop, pipeline, repair, specs, telemetry
from reporting import number_validator, report


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
    monkeypatch.setenv("GAPFINDER_RUN_ID", "costs")
    monkeypatch.setenv("LLM_PRICING_JSON", json.dumps({
        "nano-model": {"prompt_per_million": 1, "completion_per_million": 2},
        "super-model": {"prompt_per_million": 3, "completion_per_million": 4},
    }))
    return tmp_path / "costs"


def log_call(tier, prompt, completion):
    llm._log_usage(llm.current_run_id(), tier, f"{tier}-model",
                   {"prompt_tokens": prompt, "completion_tokens": completion},
                   purpose="coder" if tier == "nano" else "repair", duration_s=0.125)


def success():
    return SimpleNamespace(files={"/outputs/x.json": b"{}"}, stderr="", stdout="",
                           exit_code=0, timed_out=False)


def test_attempts_are_disjoint_and_include_repair_latency(isolated, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])

    def generate(*a, **kw):
        log_call("nano", 101, 11)
        clock[0] += 2
        return "broken()"

    def fix(*a, **kw):
        log_call("super", 203, 23)
        clock[0] += 5
        return "fixed()"

    def sbx(script, **kw):
        clock[0] += 3
        if script == "broken()":
            return SimpleNamespace(files={}, stderr="bad", stdout="", exit_code=1, timed_out=False)
        return success()

    monkeypatch.setattr(coder, "generate", generate)
    monkeypatch.setattr(repair, "fix", fix)
    result = loop.run_step(specs.StepSpec("profile", "test", expected_outputs={"x.json": []}),
                           {}, sandbox_func=sbx)
    assert result.ok
    first, second = result.log
    assert (first["tokens_in"], second["tokens_in"]) == (101, 203)
    assert (first["tokens_out"], second["tokens_out"]) == (11, 23)
    assert (first["duration_s"], second["duration_s"]) == (5, 8)
    totals = second["stage_totals"]
    assert totals["prompt_tokens"] == 304
    assert totals["completion_tokens"] == 34
    assert totals["duration_s"] == 13
    assert totals["estimated_cost_usd"] == pytest.approx((101 + 22 + 609 + 92) / 1_000_000)
    assert totals["tiers"] == ["nano", "super"]
    assert json.loads((isolated / "run_log.json").read_text()) == result.log


def test_template_fallback_does_not_double_count_time_or_tokens(isolated, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(specs, "load_template", lambda step: "template()")

    def generate(*a, **kw):
        log_call("nano", 101, 11)
        clock[0] += 2
        return "broken()"

    def sbx(script, **kw):
        clock[0] += 3
        if script == "broken()":
            return SimpleNamespace(files={}, stderr="bad", stdout="", exit_code=1, timed_out=False)
        return success()

    monkeypatch.setattr(coder, "generate", generate)
    result = loop.run_step(specs.StepSpec("baseline", "test", expected_outputs={"x.json": []}),
                           {}, max_retries=0, sandbox_func=sbx)
    assert result.source == "template"
    template = result.log[-1]
    assert template["duration_s"] == 3
    assert template["tokens_in"] == 0
    assert template["estimated_cost_usd"] == 0
    assert template["stage_totals"]["duration_s"] == 8
    assert template["stage_totals"]["prompt_tokens"] == 101


@pytest.mark.parametrize("shared_run", [False, True])
def test_parallel_stages_and_runs_have_separate_usage(isolated, monkeypatch, shared_run):
    barrier = threading.Barrier(2)

    def generate(spec, *a, **kw):
        log_call("nano", 101 if spec.name == "explain" else 307, 11)
        barrier.wait(timeout=10)
        return "pass"

    monkeypatch.setattr(coder, "generate", generate)

    def run(stage, rid):
        return loop.run_step(specs.StepSpec(stage, "test", expected_outputs={"x.json": []}),
                             {"run_id": rid}, sandbox_func=lambda *a, **kw: success())

    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(run, "explain", "run_a")
        b = pool.submit(run, "group_metrics", "run_a" if shared_run else "run_b")
        results = [a.result(), b.result()]
    assert [r.log[0]["tokens_in"] for r in results] == [101, 307]
    for rid, stage in (("run_a", "explain"), ("run_a" if shared_run else "run_b", "group_metrics")):
        calls = llm.load_usage(rid)
        scoped = [call for call in calls if call["stage"] == stage]
        assert len(scoped) == 1 and scoped[0]["run_id"] == rid


def test_unknown_prices_and_usage_are_not_free(isolated, monkeypatch):
    with llm.usage_scope("report") as calls:
        llm._log_usage("costs", "super", "unpriced", {"prompt_tokens": 100, "completion_tokens": 10})
    assert telemetry.summarize_usage(calls)["estimated_cost_usd"] is None
    with llm.usage_scope("report") as calls:
        llm._log_usage("costs", "super", "super-model", {})
    metrics = telemetry.summarize_usage(calls)
    assert metrics["estimated_cost_usd"] is None
    assert not metrics["usage_complete"]
    for setting in ("bad JSON", '{"super-model": {}}',
                    '{"super-model":{"prompt_per_million":-1,"completion_per_million":2}}'):
        monkeypatch.setenv("LLM_PRICING_JSON", setting)
        assert telemetry.estimate_cost("super-model", {"prompt_tokens": 1, "completion_tokens": 2})[0] is None


def test_empty_reasoning_completions_are_logged(isolated, monkeypatch):
    monkeypatch.setattr(llm, "resolve_endpoint", lambda: ("https://example.test/v1", "fake"))
    monkeypatch.setattr(llm, "model_id_for", lambda *a: "super-model")
    count = [0]

    def post(*a, **kw):
        count[0] += 1
        body = {"choices": [{"message": {"content": "" if count[0] == 1 else "pass"}}],
                "usage": {"prompt_tokens": 101, "completion_tokens": 19}}
        return SimpleNamespace(status_code=200, json=lambda: body)

    monkeypatch.setattr(llm.requests, "post", post)
    with llm.usage_scope("profile") as calls:
        assert llm.chat("super", "system", "user") == "pass"
    assert len(calls) == 2
    assert telemetry.summarize_usage(calls)["prompt_tokens"] == 202
    assert len(llm.load_usage()) == 2


def test_report_cost_table_is_strictly_traceable(isolated):
    with llm.usage_scope("profile") as calls:
        log_call("nano", 12345, 678)
        loop.record_stage("profile", "generated", 12.345, calls)
    facts = report.load_facts(isolated)
    markdown = report.template_report(facts)
    assert "| profile | nano | 12345 | 678 |" in markdown
    assert number_validator.validate(markdown, facts) == []
    assert number_validator.validate(markdown + markdown, facts)
    for real, fake in (("12345", "42"), ("678", "12345"), ("12.345", "12.346"),
                       ("0.013701", "0.013702")):
        assert real in markdown
        assert number_validator.validate(markdown.replace(real, fake), facts)
    assert report.with_cost_table(markdown, facts).count(number_validator.COST_HEADING) == 1
    clean, source = report.generate_report(facts, chat=lambda *a, **kw: "# Report\nAll done.")
    assert source == "llm" and number_validator.COST_HEADING in clean
    assert number_validator.validate(clean, facts) == []


def test_pipeline_table_includes_reporter_usage(isolated, tmp_path, monkeypatch):
    csv = tmp_path / "input.csv"
    csv.write_text("target,group\n0,A\n1,B\n")
    profile = {"columns": {"target": "int64", "group": "object"},
               "target_counts": {"0": 1, "1": 1}, "group_counts": {"A": 1, "B": 1}}

    def run_step(spec, context, **kw):
        return loop.StepResult("profile", True, "template", files={"profile.json": json.dumps(profile).encode()})

    monkeypatch.setattr(pipeline.loop, "run_step", run_step)
    monkeypatch.setattr(pipeline.planner, "plan_for", lambda *a, **kw: {"steps": []})
    monkeypatch.setattr(pipeline, "_render_charts", lambda *a: None)

    def chat(*a, **kw):
        log_call("super", 123, 37)
        return "# Fairness Audit Report\nDone."

    result = pipeline.run_audit(csv, {"mode": "train"}, run_id="costs", chat=chat)
    assert result.ok
    facts = report.load_facts(isolated)
    assert "| report | super | 123 | 37 |" in result.report_md
    assert number_validator.validate(result.report_md, facts) == []
    assert facts["run_log"][-1]["step"] == "report"
    assert facts["run_log"][-1]["stage_totals"]["prompt_tokens"] == 123
