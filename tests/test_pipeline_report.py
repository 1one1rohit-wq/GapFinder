"""Task 06 tests: number validator, planner, report generator, and the full
pipeline (Mode A and Mode B) through the local sandbox with an offline LLM."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from agent import config, llm, pipeline, planner
from reporting import number_validator, report as report_mod

BASE = Path(__file__).resolve().parent.parent


def adult_facts() -> dict:
    """A small merged-facts dict shaped like a real run (values are not the real
    adult numbers, just enough to exercise the validator)."""
    return {
        "config": {"mode": "train", "target_col": "income", "sensitive_col": "sex"},
        "profile": {"n_rows": 48842, "target_col": "income", "sensitive_col": "sex"},
        "group_metrics": {
            "overall": {"accuracy": 0.867262, "auroc": 0.919439},
            "groups": {
                "Female": {"n": 4917, "accuracy": 0.932479, "recall": 0.488970,
                           "precision": 0.83125, "fpr": 0.012348, "selection_rate": 0.065080},
                "Male": {"n": 9736, "accuracy": 0.834326, "recall": 0.609385,
                         "precision": 0.798319, "fpr": 0.067316, "selection_rate": 0.232230},
            },
            "gaps": {"equal_opportunity": {"gap": 0.120414, "worse_group": "Female",
                                           "better_group": "Male"}},
        },
        "flags": {"flags": [{"metric": "equal_opportunity", "gap": 0.120414,
                             "severity": "HIGH", "worse_group": "Female",
                             "better_group": "Male"}],
                  "primary_gap": {"metric": "equal_opportunity", "gap": 0.120414}},
        "mitigation_results": {"method": "reweighting", "verdict": "improved",
                               "before": {"accuracy": 0.867262, "equal_opportunity": 0.120414},
                               "after": {"accuracy": 0.852100, "equal_opportunity": 0.086000},
                               "delta": {"accuracy": -0.015162, "equal_opportunity": -0.034414},
                               "accuracy_cost": 0.015162},
    }


class TestNumberValidator:
    def test_planted_fake_number_flagged(self):
        report = "# Report\nOverall accuracy is 99.9%."
        unmatched = number_validator.validate(report, adult_facts())
        assert "99.9%" in unmatched

    def test_planted_raw_fake_number_flagged(self):
        report = "# Report\nThe gap is 0.9999."
        unmatched = number_validator.validate(report, adult_facts())
        assert any("0.9999" in u for u in unmatched)

    def test_correct_report_passes(self):
        report = (
            "# Report\n"
            "Overall accuracy is 86.7% and AUROC is 91.9%.\n"
            "Group Female (n=4917) has recall 48.9% and fpr 1.2%.\n"
            "The equal opportunity gap is 0.120, HIGH, worse group Female.\n"
            "Mitigation reweighting: gap 0.120 -> 0.086, accuracy cost 0.015 points.\n"
            "Seed 42, 70/30 split.\n"
        )
        assert number_validator.validate(report, adult_facts()) == []

    def test_thousands_separator_normalized(self):
        report = "Group Male has n = 9,736 rows."
        # 9736 is in the facts, so it must pass after comma normalization.
        assert number_validator.validate(report, adult_facts()) == []

    def test_section_numbers_and_years_allowed(self):
        report = "# Report\n## 5. Mitigation\nRun in 2026 with 2 groups and 3 seeds."
        assert number_validator.validate(report, adult_facts()) == []

    def test_extract_numbers_percent_flag(self):
        toks = number_validator.extract_numbers("accuracy 86.7%, gap 0.120")
        flags = {t[2] for t in toks}
        assert flags == {True, False}

    def test_scientific_notation_and_rounded_small_percentages(self):
        facts = adult_facts()
        facts["group_metrics"]["groups"]["Female"]["tiny_delta"] = 0.00414
        facts["group_metrics"]["groups"]["Male"]["tiny_rate"] = 0.00012
        report = (
            "# Report\n"
            "Tiny delta is 0.4% (4.14e-03) and tiny rate is 1.2e-04 (0.01%).\n"
            "Labels like >50K, v2, and 1e5px are ignored, as is 1e500.\n"
        )
        assert number_validator.validate(report, facts) == []

    def test_fabricated_scientific_notation_still_flagged(self):
        facts = adult_facts()
        report = "# Report\nThe fabricated delta is 9.9e-02 and fake rate is 2.5%."
        unmatched = number_validator.validate(report, facts)
        assert "9.9e-02" in unmatched
        assert "2.5%" in unmatched


class TestPlanner:
    def _profile(self, target_counts=None, group_counts=None):
        return {
            "target_counts": target_counts or {"0": 100, "1": 50},
            "group_counts": group_counts or {"A": 80, "B": 70},
            "columns": {"income": "object", "sex": "object"},
        }

    def test_default_plan_train(self):
        plan = planner.default_plan({"mode": "train", "target_col": "income",
                                     "sensitive_col": "sex"})
        assert plan["steps"] == ["baseline", "group_metrics", "explain", "flag", "mitigate"]

    def test_default_plan_predictions(self):
        plan = planner.default_plan({"mode": "predictions", "pred_col": "y_pred",
                                     "target_col": "y_true", "sensitive_col": "sex"})
        assert plan["steps"] == ["ingest_predictions", "group_metrics", "flag"]

    def test_predictions_with_score_adds_threshold(self):
        plan = planner.default_plan({"mode": "predictions", "pred_col": "y_pred",
                                     "score_col": "y_score", "target_col": "y_true",
                                     "sensitive_col": "sex"})
        assert plan["steps"] == ["ingest_predictions", "group_metrics", "flag", "threshold_mitigate"]

    def test_target_not_binary_error(self):
        profile = self._profile(target_counts={"0": 100, "1": 50, "2": 10})
        res = planner.plan_for(profile, {"mode": "train"})
        assert res == {"error": "target_not_binary"}

    def test_single_group_error(self):
        profile = self._profile(group_counts={"A": 100})
        res = planner.plan_for(profile, {"mode": "train"})
        assert res == {"error": "single_group"}

    def test_llm_garbage_falls_back_to_default(self, monkeypatch):
        def chat(*a, **k):
            return "not json at all"
        res = planner.plan_for(self._profile(), {"mode": "train"}, chat=chat)
        assert res["steps"] == planner.DEFAULT_PLAN_TRAIN

    def test_llm_valid_json_used(self, monkeypatch):
        def chat(*a, **k):
            return json.dumps({"steps": ["baseline", "flag"], "exclude_columns": [],
                               "warnings": [], "notes": "ok"})
        res = planner.plan_for(self._profile(), {"mode": "train"}, chat=chat)
        assert res["steps"] == ["baseline", "flag"]

    def test_llm_bad_step_rejected(self, monkeypatch):
        def chat(*a, **k):
            return json.dumps({"steps": ["baseline", "do_evil"], "exclude_columns": [],
                               "warnings": [], "notes": ""})
        res = planner.plan_for(self._profile(), {"mode": "train"}, chat=chat)
        assert res["steps"] == planner.DEFAULT_PLAN_TRAIN

    def test_offline_uses_default(self, monkeypatch):
        monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
        res = planner.plan_for(self._profile(), {"mode": "train"}, chat=lambda *a, **k: None)
        assert res["steps"] == planner.DEFAULT_PLAN_TRAIN


class TestReport:
    def _run_dir(self, tmp_path) -> Path:
        rd = tmp_path / "run1"
        rd.mkdir(exist_ok=True)
        facts = adult_facts()
        for name in ("profile", "group_metrics", "flags", "mitigation_results", "config"):
            (rd / f"{name}.json").write_text(json.dumps(facts[name]), encoding="utf-8")
        return rd

    def test_template_report_passes_validator(self, tmp_path):
        rd = self._run_dir(tmp_path)
        facts = report_mod.load_facts(rd)
        cfg = facts.get("config") or {}
        report = report_mod.template_report(facts, cfg)
        merged = {"config": cfg, **facts}
        assert number_validator.validate(report, merged) == []

    def test_template_report_has_required_sections(self, tmp_path):
        rd = self._run_dir(tmp_path)
        facts = report_mod.load_facts(rd)
        report = report_mod.template_report(facts, facts.get("config") or {})
        for section in ("## Headline", "## 1. Model Performance", "## 2. Subgroup Results",
                        "## 3. Flagged Gaps", "## 4. What Drives the Gap",
                        "## 5. Mitigation", "## 6. Limitations", "## 7. Reproducibility"):
            assert section in report

    def test_template_report_no_biased_language(self, tmp_path):
        rd = self._run_dir(tmp_path)
        facts = report_mod.load_facts(rd)
        report = report_mod.template_report(facts, facts.get("config") or {})
        assert "biased" not in report.lower()
        assert "discriminatory" not in report.lower()

    def test_generate_report_falls_back_when_llm_invents(self, tmp_path, monkeypatch):
        rd = self._run_dir(tmp_path)
        facts = report_mod.load_facts(rd)
        cfg = facts.get("config") or {}

        def lying_chat(*a, **k):
            return "# Report\nOverall accuracy is 99.9%."

        monkeypatch.setattr("reporting.report._has_key", lambda: True)
        report, source = report_mod.generate_report(facts, cfg, chat=lying_chat)
        assert source == "template"
        assert "99.9%" not in report

    def test_generate_report_llm_when_clean(self, tmp_path, monkeypatch):
        rd = self._run_dir(tmp_path)
        facts = report_mod.load_facts(rd)
        cfg = facts.get("config") or {}

        def good_chat(*a, **k):
            return report_mod.template_report(facts, cfg)

        monkeypatch.setattr("reporting.report._has_key", lambda: True)
        report, source = report_mod.generate_report(facts, cfg, chat=good_chat)
        assert source == "llm"

    def test_charts_render(self, tmp_path):
        from reporting.charts import before_after_chart, group_metrics_chart
        facts = adult_facts()
        p1 = tmp_path / "groups.png"
        p2 = tmp_path / "ba.png"
        group_metrics_chart(facts["group_metrics"], str(p1))
        before_after_chart(facts["mitigation_results"], str(p2))
        assert p1.stat().st_size > 0
        assert p2.stat().st_size > 0


class TestPipeline:
    @pytest.fixture
    def offline_env(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path / "outputs")
        monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
        monkeypatch.setenv("SANDBOX_MODE", "local")

    def _write_csv(self, tmp_path, df) -> Path:
        p = tmp_path / "data.csv"
        df.to_csv(p, index=False)
        return p

    def test_full_audit_mode_a(self, offline_env, tmp_path, monkeypatch):
        from tests.make_synthetic import make_synthetic
        dat = make_synthetic(n_rows=900, seed=42)
        csv_path = self._write_csv(tmp_path, dat)
        events = []
        res = pipeline.run_audit(
            csv_path,
            {"mode": "train", "target_col": "target", "sensitive_col": "group"},
            run_id="pipelineA", on_event=events.append,
        )
        assert res.ok, res.error
        assert res.report_md
        assert res.run_dir is not None
        assert (res.run_dir / "report.md").exists()
        assert (res.run_dir / "group_metrics.json").exists()
        assert (res.run_dir / "flags.json").exists()
        assert (res.run_dir / "mitigation_results.json").exists()
        assert (res.run_dir / "profile.json").exists()
        assert any(e["type"] == "step_start" for e in events)
        assert any(e["type"] == "done" for e in events)

    def test_audit_mode_b(self, offline_env, tmp_path):
        from tests.make_synthetic import make_predictions, make_synthetic
        dat = make_synthetic(n_rows=900, seed=7)
        preds = make_predictions(dat["group"].to_numpy(), dat["target"].to_numpy(),
                                 recall_a=0.90, recall_b=0.72, seed=3)
        preds["score"] = preds["y_prob"]
        preds = preds.rename(columns={"y_true": "truth", "y_pred": "pred"})
        preds.drop(columns=["y_prob"], inplace=True)
        csv_path = self._write_csv(tmp_path, preds)
        res = pipeline.run_audit(
            csv_path,
            {"mode": "predictions", "target_col": "truth", "pred_col": "pred",
             "score_col": "score", "sensitive_col": "group"},
            run_id="pipelineB",
        )
        assert res.ok, res.error
        # no SHAP / no reweighting in Mode B
        assert not (res.run_dir / "shap_summary.json").exists()
        mr = json.loads((res.run_dir / "mitigation_results.json").read_text(encoding="utf-8"))
        assert mr["method"] == "threshold_adjustment"
        assert "Scope of this audit" in res.report_md

    def test_non_binary_target_friendly_error(self, offline_env, tmp_path):
        import pandas as pd
        df = pd.DataFrame({"y": [0, 1, 2, 0], "g": ["A", "A", "B", "B"],
                           "f1": [1, 2, 3, 4]})
        csv_path = self._write_csv(tmp_path, df)
        res = pipeline.run_audit(csv_path, {"mode": "train", "target_col": "y",
                                            "sensitive_col": "g"}, run_id="errA")
        assert not res.ok
        assert "binary" in res.error.lower()

    def test_single_group_friendly_error(self, offline_env, tmp_path):
        from tests.make_synthetic import make_synthetic
        dat = make_synthetic(n_rows=100, seed=42)
        dat["group"] = "A"
        csv_path = self._write_csv(tmp_path, dat)
        res = pipeline.run_audit(csv_path, {"mode": "train", "target_col": "target",
                                            "sensitive_col": "group"}, run_id="errB")
        assert not res.ok
        assert "two groups" in res.error.lower()
