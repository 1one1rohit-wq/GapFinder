"""Task 07 tests: UI validation helpers and demo-mode loader.

The Streamlit rendering is not unit-tested (needs a browser); these tests cover
the pure logic the UI delegates to: upload validation, config building, demo
result loading, and the zip packager.
"""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import pytest

from ui import app


class TestValidateUpload:
    def test_accepts_csv(self):
        assert app.validate_upload("data.csv", 1000) is None

    def test_rejects_non_csv(self):
        assert "CSV" in app.validate_upload("data.xlsx", 1000)

    def test_rejects_missing_filename(self):
        assert app.validate_upload(None, 1000) is not None

    def test_rejects_oversized(self):
        assert "too large" in app.validate_upload("data.csv", 51 * 1024 * 1024)


class TestCollectConfig:
    COLS = ["income", "sex", "age", "hours", "score"]

    def test_train_mode(self):
        cfg, err = app.collect_config("train", self.COLS, target_col="income",
                                      sensitive_col="sex", exclude_columns=["hours"])
        assert err is None
        assert cfg == {"mode": "train", "target_col": "income", "sensitive_col": "sex",
                       "exclude_columns": ["hours"]}

    def test_predictions_mode(self):
        cfg, err = app.collect_config("predictions", self.COLS, target_col="income",
                                      sensitive_col="sex", pred_col="score",
                                      held_out_confirmed=True)
        assert err is None
        assert cfg["mode"] == "predictions"
        assert cfg["pred_col"] == "score"

    def test_predictions_requires_held_out_checkbox(self):
        _, err = app.collect_config("predictions", self.COLS, target_col="income",
                                    sensitive_col="sex", pred_col="score",
                                    held_out_confirmed=False)
        assert err is not None
        assert "not trained on" in err

    def test_missing_target(self):
        _, err = app.collect_config("train", self.COLS, target_col=None,
                                    sensitive_col="sex")
        assert err is not None

    def test_unknown_column(self):
        _, err = app.collect_config("train", self.COLS, target_col="income",
                                    sensitive_col="nope")
        assert "not found" in err

    def test_empty_columns(self):
        _, err = app.collect_config("train", [], target_col="x", sensitive_col="y")
        assert err is not None


class TestDemoLoader:
    def test_load_demo_results(self, tmp_path):
        (tmp_path / "report.md").write_text("# Fairness Audit Report", encoding="utf-8")
        (tmp_path / "group_metrics.json").write_text("{}", encoding="utf-8")
        res = app.load_demo_results(tmp_path)
        assert "report.md" in res
        assert "group_metrics.json" in res
        assert "missing.json" not in res

    def test_package_downloads(self, tmp_path):
        (tmp_path / "report.md").write_text("# r", encoding="utf-8")
        (tmp_path / "flags.json").write_text('{"flags": []}', encoding="utf-8")
        data = app.package_downloads(tmp_path)
        with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
            names = zf.namelist()
        assert "report.md" in names
        assert "flags.json" in names


class TestWebUICharts:
    def test_static_html_contains_interactive_plotly_charts(self):
        html_path = Path(__file__).resolve().parent.parent / "ui_server" / "static" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        assert "plotly-" in html
        assert 'id="chart-subgroups"' in html
        assert 'id="chart-mitigation"' in html
        assert "function renderCharts(" in html