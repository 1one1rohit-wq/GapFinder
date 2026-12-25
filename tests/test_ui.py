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
        assert "report.html" in names


class TestReportExports:
    def _write_run(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.md").write_text(
            "# Fairness Audit Report\n\n"
            "## 1. Summary\n\n"
            "Overall **accuracy** is `86.7%` <script>alert(1)</script>.\n\n"
            "| Group | n |\n| --- | --- |\n| Female | 10 |\n\n"
            "- Item one\n- Item two\n",
            encoding="utf-8",
        )
        tiny_png = b"\x89PNG\r\n\x1a\nfake-png-bytes"
        for name in ("group_metrics.png", "mitigation.png", "shap_bar.png"):
            (run_dir / name).write_bytes(tiny_png)

    def test_export_html_inlines_charts_and_escapes_html(self, tmp_path):
        from reporting import report as report_mod

        self._write_run(tmp_path)
        out_path = tmp_path / "standalone.html"
        doc = report_mod.export_html(tmp_path, output_path=out_path)
        assert out_path.read_text(encoding="utf-8") == doc
        assert "<h1>Fairness Audit Report</h1>" in doc
        assert "<table>" in doc and "<th>Group</th>" in doc
        assert "<ul>" in doc and "<li>Item one</li>" in doc
        assert "<strong>accuracy</strong>" in doc
        assert "<code>86.7%</code>" in doc
        assert "<script>alert(1)</script>" not in doc
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
        assert doc.count("data:image/png;base64,") == 3

    def test_export_html_omits_missing_charts(self, tmp_path):
        from reporting import report as report_mod

        (tmp_path / "report.md").write_text("# Report\n\nNo charts.", encoding="utf-8")
        doc = report_mod.export_html(tmp_path)
        assert "data:image/png;base64," not in doc
        assert "<p>No charts.</p>" in doc

    def test_export_pdf_requires_optional_weasyprint(self, tmp_path, monkeypatch):
        import builtins

        from reporting import report as report_mod

        self._write_run(tmp_path)
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "weasyprint":
                raise ImportError("no weasyprint")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(RuntimeError, match="weasyprint"):
            report_mod.export_pdf(tmp_path)

    def test_export_pdf_uses_weasyprint_when_available(self, tmp_path, monkeypatch):
        import sys
        import types

        from reporting import report as report_mod

        self._write_run(tmp_path)
        captured: dict = {}

        class FakeHTML:
            def __init__(self, *, string):
                captured["html"] = string

            def write_pdf(self, target):
                Path(target).write_bytes(b"%PDF-1.4\nfake")

        fake_mod = types.ModuleType("weasyprint")
        fake_mod.HTML = FakeHTML
        monkeypatch.setitem(sys.modules, "weasyprint", fake_mod)
        pdf_path = report_mod.export_pdf(tmp_path)
        assert pdf_path.exists()
        assert pdf_path.read_bytes().startswith(b"%PDF-")
        assert "data:image/png;base64," in captured["html"]

    def test_package_downloads_embeds_standalone_html(self, tmp_path):
        self._write_run(tmp_path)
        data = app.package_downloads(tmp_path)
        with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
            names = zf.namelist()
            assert names.count("report.html") == 1
            html_doc = zf.read("report.html").decode("utf-8")
        assert html_doc.count("data:image/png;base64,") == 3

    def test_server_export_endpoints(self, tmp_path, monkeypatch):
        import sys
        import types

        from fastapi.testclient import TestClient

        from agent import config
        from ui_server import server

        monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
        client = TestClient(server.app)

        # Missing report.md -> 404
        assert client.get("/api/audit/missing_run/export/html").status_code == 404
        assert client.get("/api/audit/missing_run/export/pdf").status_code == 404

        run_dir = config.ensure_output_dir("export_run")
        self._write_run(run_dir)

        html_resp = client.get("/api/audit/export_run/export/html")
        assert html_resp.status_code == 200
        assert "text/html" in html_resp.headers["content-type"]
        assert html_resp.text.count("data:image/png;base64,") == 3

        class FakeHTML:
            def __init__(self, *, string):
                self.string = string

            def write_pdf(self, target):
                Path(target).write_bytes(b"%PDF-1.4\nserver")

        fake_mod = types.ModuleType("weasyprint")
        fake_mod.HTML = FakeHTML
        monkeypatch.setitem(sys.modules, "weasyprint", fake_mod)
        pdf_resp = client.get("/api/audit/export_run/export/pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF-")


class TestWebUICharts:
    def test_static_html_contains_interactive_plotly_charts(self):
        html_path = Path(__file__).resolve().parent.parent / "ui_server" / "static" / "index.html"
        html = html_path.read_text(encoding="utf-8")
        assert "plotly-" in html
        assert 'id="chart-subgroups"' in html
        assert 'id="chart-mitigation"' in html
        assert "function renderCharts(" in html