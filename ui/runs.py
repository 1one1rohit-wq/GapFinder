"""Reading run artifacts, live progress from run_log.json, and audit history.

These are pure functions (importable without Streamlit) so they can be tested.
The live-progress screen reads the real run_log.json the pipeline appends to as
it executes; it is never faked with a timer.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_ROOT = ROOT / "outputs"


# --------------------------------------------------------------------------
# Live progress (run_log.json)
# --------------------------------------------------------------------------

def read_log(run_dir: str | Path) -> list[dict]:
    """Read the pipeline's run_log.json; returns [] if missing/unreadable."""
    p = Path(run_dir) / "run_log.json"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001 - a torn read is transient, not fatal
        return []


def build_order(entries: list[dict]) -> list[str]:
    """Order of pipeline steps, in the order they first appear in run_log.json."""
    order: list[str] = []
    for e in entries:
        s = e.get("step")
        if s and s not in order:
            order.append(s)
    return order


def summarize_stages(entries: list[dict], order: list[str], finished: bool) -> list[tuple[str, str]]:
    """Map each pipeline stage to pending / running / done / repaired / failed."""
    last_by_step: dict[str, dict] = {}
    done: set[str] = set()
    for e in entries:
        step = e.get("step")
        if not step:
            continue
        last_by_step[step] = e
        if e.get("ok"):
            done.add(step)

    statuses: dict[str, str] = {}
    later_pending = False
    for stage in order:
        if stage in done:
            statuses[stage] = "repaired" if last_by_step[stage].get("source") == "repaired" else "done"
        elif later_pending:
            statuses[stage] = "pending"
        elif stage in last_by_step:
            statuses[stage] = "failed" if finished else "running"
            if not finished:
                later_pending = True
        else:
            statuses[stage] = "pending"
    return [(s, statuses.get(s, "pending")) for s in order]


def run_elapsed(run_dir: str | Path) -> float | None:
    """Best-effort elapsed seconds: sum of per-attempt durations in run_log."""
    entries = read_log(run_dir)
    if not entries:
        return None
    total = sum(float(e.get("duration_s") or 0) for e in entries)
    return round(total, 1)


# --------------------------------------------------------------------------
# Run results
# --------------------------------------------------------------------------

def load_run_results(run_dir: str | Path) -> dict:
    """Read every artifact the results/report/gap-map screens need."""
    run_dir = Path(run_dir)

    def rdjson(name: str):
        p = run_dir / name
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def rdtext(name: str) -> str:
        p = run_dir / name
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def rdbytes(name: str) -> bytes | None:
        p = run_dir / name
        return p.read_bytes() if p.exists() else None

    return {
        "group_metrics": rdjson("group_metrics.json"),
        "flags": rdjson("flags.json"),
        "mitigation": rdjson("mitigation_results.json"),
        "profile": rdjson("profile.json"),
        "model_metrics": rdjson("model_metrics.json"),
        "shap": rdjson("shap_summary.json"),
        "config": rdjson("config.json"),
        "report_md": rdtext("report.md"),
        "report_html": rdtext("report.html"),
        "predictions_csv": rdbytes("predictions.csv"),
    }


def mitigation_frame(mit: dict | None) -> pd.DataFrame:
    """Rows of (metric, before, after) for the before/after bar chart."""
    if not mit:
        return pd.DataFrame(columns=["metric", "before", "after"])
    before = mit.get("before") or {}
    after = mit.get("after") or {}
    metrics = [m for m in ("accuracy", "equal_opportunity", "demographic_parity", "fpr_difference")
               if m in before or m in after]
    return pd.DataFrame(
        {"metric": metrics,
         "before": [before.get(m, 0.0) for m in metrics],
         "after": [after.get(m, 0.0) for m in metrics]}
    ).set_index("metric")


def to_html(markdown_text: str, run_dir: str | Path | None = None) -> str:
    """Standalone HTML export of the report (with inlined charts when run_dir is given)."""
    from reporting import report as report_mod  # noqa: PLC0415

    if run_dir is not None:
        return report_mod.export_html(run_dir, markdown_text=markdown_text)
    return report_mod.export_html(Path("."), markdown_text=markdown_text)


def load_demo_results(demo_dir: str | Path) -> dict[str, str]:
    """Load a cached successful run for demo mode. Returns basename -> text."""
    demo_dir = Path(demo_dir)
    out: dict[str, str] = {}
    for name in ("report.md", "report.html", "group_metrics.json", "flags.json",
                 "mitigation_results.json", "shap_summary.json", "profile.json",
                 "model_metrics.json", "config.json"):
        p = demo_dir / name
        if p.exists():
            out[name] = p.read_text(encoding="utf-8")
    return out


def package_downloads(run_dir: Path) -> bytes:
    """Build a read-only ZIP snapshot, including in-memory standalone HTML.

    Active runs may keep writing artifacts; packaging never changes run state,
    rewrites their files, or persists the generated HTML in the run directory.
    """
    from reporting import report as report_mod  # noqa: PLC0415

    run_dir = Path(run_dir)
    buf = io.BytesIO()
    seen_html = False
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(run_dir.glob("*")):
            if p.is_file():
                zf.write(p, p.name)
                if p.name == "report.html":
                    seen_html = True
        if not seen_html and (run_dir / "report.md").is_file():
            standalone_html = report_mod.export_html(run_dir)
            zf.writestr("report.html", standalone_html.encode("utf-8"))
    return buf.getvalue()


# --------------------------------------------------------------------------
# Audit history
# --------------------------------------------------------------------------

def list_runs() -> list[dict]:
    """Completed audit runs under outputs/, newest first.

    Each entry: run_id, dir, timestamp, has_report, status. Read directly from
    the outputs directory — no separate database.
    """
    runs: list[dict] = []
    if not OUTPUTS_ROOT.exists():
        return runs
    for d in sorted(OUTPUTS_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        run_dir = d
        has_report = (run_dir / "report.md").exists()
        cfg = _read_json(run_dir / "config.json")
        gm = _read_json(run_dir / "group_metrics.json")
        ok = bool(has_report and (run_dir / "run_log.json").exists())
        runs.append({
            "run_id": d.name,
            "path": str(run_dir),
            "ts": datetime.fromtimestamp(d.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "target": (cfg or {}).get("target_col"),
            "sensitive": (cfg or {}).get("sensitive_col"),
            "mode": (cfg or {}).get("mode", "train"),
            "has_report": has_report,
            "ok": ok,
            "n_groups": len((gm or {}).get("groups") or {}),
        })
    return runs


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
