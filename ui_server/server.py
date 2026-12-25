"""GapFinder reactive UI backend (FastAPI).

Wraps the SAME pipeline as the CLI/old Streamlit UI (agent.pipeline.run_audit) —
there is exactly one pipeline. This server:

* POST /api/audit      uploads a CSV + config, starts a real audit run in a
                       background thread, returns the run_id immediately.
* GET  /api/audit/{id}/events   Server-Sent Events stream of live stage/attempt
                       events pushed by the pipeline (no polling, no reruns).
* GET  /api/audit/{id}/results  final result artifacts (read from the run dir).
* GET  /api/audit/{id}/report   the generated report markdown.
* GET  /api/audit/{id}/export/html  standalone HTML report with inlined chart PNGs.
* GET  /api/audit/{id}/export/pdf   PDF report export (requires optional weasyprint).
* GET  /api/audit/{id}/download zip of all run artifacts (including standalone HTML).
* GET  /                    the single static HTML/JS frontend.

Run status + per-run event fan-out are held in memory; the actual audit data
lives on disk under outputs/<run_id>/, so results endpoints read from disk.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import config, pipeline  # noqa: E402
from ui import runs as ui_runs  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="GapFinder", docs_url="/api/docs", openapi_url="/api/openapi.json")


# --------------------------------------------------------------------------
# In-process event bus (fan-out run events to SSE subscribers)
# --------------------------------------------------------------------------

class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, set[queue.Queue]] = defaultdict(set)
        self._lock = threading.Lock()

    def subscribe(self, run_id: str) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._subs[run_id].add(q)
        return q

    def unsubscribe(self, run_id: str, q: queue.Queue) -> None:
        with self._lock:
            s = self._subs.get(run_id)
            if s:
                s.discard(q)
                if not s:
                    self._subs.pop(run_id, None)

    def publish(self, run_id: str, event: dict) -> None:
        with self._lock:
            subs = list(self._subs.get(run_id, ()))
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:  # slow consumer; drop rather than block the run
                pass


bus = EventBus()

# run_id -> {"status": running|done|failed, "error": str|None, "duration_s": float|None,
#            "started": float, "template_mode": bool}
RUN_STATE: dict[str, dict] = {}
_state_lock = threading.Lock()


def _set_state(run_id: str, **updates) -> None:
    with _state_lock:
        RUN_STATE.setdefault(run_id, {"status": "running", "error": None,
                                      "duration_s": None, "started": time.monotonic()})
        RUN_STATE[run_id].update(updates)


def _state(run_id: str) -> dict:
    with _state_lock:
        return dict(RUN_STATE.get(run_id, {"status": "unknown"}))


def _run_dir(run_id: str) -> Path:
    return config.ensure_output_dir(run_id)


def _runlog(run_id: str) -> list[dict]:
    return ui_runs.read_log(_run_dir(run_id))


def _snapshot(run_id: str) -> dict:
    st = _state(run_id)
    return {"type": "snapshot", "run_id": run_id, "status": st.get("status"),
            "log": _runlog(run_id), "error": st.get("error"),
            "duration_s": st.get("duration_s"), "template_mode": st.get("template_mode")}


# --------------------------------------------------------------------------
# Audit worker
# --------------------------------------------------------------------------

def _worker(run_id: str, csv_path: Path, cfg: dict, template_mode: bool) -> None:
    def on_event(ev: dict) -> None:
        # pipeline prefixes run_id; keep it for convenience and republish.
        bus.publish(run_id, ev)
        if ev.get("type") == "start":
            _set_state(run_id, status="running")

    try:
        res = pipeline.run_audit(csv_path, cfg, run_id=run_id, on_event=on_event,
                                 template_mode=template_mode)
    except Exception as exc:  # pragma: no cover - surface any failure
        res = pipeline.RunResult(run_id=run_id, ok=False, error=str(exc))
    if res.ok:
        _set_state(run_id, status="done", duration_s=res.duration_s)
        bus.publish(run_id, {"type": "done", "run_id": run_id, "ok": True,
                             "duration_s": res.duration_s})
    else:
        _set_state(run_id, status="failed", error=res.error, duration_s=res.duration_s)
        bus.publish(run_id, {"type": "failed", "run_id": run_id, "ok": False,
                             "error": res.error, "duration_s": res.duration_s})


def _resolve_template_mode(template_mode: str | None) -> bool:
    if template_mode is None:
        return True
    return template_mode.strip().lower() not in ("0", "false", "no")


# --------------------------------------------------------------------------
# API routes
# --------------------------------------------------------------------------

@app.post("/api/audit")
async def start_audit(
    file: UploadFile = File(...),
    config_json: str = Form(...),
    template_mode: str | None = Form(default=None),
) -> dict:
    data = await file.read()
    if not data:
        return Response(json.dumps({"error": "empty file"}), status_code=400,
                        media_type="application/json")
    try:
        cfg = json.loads(config_json)
    except json.JSONDecodeError:
        return Response(json.dumps({"error": "config is not valid JSON"}),
                        status_code=400, media_type="application/json")

    run_id = "run_" + time.strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:6]}"
    tm = _resolve_template_mode(template_mode)
    run_dir = _run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "data.csv").name
    csv_path = run_dir / f"input_{safe_name}"
    csv_path.write_bytes(data)

    _set_state(run_id, status="running", template_mode=tm)
    threading.Thread(target=_worker, args=(run_id, csv_path, cfg, tm), daemon=True).start()
    return {"run_id": run_id, "status": "running", "template_mode": tm}


@app.get("/api/audit/{run_id}/events")
async def events(run_id: str):
    q = bus.subscribe(run_id)

    async def gen():
        yield _sse(_snapshot(run_id))
        try:
            while True:
                try:
                    ev = await asyncio.to_thread(q.get, True, 15)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                if ev is None:
                    break
                yield _sse(ev)
                if ev.get("type") in ("done", "failed"):
                    break
        finally:
            bus.unsubscribe(run_id, q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.get("/api/audit/{run_id}/results")
async def results(run_id: str):
    st = _state(run_id)
    data = ui_runs.load_run_results(_run_dir(run_id))
    data["status"] = st.get("status")
    data["error"] = st.get("error")
    data["duration_s"] = st.get("duration_s")
    data["run_id"] = run_id
    data["template_mode"] = st.get("template_mode")
    # Same optional diff metadata as live attempt events and reconnect snapshots.
    data["log"] = _runlog(run_id)
    return data


@app.get("/api/audit/{run_id}/report")
async def report(run_id: str):
    md = ui_runs.load_run_results(_run_dir(run_id)).get("report_md", "")
    return Response(md, media_type="text/markdown")


@app.get("/api/audit/{run_id}/export/html")
async def export_html_endpoint(run_id: str):
    from reporting import report as report_mod  # noqa: PLC0415

    run_dir = _run_dir(run_id)
    if not (run_dir / "report.md").is_file():
        return Response(json.dumps({"error": "no report.md"}), status_code=404,
                        media_type="application/json")
    html_doc = report_mod.export_html(run_dir)
    return Response(
        html_doc,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{run_id}-report.html"'},
    )


@app.get("/api/audit/{run_id}/export/pdf")
async def export_pdf_endpoint(run_id: str):
    from reporting import report as report_mod  # noqa: PLC0415

    run_dir = _run_dir(run_id)
    if not (run_dir / "report.md").is_file():
        return Response(json.dumps({"error": "no report.md"}), status_code=404,
                        media_type="application/json")
    try:
        pdf_path = report_mod.export_pdf(run_dir)
    except RuntimeError as exc:
        return Response(json.dumps({"error": str(exc)}), status_code=501,
                        media_type="application/json")
    return Response(
        pdf_path.read_bytes(),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{run_id}-report.pdf"'},
    )


@app.get("/api/audit/{run_id}/download")
async def download(run_id: str):
    # Compression and artifact reads can be expensive. Keep the event loop free
    # to deliver SSE events while the archive is built in a worker thread.
    zip_bytes = await asyncio.to_thread(ui_runs.package_downloads, _run_dir(run_id))

    async def chunks():
        for offset in range(0, len(zip_bytes), 64 * 1024):
            yield zip_bytes[offset:offset + 64 * 1024]

    return StreamingResponse(chunks(), media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{run_id}.zip"',
                                      "Content-Length": str(len(zip_bytes)),
                                      "Cache-Control": "no-store"})


@app.get("/api/audit/{run_id}/predictions.csv")
async def predictions(run_id: str):
    p = _run_dir(run_id) / "predictions.csv"
    if not p.exists():
        return Response(json.dumps({"error": "no predictions.csv"}), status_code=404,
                        media_type="application/json")
    return Response(p.read_bytes(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="predictions.csv"'})


@app.get("/api/audit/{run_id}/shap_bar.png")
async def shap_bar(run_id: str):
    p = _run_dir(run_id) / "shap_bar.png"
    if not p.exists():
        return Response(json.dumps({"error": "no shap_bar.png"}), status_code=404,
                        media_type="application/json")
    return Response(p.read_bytes(), media_type="image/png")


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


# Static frontend (single HTML page, vanilla JS)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
