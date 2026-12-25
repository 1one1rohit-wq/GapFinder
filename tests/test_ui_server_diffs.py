"""Diff metadata survives SSE encoding, reconnect snapshots and results."""

import json

from fastapi.testclient import TestClient

from agent import config, script_diff
from ui_server import server


def test_diff_metadata_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUTS_ROOT", tmp_path)
    run_id = "test_diff_metadata"
    entry = {"step": "profile", "attempt": 1, "source": "repaired", "ok": True,
             "script_diff": script_diff.repair_diff(script_diff.preview("bad()"), "fixed()", 1)}
    run_dir = config.ensure_output_dir(run_id)
    (run_dir / "run_log.json").write_text(json.dumps([entry]), encoding="utf-8")
    monkeypatch.setitem(server.RUN_STATE, run_id, {"status": "done"})
    snapshot = server._snapshot(run_id)
    assert snapshot["log"] == [entry]
    assert json.loads(server._sse(snapshot).removeprefix("data: ")) == snapshot
    queue = server.bus.subscribe(run_id)
    try:
        server.bus.publish(run_id, {"type": "attempt", "entry": entry})
        assert queue.get_nowait()["entry"] == entry
    finally:
        server.bus.unsubscribe(run_id, queue)
    response = TestClient(server.app).get(f"/api/audit/{run_id}/results")
    assert response.status_code == 200
    assert response.json()["log"] == [entry]
