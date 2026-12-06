from types import SimpleNamespace
import json
import time

import numpy as np

from src.dashboard.live_performance import LivePerformance
from src.dashboard.sentry_live import MonitorRuntime
from src.live.capture import Credentials
from src.live.system import LiveCameraSystem


GEN = "a" * 32


def test_tile_last_confirmation_is_scoped_to_the_camera_connection(tmp_path):
    runtime = MonitorRuntime()
    runtime._performance = LivePerformance(tmp_path / "status.json")
    frame = SimpleNamespace(camera_id="cam04", session=f"{GEN}:1", timestamp=1795032107.5,
                            rows=({"global_id": "P020"},))
    runtime._performance.analyze(frame)
    clock = time.strftime("%H:%M:%S", time.localtime(frame.timestamp))
    assert runtime.last_confirmed("cam04", frame) == f"Last seen P020 · {clock}"
    assert runtime.last_confirmed("cam05", frame) == ""
    assert runtime.last_confirmed("cam04", None) == ""
    frame.session = f"{GEN}:2"
    assert runtime.last_confirmed("cam04", frame) == ""


def test_latest_only_diagnostics_are_bounded_and_connection_scoped(tmp_path):
    path = tmp_path / "current.json"
    perf = LivePerformance(path)
    status = dict(generation=GEN, connection_id=1, state="live", host="fixture-secret",
                  tracking_error="fixture-secret", frame_age=.017, analyzed_frame_age=.651, decode_fps=20, inference_fps=6)
    row = {"global_id": "P007", "bbox": [0, 0, 30, 90], "feature": np.ones(1024)}
    pending = {"global_id": None, "state": "IDENTIFYING", "track_id": 22, "progress": {
        "phase": "encoding", "clean_crops": 3, "required_crops": 3, "expired_encodings": 2,
        "wait_seconds": 15, "quality_reason": "clean", "unexpected": "fixture-secret"}}
    sample = SimpleNamespace(camera_id="cam04", session=f"{GEN}:1", timestamp=140.25,
                             rows=(row, *[pending]*20), image=np.zeros((540,960,3),np.uint8))
    perf.analyze(sample)
    now = perf.camera("cam04", status, sample, 1)
    assert now["confirmed"] == 1 and now["tracked"] == 21 and now["analyzed_updates_fps"] == 1
    assert now["last_confirmed"] == {"utc": 140.25, "ids": ["P007"], "count": 1}
    assert len(now["pending"]) == 8 and now["pending"][0]["quality_reason"] == "clean"
    assert now["pending"][0]["expired_encodings"] == 2
    sample.rows = None
    raw = perf.camera("cam04", status, sample, 1)
    assert raw["sample"] == "raw" and raw["tracked"] is None and raw["pending"] == []
    assert raw["analyzed_frame_age_seconds"] == .651 and raw["last_confirmed"] == now["last_confirmed"]
    perf.write("running", {"CAM_A": now}, "ready")
    assert "fixture-secret" not in path.read_text() and "bbox" not in path.read_text()
    new = LivePerformance(path)
    assert new.previous["session"] == perf.session and new.previous["updated_utc"] > 0
    new_conn = perf.camera("cam04", dict(status, connection_id=2), sample, 1)
    assert new_conn["last_confirmed"] is None and new_conn["sample"] == "none"


def test_tracker_sightings_expire_and_include_assignment_basis(tmp_path, monkeypatch):
    perf = LivePerformance(tmp_path / "status.json")
    clock = [400.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    sample = SimpleNamespace(camera_id="CAM_A", session=f"{GEN}:1", timestamp=100.,
                             rows=({"global_id": "P120", "state": "TRACK_ASSIGNED"},
                                   {"global_id": "P090", "state": "TRACK_RECOVERED", "recovery_basis": "differ"}))
    perf.analyze(sample)
    assert perf.last_sighting("CAM_A")[1]["basis"] == "tracking"
    assert perf.last_sighting("CAM_A")[1]["differ_handoff_ids"] == ["P090"]
    clock[0] += 299.9
    assert perf.last_sighting("CAM_A") is not None
    clock[0] += .1
    assert perf.last_sighting("CAM_A") is None and "CAM_A" not in perf.last_confirmed


def test_status_reports_true_analysis_age_through_raw_fallback():
    system = LiveCameraSystem(clock=lambda: 12.5)
    result = SimpleNamespace(captured_at=11., connection_id=6, generation=GEN, inference_fps=10)
    system._worker = SimpleNamespace(enabled=True, result=lambda cam: result, error=lambda cam: None)
    system._captures["A"] = SimpleNamespace(status=lambda: dict(frame_age=.1, connection_id=6, generation=GEN))
    status = system.status("A")
    assert status["inference_fps"] == 0 and status["analyzed_frame_age"] == 1.5
    result.connection_id = 5
    assert system.status("A")["analyzed_frame_age"] is None


def test_fall_diagnostics_are_current_bounded_scalar_reasons_only():
    from src.dashboard.live_performance import _fall_diagnostics
    diagnostic = {"stage": "blocked", "reason": "torso_joints", "observed_at": 100.,
                  "visible_torso_joints": 2, "torso_angle_degrees": float("nan"),
                  "image": "fixture-private", "keypoints": [[1, 2, 3]],
                  "unmet_conditions": ["torso_joints", "rtsp://fixture-private"]}
    rows = [{"track_id": 1, "fall_diagnostic": diagnostic}] * 100
    value = _fall_diagnostics(rows, 100.)
    assert len(value) == 8 and value[0]["reason"] == "torso_joints"
    assert value[0]["unmet_conditions"] == ["torso_joints"]
    assert "fixture-private" not in str(value) and "keypoints" not in str(value)
    assert "torso_angle_degrees" not in value[0]
    assert _fall_diagnostics(rows, 101.) == []


def test_runtime_replaces_snapshot_and_marks_stopped_without_recording(tmp_path):
    path = tmp_path / "output" / "live_performance.json"
    class Cameras:
        def connect(self, specs, creds): pass
        def stop(self): pass
        def status(self, cam): return dict(state="live", generation=GEN, connection_id=1, reconnects=2)
        def observation(self, cam): return None
        def identity_health(self): return "loading", "fixture-private"
        def identity_snapshot(self, gid): raise AssertionError("Must not copy the catalogue")

    runtime = MonitorRuntime(Cameras(), lambda: SimpleNamespace(close=lambda: None), diagnostics_path=path)
    entries = {"cam04": {"name": "fixture", "source": "rtsp://127.0.0.1/Streaming/Channels/101", "sentry_id": "CAM_A"}}
    runtime.connect(entries, {"cam04": Credentials("fixture-user", "fixture-private")})
    try:
        deadline = time.monotonic() + 4
        times = set()
        while time.monotonic() < deadline:
            if path.exists():
                live = json.loads(path.read_text())
                times.add(live["updated_utc"])
                if len(times) == 2:
                    break
            time.sleep(.02)
        assert len(times) == 2 and max(times)-min(times) >= .98
        assert live["identity"] == "loading" and live["cameras"]["CAM_A"]["reconnects"] == 2
        assert "fixture-private" not in path.read_text()
    finally:
        runtime.stop()
    stopped = json.loads(path.read_text())
    assert stopped["state"] == "stopped" and stopped["cameras"] == {}
    assert list(path.parent.iterdir()) == [path]


def test_last_sighting_follows_the_configured_id_lifetime(tmp_path, monkeypatch):
    perf = LivePerformance(tmp_path / "status.json", retention=900.)
    clock = [400.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    perf.analyze(SimpleNamespace(camera_id="CAM_A", session=f"{GEN}:1", timestamp=100.,
                                 rows=({"global_id": "P120", "state": "TRACK_ASSIGNED"},)))
    clock[0] += 899.9
    assert perf.last_sighting("CAM_A") is not None
    clock[0] += .1
    assert perf.last_sighting("CAM_A") is None
