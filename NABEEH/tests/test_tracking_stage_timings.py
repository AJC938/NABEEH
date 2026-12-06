"""Stage diagnostics measure real intervals without altering camera pixels."""
from contextlib import contextmanager
from types import SimpleNamespace
import time
import json

import numpy as np
import pytest

from src.live import tracking
from src.live.capture import CapturedFrame
from src.live.system import LiveCameraSystem
from src.dashboard.live_performance import LivePerformance


def test_gpu_timings_separate_queue_from_model(monkeypatch):
    now = [100.0]
    frame = CapturedFrame(np.zeros((10, 10, 3), np.uint8), 1, 100.0, 1, "test")
    @contextmanager
    def queued():
        now[0] += .2
        yield
    tracker = object.__new__(tracking._LocalYoloTracker)
    def update(image):
        now[0] += .03
        return []
    tracker.update = update
    monkeypatch.setattr(tracking, "GPU_EXECUTION_LOCK", queued())
    used, _ = tracker.update_latest(lambda: frame, frame, clock=lambda: now[0], max_age=1)
    assert used is frame
    assert tracker.last_update_timings == pytest.approx({"queue_seconds": .2, "model_seconds": .03})


def test_worker_measures_submission_and_actual_publish_interval(monkeypatch):
    now = [100.0]
    frames = [CapturedFrame(np.zeros((10, 10, 3), np.uint8), 1, 100.0, 1, "test")]
    class Tracker:
        def update(self, image):
            now[0] += .2
            return []
    class Identity:
        def submit(self, *args):
            now[0] += .3
            return {}
        def stop(self, timeout=0):
            return True
    def rows(*args):
        now[0] += .05
        return ()
    monkeypatch.setattr(tracking, "observed_rows", rows)
    worker = tracking.LiveTrackingWorker({"A": lambda: frames[0]}, lambda _: Tracker(),
        identity_factory=Identity, annotate=False, clock=lambda: now[0], fall_settings={"enabled": False})
    def wait_result(sequence):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            result = worker.result("A")
            if result is not None and result.sequence == sequence:
                return result
            time.sleep(.005)
        raise AssertionError("No tracking result was published")
    try:
        worker.set_enabled(True)
        first = wait_result(1)
        assert first.timings["publish_interval_seconds"] is None
        assert first.timings["queue_seconds"] is None
        assert first.timings["tracker_total_seconds"] == pytest.approx(.2)
        assert first.timings["identity_submit_seconds"] == pytest.approx(.3)
        assert first.timings["postprocess_seconds"] == pytest.approx(.05)
        assert first.timings["capture_to_publish_seconds"] == pytest.approx(.55)
        frames[0] = CapturedFrame(frames[0].image, 2, now[0], 1, "test")
        second = wait_result(2)
        assert second.timings["publish_interval_seconds"] == pytest.approx(.55)
        assert first.timings["publish_interval_seconds"] is None  # immutable published snapshot
    finally:
        assert worker.stop()


def test_stage_diagnostics_are_whitelisted_and_connection_scoped(tmp_path):
    generation = "a" * 32
    result = SimpleNamespace(captured_at=10., connection_id=1, generation=generation,
        inference_fps=10, timings={"queue_seconds": .125, "model_seconds": float("nan"),
                                  "unexpected": "fixture-secret"})
    system = LiveCameraSystem(clock=lambda: 10.2)
    system._worker = SimpleNamespace(enabled=True, result=lambda cam: result, error=lambda cam: None)
    system._captures["A"] = SimpleNamespace(status=lambda: dict(
        frame_age=.1, connection_id=1, generation=generation, state="live"))
    perf = LivePerformance(tmp_path / "diagnostics.json")
    status = system.status("A")
    record = perf.camera("A", status, None, 1)
    assert record["stage_timings"]["queue_seconds"] == .125
    assert record["stage_timings"]["model_seconds"] is None
    assert "unexpected" not in record["stage_timings"]
    perf.write("running", {"A": record}, transport={"routes": 2, "active_routes": 1,
        "healthy_routes": True, "token": "fixture-secret"})
    assert "fixture-secret" not in perf.path.read_text()
    assert json.loads(perf.path.read_text())["transport"] == {"routes": 2, "active_routes": 1, "healthy_routes": None}
    result.connection_id = 2
    assert system.status("A")["stage_timings"] == {}
