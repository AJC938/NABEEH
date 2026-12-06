"""Exercise the live display's raw and verified paths with different frame cadences."""
from types import SimpleNamespace
from dataclasses import replace
import time

import numpy as np

from src.dashboard.live_picture import _tracking_note, tracking_sample
from src.dashboard.sentry_live import MonitorRuntime, camera_spec
from src.live.identity_service import GlobalIdentityService
from src.live.system import LiveCameraSystem
from src.live.tracking import LiveTrackingWorker, observed_rows


def person():
    return SimpleNamespace(cls="person", track_id=1, box=(12, 12, 40, 72), conf=.95)


def frame(sequence=1):
    return SimpleNamespace(image=np.zeros((90, 80, 3), np.uint8), sequence=sequence,
                           captured_at=time.monotonic(), connection_id=1, generation="A")


def test_tracking_holds_exact_pixels_between_detector_results_and_recovers_after_stall():
    from src.dashboard.sentry_live import LiveSample
    pictures = [np.full((8, 8, 3), seq, np.uint8) for seq in range(20)]
    def sample(seq, analyzed=False):
        rows = ({"bbox": (seq, 0, seq + 3, 7), "global_id": "P007"},) if analyzed else None
        return LiveSample("cam04", "session", seq, 100. + seq * .05,
                          100. + seq * .05, pictures[seq], rows)
    displayed = None
    # The detector runs at 10 Hz and finishes 150–200 ms behind the camera.
    for seq in range(4, 12):
        analysis = sample((seq - 3) // 2 * 2, True)
        chosen = tracking_sample(sample(seq), analysis, displayed, 100. + seq * .05)
        assert chosen.rows is not None
        assert chosen.image is pictures[chosen.sequence]
        assert chosen.rows[0]["bbox"][0] == chosen.sequence
        assert displayed is None or chosen.sequence >= displayed.sequence
        displayed = chosen
    # A real stall expires the entire annotated picture and moves to raw video.
    raw = sample(19)
    displayed = tracking_sample(raw, None, displayed, 100.95)
    assert displayed is raw and displayed.rows is None
    # Resuming inference first holds the already shown raw picture, then catches up.
    newer_raw = replace(raw, sequence=20, captured_at=101.0)
    assert tracking_sample(newer_raw, sample(18, True), displayed, 101.0) is displayed
    recovered = tracking_sample(newer_raw, sample(19, True), displayed, 101.05)
    assert recovered.sequence == 19 and recovered.rows is not None
    assert tracking_sample(None, recovered, recovered, 101.05) is None
    reopened = replace(sample(1), session="new connection", captured_at=101.1)
    assert tracking_sample(reopened, recovered, recovered, 101.1) is reopened


def test_normal_stream_can_advance_while_tracking_stays_on_exact_analyzed_pixels():
    older = frame()
    newer = frame(5)
    system = LiveCameraSystem()
    system._captures["CAM_A"] = SimpleNamespace(peek=lambda: newer)
    decision = {"global_id": "P042", "state": "MATCHED", "segment": "one"}
    rows = observed_rows([person()], {1: decision})
    result = SimpleNamespace(source_image=older.image, captured_at=older.captured_at,
                             sequence=older.sequence, connection_id=1, generation="A", rows=rows)
    system._worker = SimpleNamespace(enabled=True, result=lambda _: result)
    runtime = MonitorRuntime(system)
    runtime._nodes["cam04"] = camera_spec("cam04", {
        "sentry_id": "CAM_A", "source": "rtsp://192.0.2.4/Streaming/Channels/101"})
    raw, analyzed = runtime.latest_video("cam04"), runtime.latest("cam04")
    assert raw.sequence == 5 and raw.image is newer.image and raw.rows is None
    assert analyzed.sequence == 1 and analyzed.image is older.image and analyzed.rows == rows
    newer.connection_id += 1
    assert runtime.latest("cam04").rows is None


def test_detector_produces_metadata_without_painting_until_legacy_preview_requested(monkeypatch):
    from src.live import tracking

    image = frame()
    detector = SimpleNamespace(update=lambda _: [person()])
    capture = SimpleNamespace(peek=lambda: image, snapshot=lambda: image)
    worker = LiveTrackingWorker({"A": capture.peek}, lambda _: detector, annotate=False, fall_settings={"enabled": False})
    def unexpected_draw(*args, **kwargs):
        raise AssertionError("The tracking thread should only publish exact pixels and metadata.")
    monkeypatch.setattr(tracking, "_annotate", unexpected_draw)
    try:
        worker.set_enabled(True)
        deadline = time.monotonic() + 2
        while worker.result("A") is None and time.monotonic() < deadline:
            time.sleep(.005)
        result = worker.result("A")
        assert result.image is None and result.people_count == 1
        system = LiveCameraSystem()
        system._captures["A"], system._worker = capture, worker
        preview = system.preview("A")
        assert preview.analyzed and preview.people_count == 1
        assert not np.array_equal(preview.image, image.image)
    finally:
        assert worker.stop()


def test_current_crop_quality_reaches_pending_camera_tile_and_never_labels_it(tmp_path):
    class Models:
        embedding_namespace = "fixture:quality"
        def clean_crops(self, pixels, tracks):
            self.last_crop_diagnostics = {p.track_id: {"reason_code": "border"} for p in tracks}
            return {}

    service = GlobalIdentityService(["A"], {"store_path": str(tmp_path / "catalogue.sqlite")},
                                    models_factory=lambda _: Models())
    try:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            decisions = service.submit("A", frame(), [person()])
            rows = observed_rows([person()], decisions)
            if rows[0]["progress"].get("quality_reason") == "border":
                break
            time.sleep(.02)
        assert rows[0]["global_id"] is None
        assert "0 identified" in _tracking_note(rows, None)
        assert "edge of the picture" in _tracking_note(rows, None)
    finally:
        assert service.stop()
