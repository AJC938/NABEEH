"""The live fall path shares exact-frame pose, survives display toggles, and archives once."""
from copy import deepcopy
import sqlite3
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import config
from src.alerts.alerts import list_alerts, set_decision
from src.features.fall_alerts import FallAlerts, sanitized_fall
from src.live.tracking import LiveTrackingWorker
from src.pipeline import db, live_archive
from src.pipeline.alert_evidence import AlertEvidence, read_snapshot


def wait_until(predicate):
    until = time.monotonic() + 4
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.005)
    assert predicate()


def frame(seq=1, generation="first", captured=None):
    return SimpleNamespace(image=np.full((120, 160, 3), seq, np.uint8), sequence=seq,
        generation=generation, connection_id=1, captured_at=time.monotonic() if captured is None else captured)


def person():
    return SimpleNamespace(cls="person", track_id=7, box=(10, 10, 110, 90), conf=.9)


def row(timestamp, *, episode="first-fall", track=7, segment="encounter", session="session", gid=None):
    event = dict(track_id=track, segment=segment, global_id=gid,
                 onset_at=timestamp - 1., confirmed_at=timestamp,
                 bbox=[10., 10., 110., 90.], evidence={"supported_seconds": .7})
    return dict(track_id=track, segment=segment, session=session, global_id=gid,
        state="MATCHED" if gid else "IDENTIFYING", bbox=[10., 10., 110., 90.], confidence=.9,
        fall=dict(state="confirmed", episode_id=episode, onset_at=timestamp - 1.,
                  confirmed_at=timestamp, observed_at=timestamp, evidence={}, event=event))


def continued(previous, timestamp):
    result = deepcopy(previous)
    result["fall"]["observed_at"] = timestamp
    return result


class Identity:
    def submit(self, camera, snapshot, detections):
        return {7: dict(state="MATCHED", global_id="P007", segment="encounter")}
    def reset(self): pass
    def stop(self, timeout=0): return True


class FakeFall:
    def __init__(self, settings, *, clock): self.calls, self.resets = [], []
    def reset(self, camera=None): self.resets.append(camera)
    def update(self, camera, session, sequence, timestamp, rows, image_size, *, now):
        self.calls.append((camera, session, sequence, timestamp, rows, image_size))
        return tuple(dict(r, fall=row(timestamp, gid=r.get("global_id"))["fall"])
                     if r.get("keypoints") else r for r in rows)


def test_all_cameras_monitor_falls_with_pose_hidden_and_display_shares_one_pass(monkeypatch):
    # Production default honors config even for injected camera trackers.
    original = config.load
    monkeypatch.setattr(config, "load", lambda name: dict(original(name), fall={"enabled": True})
                        if name == "thresholds" else original(name))
    frames = {"A": frame(), "B": frame()}
    calls = []
    class Pose:
        def predict(self, image, detections):
            calls.append(image[0, 0, 0])
            return {7: ((20., 20., .9),) * 17}
    worker = LiveTrackingWorker({cam: lambda cam=cam: frames[cam] for cam in frames},
        lambda _: SimpleNamespace(update=lambda image: [person()]), pose_factory=Pose,
        identity_factory=Identity, fall_factory=FakeFall, annotate=False)
    try:
        worker.set_enabled(True)
        wait_until(lambda: all(worker.result(cam) is not None for cam in frames))
        assert len(calls) == 2
        for cam in frames:
            result = worker.result(cam)
            assert result.rows[0]["fall"]["observed_at"] == result.captured_at
            assert result.rows[0]["global_id"] == "P007" and "keypoints" not in result.rows[0]
            assert worker.fall_health(cam)[0] == "ready" and worker.pose_health(cam)[0] == "off"
        worker.set_pose("A", True)
        frames.update(A=frame(2), B=frame(2))
        wait_until(lambda: all(worker.result(cam).sequence == 2 for cam in frames))
        assert len(calls) == 4  # Show pose never adds a second inference pass.
        assert "keypoints" in worker.result("A").rows[0]
        assert "keypoints" not in worker.result("B").rows[0]
        worker.set_pose("A", False)
        assert "keypoints" not in worker.result("A").rows[0]
        assert worker.result("A").rows[0]["fall"]["state"] == "confirmed"
    finally:
        assert worker.stop()


def test_pose_failure_keeps_identified_boxes_and_reports_fall_unavailable():
    current = frame()
    class Pose:
        def predict(self, *args): raise RuntimeError("rtsp://secret")
    worker = LiveTrackingWorker({"A": lambda: current},
        lambda _: SimpleNamespace(update=lambda image: [person()]), pose_factory=Pose,
        identity_factory=Identity, fall_factory=FakeFall, fall_settings={"enabled": True}, annotate=False)
    try:
        worker.set_enabled(True)
        wait_until(lambda: worker.result("A") is not None)
        assert worker.result("A").rows[0]["global_id"] == "P007"
        assert "fall" not in worker.result("A").rows[0] and worker.error("A") is None
        assert worker.fall_health("A")[0] == "unavailable"
        assert "secret" not in str(worker.fall_health("A"))
    finally:
        assert worker.stop()


@pytest.mark.parametrize("change", ["reconnect", "pause", "age"])
def test_inflight_fall_cannot_publish_across_reconnect_pause_or_stale_pixels(change):
    current = [frame(captured=100.)]
    now, entered, release = [100.], threading.Event(), threading.Event()
    class Pose:
        def predict(self, *args):
            entered.set()
            assert release.wait(3)
            return {7: ((20., 20., .9),) * 17}
    worker = LiveTrackingWorker({"A": lambda: current[0]},
        lambda _: SimpleNamespace(update=lambda image: [person()]), pose_factory=Pose,
        fall_factory=FakeFall, fall_settings={"enabled": True}, clock=lambda: now[0], annotate=False)
    try:
        worker.set_enabled(True)
        assert entered.wait(2)
        if change == "reconnect": current[0] = frame(generation="new", captured=100.)
        elif change == "pause": worker.set_enabled(False)
        else: now[0] = 102.
        release.set()
        if change == "reconnect":
            wait_until(lambda: worker.result("A") is not None and worker.result("A").generation == "new")
            assert len(worker._fall_detector.calls) == 1
            assert ":new:" in worker._fall_detector.calls[0][1]
        elif change == "age":
            wait_until(lambda: worker.result("A") is not None)
            assert "fall" not in worker.result("A").rows[0]
            assert worker._fall_detector.calls == []
        else:
            time.sleep(.05)
            assert worker.result("A") is None and worker._fall_detector.calls == []
    finally:
        release.set()
        assert worker.stop()


def test_normalizer_keeps_finite_fall_event_without_pose_and_rejects_corruption():
    source = row(100.)
    source["keypoints"] = ((2., 3., .9),) * 17
    source["fall"]["private"] = "not persisted"
    source["fall"]["event"]["evidence"]["unsafe"] = float("inf")
    saved = live_archive.normalized_rows([source], "runtime-session")[0]
    assert saved["session"] == "runtime-session" and "keypoints" not in saved
    assert "private" not in saved["fall"] and "unsafe" not in saved["fall"]["event"]["evidence"]
    source["fall"]["event"]["bbox"][0] = float("nan")
    assert "fall" not in live_archive.normalized_rows([source], "runtime-session")[0]
    assert saved["fall"]["event"]["bbox"][0] == 10.


def test_episode_is_immutable_deduplicated_across_gaps_restart_and_cameras():
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    evidence = AlertEvidence(con)
    settings = {"enabled": True, "max_states": 2}
    monitor = FallAlerts(con, settings, on_raised=evidence.capture)
    first = row(100., gid="P007")
    image = np.full((120, 160, 3), 43, np.uint8)
    evidence.observe("A", "session", 1, 100., image, [first])
    monitor.observe("A", "session", 1, 100., [first], now=100.)
    original = list_alerts(con)[0]
    screenshot = read_snapshot(con, original["alert_id"])
    set_decision(con, original["alert_id"], "rejected")
    monitor.observe("A", "session", 2, 100.1, [], now=100.1)
    changed = continued(first, 100.2)
    changed["global_id"] = "P008"
    changed["fall"]["event"]["global_id"] = "P008"
    monitor.observe("A", "session", 3, 100.2, [changed], now=100.2)
    assert len(list_alerts(con)) == 1
    assert list_alerts(con)[0]["details"] == original["details"]
    assert list_alerts(con)[0]["decision"] == "rejected"
    assert read_snapshot(con, original["alert_id"]) == screenshot
    monitor = FallAlerts(con, settings, on_raised=evidence.capture)
    monitor.observe("A", "session", 4, 100.3, [continued(first, 100.3)], now=100.3)
    monitor.observe("B", "session", 1, 100.3, [row(100.3)], now=100.3)
    monitor.observe("A", "session", 5, 100.4, [row(100.4, episode="after-upright")], now=100.4)
    assert len(list_alerts(con)) == 3
    assert read_snapshot(con, list_alerts(con)[1]["alert_id"]) is None  # no B source, never substitute A
    assert len(monitor._events) <= 2


def test_alerts_reject_future_stale_wrong_timestamp_unknown_same_id_and_out_of_order():
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    monitor = FallAlerts(con, {"enabled": True})
    monitor.observe("A", "session", 1, 100., [row(100.)], now=99.)
    monitor.observe("A", "session", 1, 100., [row(100.)], now=101.)
    monitor.observe("A", "session", 1, 100., [row(99.)], now=100.)
    assert not list_alerts(con)
    rows = [row(100.1, track=1), row(100.1, track=2)]
    monitor.observe("A", "session", 2, 100.1, rows, now=100.1)
    assert len(list_alerts(con)) == 2
    assert all(a["details"]["global_id"] is None for a in list_alerts(con))
    monitor.observe("A", "session", 1, 100., [row(100., episode="stale")], now=100.2)
    monitor.observe("A", "other-session", 1, 100.2, [row(100.2, session="other-session")], now=100.2)
    assert len(list_alerts(con)) == 3


def test_recording_off_archives_fall_screenshot_and_capacity_recheck_never_replays_falls(tmp_path, monkeypatch):
    original = config.load
    settings = deepcopy(original("thresholds"))
    settings["fall"] = {"enabled": True}
    values = {"thresholds": settings, "cameras": {"cameras": {"cam04": {"recording": False}}},
              "zones": {"zones": {}}}
    monkeypatch.setattr(config, "load", lambda name: values.get(name) or original(name))
    path = tmp_path / "falls.sqlite"
    monkeypatch.setattr(live_archive, "_db_path", lambda: path)
    archive = live_archive.LiveArchive(path)
    timestamp = time.time()
    first = row(timestamp)
    try:
        archive.observe("cam04", "session", 1, timestamp, np.full((120, 160, 3), 65, np.uint8), [first])
        def stored():
            if not path.exists(): return False
            with sqlite3.connect(path) as con:
                try: return len(list_alerts(con)) == 1
                except sqlite3.OperationalError: return False
        wait_until(stored)
    finally:
        archive.close()
    assert archive.error is None
    with sqlite3.connect(path) as con:
        event = list_alerts(con)[0]
        snapshot = read_snapshot(con, event["alert_id"])
        assert event["feature"] == "fall" and event["severity"] == "high"
        assert snapshot["captured_at"] == timestamp and snapshot["sequence"] == 1
        assert np.all(cv2.imdecode(np.frombuffer(snapshot["jpeg"], np.uint8), cv2.IMREAD_COLOR) == 65)
        assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (0,)
        set_decision(con, event["alert_id"], "confirmed")
        # A later recorded partial fall must not create another historical alert.
        image = np.zeros((120, 160, 3), np.uint8)
        live_archive.LiveArchive._record(archive, con, "cam04", "session", 2, timestamp + .1,
            image, [row(timestamp + .1, episode="recorded-only")])
        con.commit()
    assert live_archive.recheck_recorded_limits() == []
    with sqlite3.connect(path) as con:
        assert len(list_alerts(con)) == 1 and list_alerts(con)[0]["decision"] == "confirmed"
        assert read_snapshot(con, event["alert_id"]) == snapshot


def test_fall_settings_are_connection_snapshot_not_an_independent_archive_hot_reload(monkeypatch):
    original = config.load
    settings = deepcopy(original("thresholds"))
    settings["fall"] = {"enabled": True}
    monkeypatch.setattr(config, "load", lambda name: settings if name == "thresholds" else original(name))
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    limits = live_archive._LiveLimits(con)
    engine = limits.falls
    settings["fall"] = {"enabled": False}
    limits.reload()
    assert limits.falls is engine and engine.enabled
    assert not live_archive._LiveLimits(con).falls.enabled


def test_invalid_fall_settings_do_not_stop_recordings_or_capacity_alerts(tmp_path, monkeypatch):
    original = config.load
    settings = deepcopy(original("thresholds"))
    settings["fall"] = {"enabled": True, "max_states": float("nan")}
    settings["alerts"]["occupancy"] = {"min_duration_s": 0, "cooldown_s": 0}
    values = {"thresholds": settings, "cameras": {"cameras": {"cam04": {"recording": True, "max_people": 1}}},
              "zones": {"zones": {}}}
    monkeypatch.setattr(config, "load", lambda name: values.get(name) or original(name))
    path = tmp_path / "invalid-fall.sqlite"
    archive = live_archive.LiveArchive(path)
    timestamp = time.time()
    try:
        archive.observe("cam04", "session", 1, timestamp, np.zeros((120, 160, 3), np.uint8),
                        [row(timestamp, track=1), row(timestamp, track=2)])
        def saved():
            if not path.exists(): return False
            with sqlite3.connect(path) as con:
                try: return con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (1,) and bool(list_alerts(con))
                except sqlite3.OperationalError: return False
        wait_until(saved)
    finally:
        archive.close()
    assert "Fall alert settings are invalid" in archive.error
    with sqlite3.connect(path) as con:
        assert [a["feature"] for a in list_alerts(con)] == ["occupancy"]
