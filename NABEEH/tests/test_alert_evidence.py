"""Alert evidence preserves the original event pixels without enabling recording."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
import sqlite3
import time

import cv2
import numpy as np
import pytest

from src import config
from src.alerts.alerts import AlertManager, list_alerts, set_decision
from src.dashboard import data
from src.pipeline import db, live_archive
from src.pipeline.alert_evidence import AlertEvidence, read_snapshot


def connection():
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    return con


def person(track=1):
    return dict(track_id=track, segment="one", global_id=None, state="IDENTIFYING",
                bbox=[10, 10, 40, 80], confidence=.95)


def event(camera="A", raised=100., **details):
    return dict(feature="restricted_entry", camera_id=camera, subject="zone-person",
                t_start=raised, t_raised=raised, details=details)


def pixels(snapshot):
    return cv2.imdecode(np.frombuffer(snapshot["jpeg"], np.uint8), cv2.IMREAD_COLOR)


def test_new_alert_has_immutable_frame_rows_geometry_and_decision(monkeypatch):
    con = connection()
    evidence = AlertEvidence(con)
    calls = []
    encode = cv2.imencode
    def spy(*args, **kwargs):
        calls.append(1)
        return encode(*args, **kwargs)
    monkeypatch.setattr(cv2, "imencode", spy)
    image = np.full((100, 120, 3), 71, np.uint8)
    rows = [person()]
    evidence.observe("A", "session-1", 7, 100., image, rows)
    image[:] = 240  # a mutable caller cannot alter the retained observation
    details = dict(zone="A_restricted_1", points=[[0, 0], [50, 0], [50, 90]], reference_size=[120, 100])
    manager = AlertManager(con, {"restricted_entry": {"min_duration_s": 0, "cooldown_s": 3}}, on_raised=evidence.capture)
    first = manager.send_alert(100., "restricted_entry", "A", "local-one", "high", details)
    second = manager.send_alert(100., "restricted_entry", "A", "local-two", "high", details)
    manager.end_step(100.)
    assert len(calls) == 1  # one JPEG per source observation, reused for two events
    original = read_snapshot(con, first)
    assert original["captured_at"] == 100. and original["sequence"] == 7
    assert original["session"] == "session-1" and original["camera_id"] == "A"
    assert np.all(pixels(original) == 71) and original["rows"] == rows
    assert read_snapshot(con, second)["jpeg"] == original["jpeg"]
    set_decision(con, first, "confirmed")
    evidence.observe("A", "session-1", 8, 100.5, image, [dict(person(), global_id="P999")])
    details["points"] = [[1, 1], [20, 1], [20, 20]]
    manager.send_alert(100.5, "restricted_entry", "A", "local-one", "high", details)
    manager.end_step(100.5)
    assert read_snapshot(con, first) == original and len(calls) == 1
    assert list_alerts(con)[0]["decision"] == "confirmed"
    assert con.execute("SELECT decision FROM operator_decision_history").fetchall() == [("confirmed",)]


def test_group_source_is_same_camera_not_future_or_stale_and_is_honestly_timestamped():
    con = connection()
    evidence = AlertEvidence(con)
    evidence.observe("A", "a", 1, 100., np.full((10, 20, 3), 12, np.uint8), [person()])
    evidence.observe("B", "b", 1, 100.4, np.full((10, 20, 3), 220, np.uint8), [person()])
    evidence.capture(1, event("A", 100.4))
    saved = read_snapshot(con, 1)
    assert saved["captured_at"] == 100. and saved["raised_at"] == 100.4
    assert np.all(pixels(saved) == 12)
    evidence.capture(2, event("B", 100.2))  # B's only frame is in this event's future
    evidence.capture(3, event("C", 100.4))  # no C image: never substitute A/B
    evidence.capture(4, event("A", 101.1))  # old source has expired
    assert all(read_snapshot(con, key) is None for key in (2, 3, 4))


def test_snapshot_cache_is_bounded_and_rejects_old_sequences():
    con = connection()
    evidence = AlertEvidence(con, max_sources=2)
    for i, camera in enumerate(("A", "B", "C")):
        evidence.observe(camera, "session", 5, 100., np.full((10, 20, 3), i, np.uint8), [])
    assert list(evidence.sources) == ["B", "C"]
    evidence.observe("C", "session", 4, 100.1, np.full((10, 20, 3), 230, np.uint8), [])
    evidence.capture(1, event("C", 100.2))
    assert read_snapshot(con, 1)["sequence"] == 5 and np.all(pixels(read_snapshot(con, 1)) == 2)


@pytest.mark.parametrize("failure", ["jpeg", "callback", "storage"])
def test_evidence_failure_keeps_alert_and_does_not_backfill_a_later_frame(monkeypatch, failure):
    con = connection()
    evidence = AlertEvidence(con)
    evidence.observe("A", "session", 1, 100., np.full((10, 20, 3), 10, np.uint8), [])
    callback = evidence.capture
    if failure == "jpeg":
        monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    elif failure == "storage":
        con.execute("CREATE TRIGGER reject_evidence BEFORE INSERT ON alert_snapshots BEGIN SELECT RAISE(ABORT,'fixture'); END")
    else:
        callback = lambda *args: (_ for _ in ()).throw(RuntimeError("fixture"))
    manager = AlertManager(con, {"density": {"min_duration_s": 0, "cooldown_s": 0}}, on_raised=callback)
    aid = manager.send_alert(100., "density", "A", "zone", "high", {})
    manager.end_step(100.)
    assert len(list_alerts(con)) == 1 and read_snapshot(con, aid) is None
    monkeypatch.undo()
    if failure == "storage":
        con.execute("DROP TRIGGER reject_evidence")
    manager.on_raised = evidence.capture
    evidence.observe("A", "session", 2, 100.5, np.full((10, 20, 3), 220, np.uint8), [])
    manager.send_alert(100.5, "density", "A", "zone", "high", {})
    manager.end_step(100.5)
    assert read_snapshot(con, aid) is None


def test_old_alerts_without_snapshot_remain_explicitly_unavailable():
    con = connection()
    assert read_snapshot(con, 10) is None


def test_delete_snapshot_preserves_alert_decision_recording_and_other_screenshots(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.sqlite3")
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    with closing(data.connect()) as con:
        assert not data.delete_alert_snapshot(1)  # a database with no evidence table yet
        evidence = AlertEvidence(con)
        evidence.observe("A", "session", 7, 100., np.full((10, 20, 3), 42, np.uint8), [])
        manager = AlertManager(con, {"density": {"min_duration_s": 0, "cooldown_s": 1}}, on_raised=evidence.capture)
        first = manager.send_alert(100., "density", "A", "zone-one", "high")
        second = manager.send_alert(100., "density", "A", "zone-two", "low")
        manager.end_step(100.)
        set_decision(con, first, "confirmed")
        neighbour = read_snapshot(con, second)
        assert read_snapshot(con, first)["jpeg"] == neighbour["jpeg"]
        con.execute("""INSERT INTO live_frames(camera,session,seq,t,local_day,width,height,jpeg)
                       VALUES('A','session',7,100,'2026-11-28',20,10,?)""", (neighbour["jpeg"],))
        con.commit()
        alerts_before = list_alerts(con)
        history_before = con.execute("SELECT * FROM operator_decision_history").fetchall()

        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(data.delete_alert_snapshot, (first, first))) == [False, True]

        assert read_snapshot(con, first) is None
        assert read_snapshot(con, second) == neighbour
        assert list_alerts(con) == alerts_before
        assert con.execute("SELECT * FROM operator_decision_history").fetchall() == history_before
        assert con.execute("SELECT jpeg FROM live_frames").fetchall() == [(neighbour["jpeg"],)]
        assert manager.send_alert(100.5, "density", "A", "zone-one", "high") == first
        manager.end_step(100.5)
        assert read_snapshot(con, first) is None


def test_invalid_new_source_cannot_substitute_an_earlier_picture():
    con = connection()
    evidence = AlertEvidence(con)
    evidence.observe("A", "session", 1, 100., np.zeros((10, 20, 3), np.uint8), [])
    evidence.observe("A", "session", 2, 100.1, np.zeros((10, 20, 3), np.uint8),
                     [dict(person(), confidence=float("nan"))])
    evidence.capture(1, event("A", 100.1))
    assert read_snapshot(con, 1) is None


def test_archive_surfaces_screenshot_failure_without_losing_alert(tmp_path, monkeypatch):
    original = config.load
    settings = deepcopy(original("thresholds"))
    settings["alerts"]["occupancy"] = {"min_duration_s": 0, "cooldown_s": 0}
    values = {"thresholds": settings, "cameras": {"cameras": {"cam04": {"recording": False, "max_people": 1}}},
              "zones": {"zones": {}}}
    monkeypatch.setattr(config, "load", lambda name: values.get(name) or original(name))
    monkeypatch.setattr(cv2, "imencode", lambda *args: (False, None))
    path = tmp_path / "failed-image.sqlite"
    worker = live_archive.LiveArchive(path)
    try:
        worker.observe("cam04", "session", 1, time.time(), np.zeros((100, 100, 3), np.uint8), [person(1), person(2)])
        deadline = time.monotonic()+3
        while worker.error is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert "screenshot could not be saved" in worker.error
        with sqlite3.connect(path) as con:
            assert len(list_alerts(con)) == 1
            assert read_snapshot(con, list_alerts(con)[0]["alert_id"]) is None
            assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (0,)
    finally:
        worker.close()


def test_recording_off_live_sources_all_capture_the_triggering_frame(tmp_path, monkeypatch):
    original = config.load
    values = deepcopy(original("thresholds"))
    values["alerts"] = {name: {"min_duration_s": 0, "cooldown_s": 0} for name in values["alerts"]}
    site = {"cameras": {"cam04": {"recording": False, "max_people": 1, "area": "Hall"}},
            "groups": {"Hall": {"max_people": 1}}}
    zone_document = {"zones": {
        "cam04_density_1": {"label": "Capacity", "max_people": 1, "points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
        "cam04_restricted_1": {"label": "Restricted", "points": [[0, 0], [100, 0], [100, 100], [0, 100]],
            "reference_size": [100, 100], "enabled": True, "timezone": "Asia/Riyadh", "schedule": {"mode": "always"},
            "entry_alert": True, "dwell_seconds": .1}}}
    monkeypatch.setattr(config, "load", lambda name: {"thresholds": values, "cameras": site, "zones": zone_document}.get(name) or original(name))
    path = tmp_path / "events.sqlite"
    worker = live_archive.LiveArchive(path)
    start = time.time()
    try:
        rows = [person(1), person(2)]
        worker.observe("cam04", "session", 1, start, np.full((100, 100, 3), 37, np.uint8), rows)
        def wait_for(count):
            deadline = time.monotonic()+3
            while time.monotonic() < deadline:
                if path.exists():
                    with sqlite3.connect(path) as con:
                        try:
                            if con.execute("SELECT COUNT(*) FROM alert_snapshots").fetchone()[0] >= count:
                                return
                        except sqlite3.OperationalError:
                            pass
                time.sleep(.01)
            raise AssertionError(worker.error or "Alert screenshot was not persisted")
        wait_for(5)  # zone density, camera capacity, group capacity, two entries
        time.sleep(.12)
        second = time.time()
        worker.observe("cam04", "session", 2, second, np.full((100, 100, 3), 151, np.uint8), rows)
        wait_for(7)  # two newly triggered dwell alerts
        with sqlite3.connect(path) as con:
            alerts = list_alerts(con)
            assert {a["feature"] for a in alerts} == {"density", "occupancy", "restricted_entry", "restricted_dwell"}
            assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (0,)
            for alert in alerts:
                snapshot = read_snapshot(con, alert["alert_id"])
                expected = 151 if alert["feature"] == "restricted_dwell" else 37
                assert np.all(pixels(snapshot) == expected)
                assert snapshot["captured_at"] == (second if expected == 151 else start)
                if alert["feature"] != "occupancy":
                    assert snapshot["details"]["points"] and snapshot["details"]["reference_size"] == [100, 100]
            assert worker.error is None
    finally:
        worker.close()
