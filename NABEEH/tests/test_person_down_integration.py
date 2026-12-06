"""Person-down episodes stay separate from observed falls and from Global ID decisions."""
from copy import deepcopy
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src import config
from src.alerts.alerts import list_alerts, set_decision
from src.features.fall_alerts import FallAlerts, sanitized_fall
from src.live.detection_geometry import OcclusionBox, TrackingDetections
from src.live.fall_detection import FallDetector
from src.live.identity_service import GlobalIdentityService
from src.live.tracking import observed_rows
from src.pipeline import db, live_archive
from src.pipeline.alert_evidence import AlertEvidence, read_snapshot
from tests.test_live_fall_detection import person
from tests.test_live_fall_integration import row, continued, wait_until


def down_row(timestamp, **kwargs):
    result = row(timestamp, **kwargs)
    result["fall"]["kind"] = result["fall"]["event"]["kind"] = "person_down"
    result["fall"]["event"]["evidence"] = {"body_aspect": 3., "box_aspect": 2.5,
        "leg_angle_degrees": 85., "lower_body_ratio": .1, "body_span_pixels": 150., "supported_seconds": 2.}
    return result


def test_kind_is_validated_and_legacy_fall_defaults_remain_explicit():
    old = row(100.)
    assert sanitized_fall(old["fall"], track_id=7, segment="encounter")["kind"] == "fall"
    down = down_row(100.)
    normalized = live_archive.normalized_rows([down], "session")[0]["fall"]
    assert normalized["kind"] == normalized["event"]["kind"] == "person_down"
    assert normalized["event"]["evidence"] == down["fall"]["event"]["evidence"]
    down["fall"]["event"]["kind"] = "fall"
    assert sanitized_fall(down["fall"], track_id=7, segment="encounter") is None
    down["fall"]["kind"] = {}
    assert sanitized_fall(down["fall"], track_id=7, segment="encounter") is None


def test_disabling_person_down_preserves_the_original_fall_alert_path():
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    monitor = FallAlerts(con, {"enabled": True, "person_down_enabled": False})
    monitor.observe("A", "session", 1, 100., [down_row(100.)], now=100.)
    assert list_alerts(con) == []
    monitor.observe("A", "session", 2, 100.2, [row(100.2)], now=100.2)
    assert [event["feature"] for event in list_alerts(con)] == ["fall"]


@pytest.mark.parametrize("initial_kind", ["fall", "person_down"])
def test_first_episode_kind_decision_and_screenshot_are_immutable_even_after_restart(initial_kind):
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    evidence = AlertEvidence(con)
    monitor = FallAlerts(con, {"enabled": True}, on_raised=evidence.capture)
    source = row(100.) if initial_kind == "fall" else down_row(100.)
    evidence.observe("A", "session", 1, 100., np.full((120, 160, 3), 22, np.uint8), [source])
    monitor.observe("A", "session", 1, 100., [source], now=100.)
    event = list_alerts(con)[0]
    frozen = deepcopy(event["details"])
    snapshot = read_snapshot(con, event["alert_id"])
    set_decision(con, event["alert_id"], "confirmed")
    # Even malformed upstream episode reclassification cannot create two alerts.
    later = continued(source, 100.2)
    later["fall"]["kind"] = later["fall"]["event"]["kind"] = "fall" if initial_kind == "person_down" else "person_down"
    later["fall"]["event"]["global_id"] = "P999"
    monitor = FallAlerts(con, {"enabled": True}, on_raised=evidence.capture)
    evidence.observe("A", "session", 2, 100.2, np.full((120, 160, 3), 240, np.uint8), [later])
    monitor.observe("A", "session", 2, 100.2, [later], now=100.2)
    events = list_alerts(con)
    assert len(events) == 1 and events[0]["feature"] == initial_kind
    assert events[0]["details"] == frozen and events[0]["decision"] == "confirmed"
    assert read_snapshot(con, event["alert_id"]) == snapshot


def run_identity_sequence(postures, *, blocker_at=(), segment_rotation_at=()):
    """Use actual submit geometry/segment rules, with no model or background worker."""
    now = [10.]
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    evidence = AlertEvidence(con)
    alerts = FallAlerts(con, {"enabled": True}, on_raised=evidence.capture)
    detector = FallDetector()
    records = []
    with patch.object(threading.Thread, "start"), patch("src.live.identity_service.time.monotonic", side_effect=lambda: now[0]):
        identity = GlobalIdentityService(["A"], settings={})
        for sequence, posture in enumerate(postures, 1):
            now[0] = timestamp = round(10. + (sequence - 1) * .2, 6)
            body = person(posture, track=7)
            detections = TrackingDetections([SimpleNamespace(track_id=7, cls="person", box=body["bbox"], conf=.9)],
                occlusion_blockers=(OcclusionBox((220., 280., 350., 350.), .2),) if sequence in blocker_at else ())
            image = np.full((480, 640, 3), sequence, np.uint8)
            capture = SimpleNamespace(image=image, sequence=sequence, captured_at=timestamp,
                                      generation=("connection", 1), connection_id=1)
            if sequence in segment_rotation_at:
                # Actual identity retirement path, with no learned identity reused.
                previous = identity._segments["A"][7]
                identity._new_segment("A", 7, previous.context, timestamp, body["bbox"], previous)
            labels = identity.submit("A", capture, detections)
            rows = tuple(dict(item, keypoints=body["keypoints"]) for item in observed_rows(detections, labels))
            output = detector.update("A", "session:connection:epoch", sequence, timestamp, rows, (640, 480), now=timestamp)
            packed = live_archive.normalized_rows(output, "session")
            evidence.observe("A", "session", sequence, timestamp, image, packed)
            alerts.observe("A", "session", sequence, timestamp, packed, now=timestamp)
            records.append((timestamp, labels[7]["segment"], deepcopy(output), len(list_alerts(con))))
    return con, records


def test_identity_occlusion_segment_rotation_can_confirm_person_down_without_inventing_a_fall():
    con, records = run_identity_sequence(["upright"] * 3 + ["lying"] * 16, blocker_at={4})
    assert records[2][1] != records[3][1]  # actual submit rotated the logical encounter
    events = list_alerts(con)
    assert len(events) == 1 and events[0]["feature"] == "person_down"
    event = events[0]
    assert event["details"]["confirmed_at"] - event["details"]["onset_at"] >= 2. - 1e-6
    assert event["details"]["segment"] == records[3][1]
    assert event["details"]["global_id"] is None
    assert all((item[2][0].get("fall") or {}).get("kind") != "fall" for item in records)
    saved = read_snapshot(con, event["alert_id"])
    assert saved["camera_id"] == "A" and saved["captured_at"] == event["t_raised"]
    assert saved["rows"][0]["segment"] == records[3][1]


def test_new_identity_encounter_cannot_borrow_another_person_down_duration():
    con, records = run_identity_sequence(["lying"] * 18, segment_rotation_at={8})
    # Neither 1.2 seconds before the retirement nor a short later view may combine.
    assert records[6][1] != records[7][1]
    assert all(record[3] == 0 for record in records[:17])
    events = list_alerts(con)
    assert len(events) == 1 and events[0]["feature"] == "person_down"
    assert events[0]["details"]["onset_at"] == records[7][0]
    assert events[0]["details"]["global_id"] is None


def test_rapid_observed_fall_wins_once_before_person_down_threshold():
    con, records = run_identity_sequence(["upright"] * 3 + ["lying"] * 20)
    events = list_alerts(con)
    assert len(events) == 1 and events[0]["feature"] == "fall"
    assert events[0]["details"]["confirmed_at"] - events[0]["details"]["onset_at"] < 2.
    assert events[0]["details"]["global_id"] is None
    kinds = {(record[2][0].get("fall") or {}).get("kind") for record in records}
    assert "person_down" not in kinds


def test_recording_off_person_down_has_snapshot_and_never_replays_as_capacity(tmp_path, monkeypatch):
    original = config.load
    thresholds = deepcopy(original("thresholds"))
    thresholds["fall"] = {"enabled": True, "person_down_enabled": True}
    values = {"thresholds": thresholds, "cameras": {"cameras": {"cam04": {"recording": False}}}, "zones": {"zones": {}}}
    monkeypatch.setattr(config, "load", lambda name: values.get(name) or original(name))
    path = tmp_path / "down.sqlite"
    monkeypatch.setattr(live_archive, "_db_path", lambda: path)
    archive = live_archive.LiveArchive(path)
    timestamp = time.time()
    first = down_row(timestamp)
    try:
        archive.observe("cam04", "session", 1, timestamp, np.full((120, 160, 3), 46, np.uint8), [first])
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
        assert event["feature"] == "person_down" and event["details"]["label"] == "Person down"
        snapshot = read_snapshot(con, event["alert_id"])
        assert snapshot["feature"] == "person_down" and snapshot["captured_at"] == timestamp
        assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (0,)
        set_decision(con, event["alert_id"], "rejected")
        live_archive.LiveArchive._record(archive, con, "cam04", "session", 2, timestamp + .1,
            np.zeros((120, 160, 3), np.uint8), [down_row(timestamp + .1, episode="recorded-only")])
        con.commit()
    assert live_archive.recheck_recorded_limits() == []
    with sqlite3.connect(path) as con:
        assert len(list_alerts(con)) == 1 and list_alerts(con)[0]["decision"] == "rejected"
        assert read_snapshot(con, event["alert_id"]) == snapshot
