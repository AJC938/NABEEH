"""Zone geometry and alert evidence must stay attached to the right pixels/person."""
import json
import sqlite3
from types import SimpleNamespace

import cv2
import numpy as np

from src.dashboard import live_picture, overlays, recordings
from src.dashboard.restricted_display import (describe_restricted, restricted_alert_person,
                                               restricted_alert_zone, restricted_evidence_start)
from src.pipeline import db
from src.pipeline.live_archive import ensure_schema


def test_tracking_draws_scaled_boundary_without_mutating_camera_frame(monkeypatch):
    image = np.full((100, 200, 3), 30, np.uint8)
    image.setflags(write=False)
    points = np.array([[20, 40], [180, 40], [180, 90], [20, 90]], np.float32)
    active = [True]
    zone = SimpleNamespace(name="cam04_restricted_1", label="Door",
                           restriction=SimpleNamespace(active=lambda t: active[0]),
                           scaled_points=lambda w, h: points * np.array([w/200, h/100]))
    scene = SimpleNamespace(follow=None, zones={"restricted": {"cam04": [zone]}})
    sample = SimpleNamespace(image=image, timestamp=1_800_000_000., rows=(), sequence=1)
    captures = []
    original = cv2.polylines

    def capture(target, polygons, closed, color, *args):
        captures.append((polygons[0].copy(), color))
        return original(target, polygons, closed, color, *args)

    monkeypatch.setattr(cv2, "polylines", capture)
    for enabled, expected in ((True, overlays.SKY), (False, overlays.GREY)):
        active[0] = enabled
        rendered, _, _ = live_picture.render(sample, "cam04", "tracking", scene, 100,
                                             check_alerts=False)
        np.testing.assert_array_equal(captures[-1][0], points * .5)
        assert captures[-1][1] == expected
        assert rendered.shape == (50, 100, 3)
    assert np.all(image == 30)
    count = len(captures)
    live_picture.render(sample, "cam04", "normal", scene, 100, check_alerts=False)
    assert len(captures) == count


def test_pending_identity_alert_selects_only_its_original_local_encounter():
    target = dict(track_id=7, session="one", segment="encounter-a", global_id=None)
    assert restricted_alert_person(target, target)
    assert restricted_alert_person(dict(target, global_id="P009"), target)
    assert not restricted_alert_person(dict(target, track_id=8), target)
    assert not restricted_alert_person(dict(target, session="two"), target)
    assert not restricted_alert_person(dict(target, segment="encounter-b"), target)


def test_recorded_evidence_preserves_local_keys_and_historical_boundary():
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    ensure_schema(con)
    rows = [dict(track_id=i, session="connection", segment=f"encounter-{i}", global_id=None,
                 bbox=[10*i, 10, 10*i+5, 30], confidence=.9) for i in (1, 2)]
    con.execute("INSERT INTO live_frames(camera,session,seq,t,local_day,width,height,boxes,jpeg) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                ("cam04", "connection", 1, 100., "2026-11-19", 200, 100, json.dumps(rows), b"fixture"))
    loaded = recordings.alert_rows(con, "cam04", 1)
    assert [restricted_alert_person(row, rows[1]) for row in loaded] == [False, True]
    assert recordings.alert_rows(con, "cam05", 1) == []
    details = dict(zone="cam04_restricted_1", zone_label="Original door",
                   points=[[0, 0], [100, 0], [100, 100], [0, 100]], reference_size=[200, 100])
    zone = restricted_alert_zone(details, "cam04", 100, 50)
    assert zone.label == "Original door" and zone.contains(25, 25) and not zone.contains(75, 25)
    assert details["points"][2] == [100, 100]
    assert restricted_alert_zone({}, "cam04", 100, 50) is None
    con.close()


def test_alert_description_names_zone_and_stay_limit_without_inventing_id():
    details = dict(zone_label="Door", track_id=8, session="secret-session",
                   duration_seconds=30.5, dwell_seconds=30)
    text = describe_restricted("restricted_dwell", details)
    assert "Unidentified person" in text and "Door" in text and "30.5 s" in text and "30 s" in text
    assert "secret-session" not in text
    confirmed = describe_restricted("restricted_entry", dict(details, global_id="P004"))
    assert "P004" in confirmed and "restricted hours" in confirmed


def test_stay_alert_review_includes_the_full_observed_stay():
    alert = dict(t_start=1030., details={"entered_at": 1000.})
    assert restricted_evidence_start(alert) == 1000.
    for invalid in (1031., float('nan'), -1., None, "bad"):
        assert restricted_evidence_start(dict(alert, details={"entered_at": invalid})) == 1030.
