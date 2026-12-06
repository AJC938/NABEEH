"""Possible-fall evidence never depends on a P-number or pose-display toggle."""
from copy import deepcopy
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.dashboard import app, data, live_picture, overlays
from src.dashboard.alert_picture import snapshot_jpeg
from src.dashboard.fall_display import (FALL_RED, confirmed_fall, describe_fall,
                                        fall_alert_person, fall_evidence_start, fall_label)
from src.pipeline.alert_evidence import AlertEvidence


def person(track=7, **changes):
    return dict(dict(track_id=track, session="connection", segment=f"encounter-{track}",
                     global_id=None, state="IDENTIFYING", confidence=.9,
                     bbox=[20, 50, 180, 130]), **changes)


def details(**changes):
    return dict(dict(camera_id="cam04", track_id=7, session="connection", segment="encounter-7",
                     episode_id="episode", global_id=None, onset_at=1000., confirmed_at=1002.,
                     observed_at=1002.), **changes)


def source(rows, captured=1002., session="connection"):
    image = np.full((180, 320, 3), 30, np.uint8)
    image.setflags(write=False)
    return SimpleNamespace(image=image, rows=rows, session=session, sequence=2,
                           captured_at=captured, timestamp=captured)


@pytest.mark.parametrize("mode", ["tracking", "density", "search"])
@pytest.mark.parametrize("kind,label,note_text", [("fall", "Possible fall", "1 possible fall"),
                                                  ("person_down", "Person down", "1 person down")])
def test_fall_red_overrides_follow_and_modes_without_exposing_pending_id(mode, kind, label, note_text, monkeypatch):
    fall = dict(state="confirmed", kind=kind, episode_id="episode", observed_at=1002.)
    pending = person(global_id="P999", fall=fall)
    known = person(8, bbox=[210, 40, 280, 150], global_id="P002", state="CONFIRMED")
    sample = source((pending, known))
    scene = SimpleNamespace(follow=("cam04", 2), zones={}, show_pose=False,
                            search_hits={("cam04", 999): dict(decision=None, score=.9, rank=1)})
    labels, boxes = [], []
    original_text, original_box = cv2.putText, cv2.rectangle

    def text(image, label, *args):
        labels.append(label)
        return original_text(image, label, *args)

    def box(image, left, right, color, *args):
        boxes.append((left, right, color))
        return original_box(image, left, right, color, *args)

    monkeypatch.setattr(cv2, "putText", text)
    monkeypatch.setattr(cv2, "rectangle", box)
    rendered, note, _ = live_picture.render(sample, "cam04", mode, scene, 320, check_alerts=False)
    assert ((20, 50), (180, 130), FALL_RED) in boxes
    assert label in labels and not any("P999" in text for text in labels)
    assert note_text in note and np.all(sample.image == 30)
    assert not np.shares_memory(rendered, sample.image)
    if mode == "tracking":
        assert ((210, 40), (280, 150), overlays.YELLOW) in boxes


def test_suspected_and_stale_fall_cannot_draw_red_on_new_camera_pixels():
    scene = SimpleNamespace(follow=None, zones={}, show_pose=False)
    suspected = source((person(fall={"state": "suspected"}),))
    result = live_picture.render(suspected, "cam04", "tracking", scene, 320, check_alerts=False)[0]
    assert not np.any(np.all(result == FALL_RED, axis=-1))
    old = source((person(fall={"state": "confirmed"}),), captured=1002.)
    raw = source(None, captured=1003.)
    raw.sequence = 3
    chosen = live_picture.tracking_sample(raw, old, old, 1003.)
    assert chosen is raw
    result = live_picture.render(chosen, "cam04", "tracking", scene, 320, check_alerts=False)[0]
    assert np.all(result == 30)
    assert live_picture.tracking_sample(source(None, session="reconnected"), old, old, 1002.) is not old
    assert not confirmed_fall(person(fall=None))
    for observed in (None, 1001., "bad", float("nan")):
        sample = source((person(fall={"state": "confirmed", "observed_at": observed}),))
        rendered = live_picture.render(sample, "cam04", "tracking", scene, 320, check_alerts=False)[0]
        assert not np.any(np.all(rendered == FALL_RED, axis=-1))


def test_legacy_fall_kind_stays_compatible_and_unknown_kind_is_not_published():
    legacy = person(fall={"state": "confirmed", "observed_at": 1002.})
    assert confirmed_fall(legacy, 1002.)
    assert fall_label() == "Possible fall"
    assert not confirmed_fall(person(fall=dict(legacy["fall"], kind="unknown")), 1002.)
    assert app.FEATURE_LABEL["fall"] == "Possible fall"
    assert app.FEATURE_LABEL["person_down"] == "Person down"


@pytest.mark.parametrize("kind,label", [("fall", "Possible fall"), ("person_down", "Person down")])
def test_fall_snapshot_matches_only_its_frozen_camera_and_local_encounter(kind, label, monkeypatch):
    rows = [person(), person(session="another"), person(segment="reused-track")]
    pixels = np.full((180, 320, 3), 30, np.uint8)
    snapshot = dict(camera_id="cam04", feature=kind, width=320, height=180,
                    jpeg=cv2.imencode(".jpg", pixels)[1].tobytes(), details=details(kind=kind), rows=rows)
    before = deepcopy(snapshot)
    colors, labels = [], []
    rectangle, put_text = cv2.rectangle, cv2.putText

    def box(image, left, right, color, *args):
        colors.append(color)
        return rectangle(image, left, right, color, *args)

    def text(image, label, *args):
        labels.append(label)
        return put_text(image, label, *args)

    monkeypatch.setattr(cv2, "rectangle", box)
    monkeypatch.setattr(cv2, "putText", text)
    snapshot_jpeg.clear()
    assert snapshot_jpeg(snapshot)
    assert colors == [FALL_RED, overlays.GREY, overlays.GREY]
    assert labels == [label] and snapshot == before
    assert not fall_alert_person(rows[0], details(), "cam05")
    assert not fall_alert_person(person(track=8), details(), "cam04")
    assert not fall_alert_person(rows[0], {}, "cam04")
    assert fall_alert_person(person(global_id="P123"), details(), "cam04")
    assert "Unidentified person" in describe_fall(details(global_id="P-1"))
    assert "P004" in describe_fall(details(global_id="P004"))
    assert "connection" not in describe_fall(details())
    assert fall_label("P-1") == "Possible fall"
    assert fall_label("P003", "person_down") == "P003 | Person down"
    assert "lying down" in describe_fall(details(kind="person_down"))
    assert fall_evidence_start(dict(t_start=1002., details=details())) == 1000.


@pytest.mark.parametrize("kind,label", [("fall", "Possible fall"), ("person_down", "Person down")])
def test_fall_alert_review_works_recording_off_and_never_targets_other_unknown_people(kind, label, tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    (folder / "zones.yaml").write_text("zones: {}\n")
    (folder / "cameras.yaml").write_text("cameras:\n  cam04:\n    recording: false\n")
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    monkeypatch.setattr(config, "CONFIG_DIR", folder)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(data, "_prepared", None)
    con = data.connect()
    event = dict(feature=kind, camera_id="cam04", subject="episode", severity="high",
                 t_start=1000., t_raised=1002., t_end=1002., details=details(kind=kind))
    aid = con.execute("INSERT INTO alerts(feature,camera_id,subject,severity,t_start,t_raised,t_end,details) "
                      "VALUES(?,?,?,?,?,?,?,?)", tuple(event[key] for key in
                      ("feature", "camera_id", "subject", "severity", "t_start", "t_raised", "t_end"))
                      + (json.dumps(event["details"]),)).lastrowid
    rows = [person(), person(8, bbox=[210, 30, 280, 150])]
    sample = source(rows)
    evidence = AlertEvidence(con)
    evidence.observe("cam04", "connection", 2, 1002., sample.image, rows)
    evidence.capture(aid, event)
    con.commit()
    frozen = data.alert_snapshot(con, aid)
    ui = AppTest.from_string("from src.dashboard.app import alerts_body\nalerts_body()").run(timeout=10)
    assert not ui.exception and len(ui.image) == 2
    assert any("Unidentified person" in text.value for text in ui.markdown)
    assert ui.pills(key="alert_types").format_func(kind) == label
    assert any("No frames were recorded" in info.value for info in ui.info)
    assert ui.button(key=f"av{aid}").label == "Review"
    # Later live observations without a current warning do not replace saved event evidence.
    recovered = source([person(bbox=[80, 30, 130, 160])], captured=1003.)
    assert "fall" not in recovered.rows[0]
    evidence.observe("cam04", "connection", 3, 1003., recovered.image, recovered.rows)
    ui.run()
    assert not ui.exception and len(ui.image) == 2
    assert data.alert_snapshot(con, aid) == frozen
    ui.segmented_control(key="alert_status").set_value("all").run()
    ui.button(key=f"ac{aid}").click().run()
    ui.button(key=f"ar{aid}").click().run()
    assert not ui.exception
    assert con.execute("SELECT decision FROM alerts").fetchone() == ("rejected",)
    assert con.execute("SELECT COUNT(*) FROM operator_decision_history").fetchone() == (2,)
    assert data.alert_snapshot(con, aid) == frozen
    # Both people have unknown global IDs; only the original local encounter is red.
    con.execute("INSERT INTO live_frames(camera,session,seq,t,local_day,width,height,boxes,jpeg) "
                "VALUES(?,?,?,?,?,?,?,?,?)", ("cam04", "connection", 2, 1002., "2026-11-19", 320, 180,
                json.dumps(rows), frozen["jpeg"]))
    con.commit()
    seen = []
    rectangle = cv2.rectangle

    def box(image, left, right, color, *args):
        seen.append((left, right, color))
        return rectangle(image, left, right, color, *args)

    monkeypatch.setattr(cv2, "rectangle", box)
    review = AppTest.from_string("from src.dashboard.app import connect, alert_log, show_alert_in_video\n"
                                "con=connect()\nshow_alert_in_video(con, alert_log.list_alerts(con)[0], {})\n"
                                "con.close()").run(timeout=10)
    assert not review.exception
    assert ((20, 50), (180, 130), FALL_RED) in seen
    assert ((210, 30), (280, 150), overlays.GREY) in seen
    assert f"{label} encounter in red" in review.image[0].proto.imgs[0].caption
    seen.clear()
    rows[0]["session"] = "reconnected"
    con.execute("UPDATE live_frames SET boxes=?", (json.dumps(rows),))
    con.commit()
    review.run()
    assert not review.exception and all(item[2] != FALL_RED for item in seen)
    assert "not detected" in review.image[0].proto.imgs[0].caption
    con.close()
