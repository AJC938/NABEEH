"""Saved event pictures stay reviewable without continuous camera recording."""
from copy import deepcopy
import json
import sqlite3

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src import config
from src.dashboard import app, data
from src.dashboard.alert_picture import snapshot_jpeg
from src.pipeline.alert_evidence import AlertEvidence


def event(stamp=1002.):
    return dict(feature="restricted_entry", camera_id="cam04", subject="cam04_restricted_1:encounter",
        severity="high", t_start=stamp, t_raised=stamp, t_end=stamp,
        details=dict(zone="cam04_restricted_1", zone_label="Original door",
                     points=[[0, 0], [160, 0], [160, 90], [0, 90]], reference_size=[320, 180],
                     track_id=7, session="connection", segment="encounter", global_id=None))


def seed(con, details):
    return con.execute("""INSERT INTO alerts(feature,camera_id,subject,severity,t_start,t_raised,t_end,details)
        VALUES(?,?,?,?,?,?,?,?)""", tuple(details[k] for k in
        ("feature", "camera_id", "subject", "severity", "t_start", "t_raised", "t_end"))
        + (json.dumps(details["details"]),)).lastrowid


def test_alert_cards_and_detail_show_saved_screenshot_without_recording(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    (folder / "zones.yaml").write_text("zones: {}\n")
    (folder / "cameras.yaml").write_text("cameras:\n  cam04:\n    recording: false\n")
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    monkeypatch.setattr(config, "CONFIG_DIR", folder)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(data, "_prepared", None)
    con = data.connect()
    current = event()
    aid = seed(con, current)
    old_id = seed(con, event(1000.))
    pixels = np.full((180, 320, 3), 45, np.uint8)
    rows = [dict(track_id=7, session="connection", segment="encounter", global_id=None,
                 bbox=[20, 10, 90, 150], confidence=.9)]
    archive = AlertEvidence(con)
    archive.observe("cam04", "connection", 5, 1001.9, pixels, rows)
    archive.capture(aid, current)
    con.commit()
    snapshot = data.alert_snapshot(con, aid)
    assert snapshot["captured_at"] == 1001.9
    assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (0,)
    ui = AppTest.from_string("from src.dashboard.app import alerts_body\nalerts_body()").run(timeout=10)
    assert not ui.exception
    assert ui.button(key=f"av{aid}").label == "Review"
    assert len(ui.image) == 2  # compact card plus selected event screenshot
    assert any("No frames were recorded" in item.value for item in ui.info)
    assert any(item.value == "No saved screenshot." for item in ui.caption)
    assert any("captured 16:41.9" in image.proto.imgs[0].caption for image in ui.image)
    ui.button(key=f"av{old_id}").click().run()
    assert not ui.exception and any("No saved screenshot" in item.value for item in ui.info)
    ui.button(key=f"av{aid}").click().run()
    ui.segmented_control(key="alert_status").set_value("all").run()
    ui.button(key=f"ac{aid}").click().run()
    ui.button(key=f"ar{old_id}").click().run()
    assert not ui.exception
    assert con.execute("SELECT decision FROM alerts ORDER BY alert_id").fetchall() == [("confirmed",), ("rejected",)]
    assert con.execute("SELECT COUNT(*) FROM operator_decision_history").fetchone() == (2,)
    assert data.alert_snapshot(con, aid) == snapshot
    # The existing video workflow still works when recorded frames are present.
    for seq, stamp in enumerate((1001.9, 1002.), 1):
        con.execute("""INSERT INTO live_frames(camera,session,seq,t,local_day,width,height,boxes,jpeg)
                       VALUES(?,?,?,?,?,?,?,?,?)""", ("cam04", "connection", seq, stamp, "2026-11-19",
                       320, 180, json.dumps(rows), snapshot["jpeg"]))
    con.commit()
    ui.run()
    assert not ui.exception and len(ui.image) == 3
    ui.slider(key=f"slide{aid}").set_value(0).run()
    assert not ui.exception and data.alert_snapshot(con, old_id) is None
    con.close()


def test_delete_only_selected_screenshot_from_card_or_review(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.db")
    monkeypatch.setattr(app, "all_zones", lambda: {})
    con = data.connect()
    archive = AlertEvidence(con)
    pixels = np.full((180, 320, 3), 45, np.uint8)
    first, second, missing = (seed(con, event(ts)) for ts in (1000., 1002., 1004.))
    for aid, stamp in ((first, 1000.), (second, 1002.)):
        archive.observe("cam04", "connection", aid, stamp, pixels, [])
        archive.capture(aid, event(stamp))
    first_snapshot = data.alert_snapshot(con, first)
    con.execute("UPDATE alert_snapshots SET jpeg=? WHERE alert_id=?", (b"broken", second))
    con.execute("""INSERT INTO live_frames(camera,session,seq,t,local_day,width,height,boxes,jpeg)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                ("cam04", "connection", 1, 1000., "2026-11-19", 320, 180, "[]", first_snapshot["jpeg"]))
    con.commit()

    ui = AppTest.from_string("from src.dashboard.app import alerts_body\nalerts_body()").run(timeout=10)
    ui.segmented_control(key="alert_status").set_value("all").run()
    ui.button(key=f"ac{first}").click().run()
    ui.button(key=f"av{first}").click().run()
    preserved = ("alerts", "operator_decision_history", "live_frames")
    original = {table: con.execute(f"SELECT * FROM {table}").fetchall() for table in preserved}
    first_card = f"delete_screenshot_card_{first}"
    first_review = f"delete_screenshot_review_{first}"
    second_card = f"delete_screenshot_card_{second}"
    assert f"delete_screenshot_card_{missing}" not in {b.key for b in ui.button}
    ui.button(key=first_card).click().run()
    ui.button(key=first_card + "_cancel").click().run()
    assert data.alert_snapshot(con, first) == first_snapshot
    ui.button(key=second_card).click().run()
    ui.button(key=first_review).click().run()
    assert second_card + "_confirm" not in {b.key for b in ui.button}
    assert any(f"alert #{first}?" in item.value for item in ui.caption)
    with monkeypatch.context() as failure:
        def locked(aid):
            raise sqlite3.OperationalError("database is locked")
        failure.setattr(data, "delete_alert_snapshot", locked)
        ui.button(key=first_review + "_confirm").click().run()
        assert not ui.exception and data.alert_snapshot(con, first) == first_snapshot
    ui.button(key=first_review + "_confirm").click().run()
    assert not ui.exception and data.alert_snapshot(con, first) is None
    assert {first_card, first_review}.isdisjoint(b.key for b in ui.button)
    assert any("No saved screenshot" in item.value for item in ui.info)
    assert len(ui.image) == 1  # the recorded frame from the selected alert
    assert data.alert_snapshot(con, second)["jpeg"] == b"broken"
    ui.button(key=second_card).click().run()
    ui.button(key=second_card + "_confirm").click().run()
    assert not ui.exception and data.alert_snapshot(con, second) is None
    for table in preserved:
        assert con.execute(f"SELECT * FROM {table}").fetchall() == original[table]
    con.close()


def test_alert_paging_bounds_screenshot_reads_and_preserves_open_review(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    (folder / "zones.yaml").write_text("zones: {}\n")
    (folder / "cameras.yaml").write_text("cameras:\n  cam04:\n    recording: false\n")
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    monkeypatch.setattr(config, "CONFIG_DIR", folder)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(data, "_prepared", None)
    con = data.connect()
    for index in range(25):
        seed(con, event(1000. + index))
    con.commit()
    reads = []
    original = data.alert_snapshot

    def snapshot(connection, aid):
        reads.append(aid)
        return original(connection, aid)

    monkeypatch.setattr(data, "alert_snapshot", snapshot)
    ui = AppTest.from_string("from src.dashboard.app import alerts_body\nalerts_body()").run(timeout=10)
    assert not ui.exception and len(reads) == 10
    assert {b.key for b in ui.button if b.key.startswith("av")} == {f"av{x}" for x in range(16, 26)}
    ui.button(key="av24").click().run()
    reads.clear()
    ui.number_input(key="alert_page").set_value(2).run()
    assert not ui.exception and len(reads) == 11 and set(reads) == set(range(6, 16)) | {24}
    assert any(item.value == "Alert #24 Screenshot" for item in ui.header)
    assert {b.key for b in ui.button if b.key.startswith("av")} == {f"av{x}" for x in range(6, 16)}
    reads.clear()
    ui.number_input(key="alert_page").set_value(3).run()
    assert not ui.exception and len(reads) == 6
    assert {b.key for b in ui.button if b.key.startswith("av")} == {f"av{x}" for x in range(1, 6)}
    ui.button(key="ac1").click().run()
    ui.segmented_control(key="alert_status").set_value("confirmed").run()
    assert not ui.exception and ui.number_input(key="alert_page").value == 1
    assert {b.key for b in ui.button if b.key.startswith("av")} == {"av1"}
    assert con.execute("SELECT decision FROM alerts WHERE alert_id=1").fetchone() == ("confirmed",)
    con.close()


def test_screenshot_overlay_uses_frozen_geometry_and_local_encounter(monkeypatch):
    pixels = np.full((180, 320, 3), 45, np.uint8)
    jpeg = cv2.imencode(".jpg", pixels)[1].tobytes()
    snapshot = dict(jpeg=jpeg, width=320, height=180, camera_id="cam04", feature="restricted_entry",
        details=event()["details"], rows=[
            dict(track_id=7, session="connection", segment="encounter", global_id=None, bbox=[20, 10, 90, 150]),
            dict(track_id=7, session="new-connection", segment="other", global_id="P999", bbox=[200, 10, 290, 150])])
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
    result = snapshot_jpeg(snapshot)
    assert result and colors == [(59, 212, 255), (180, 164, 154)]
    assert labels == ["Unidentified"] and snapshot == before
    assert cv2.imdecode(np.frombuffer(snapshot_jpeg(snapshot, 180), np.uint8), cv2.IMREAD_COLOR).shape[1] == 180
    assert snapshot_jpeg(dict(snapshot, jpeg=b"broken")) is None
