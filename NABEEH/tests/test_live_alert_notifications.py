"""Only a newly inserted event may trigger a live dashboard notification."""
import json
from contextlib import closing

from streamlit.testing.v1 import AppTest

from src.dashboard import app, data


def test_intrusion_notice_survives_a_review_and_is_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(app, "camera_label", lambda cam: "Front camera")
    with closing(data.connect()) as con, con:
        con.execute("INSERT INTO alerts(feature,camera_id) VALUES ('density','cam04')")

    page = AppTest.from_string("from src.dashboard.app import live_alert_notifications\nlive_alert_notifications()")

    def toasts():
        page.run(timeout=10)
        assert not page.exception
        return [e.proto.body for e in page.get("toast")]

    assert toasts() == []  # opening the app does not announce historical events
    with closing(data.connect()) as con, con:
        con.execute("UPDATE alerts SET decision='confirmed' WHERE alert_id=1")
        con.execute("INSERT INTO alerts(feature,camera_id,details) VALUES ('restricted_entry','cam04',?)",
                    (json.dumps({"zone_label": "East gate"}),))
    assert toasts() == ["Intrusion in East gate · Front camera"]
    with closing(data.connect()) as con, con:
        con.execute("UPDATE alerts SET decision=NULL WHERE alert_id=1")
        con.execute("UPDATE alerts SET t_end=12 WHERE alert_id=2")
    assert toasts() == []  # decision undo and another frame inside are not new alerts
    with closing(data.connect()) as con, con:
        con.executemany("INSERT INTO alerts(feature,camera_id,details) VALUES ('restricted_entry','cam04',?)",
                        [(json.dumps({"zone_label": "East gate"}),)] * 2)
        con.execute("INSERT INTO alerts(feature,camera_id) VALUES ('restricted_dwell','cam04')")
    assert toasts() == ["2 intrusions in East gate · Front camera", "1 new alert to review."]
    assert toasts() == []


def test_first_intrusion_type_and_camera_appear_in_open_alerts(tmp_path, monkeypatch):
    from src import config
    from tests.test_alert_screenshot_ui import event, seed

    monkeypatch.setattr(data, "DB_PATH", tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    (tmp_path / "zones.yaml").write_text("zones: {}\n")
    (tmp_path / "cameras.yaml").write_text("cameras: {}\n")
    with closing(data.connect()) as con, con:
        existing = event()
        existing["feature"] = "restricted_dwell"
        seed(con, existing)

    ui = AppTest.from_string("from src.dashboard.app import alerts_body\nalerts_body()").run()
    assert not ui.exception
    with closing(data.connect()) as con, con:
        seed(con, dict(event(1005.), camera_id="cam05"))
    ui.run()
    assert not ui.exception
    assert [b.key for b in ui.button if b.label == "Review"] == ["av2", "av1"]
    # An explicitly narrowed filter remains effective even as another camera reports an entry.
    ui.multiselect(key="alert_cams").set_value(["cam04"]).run()
    with closing(data.connect()) as con, con:
        seed(con, dict(event(1008.), camera_id="cam06"))
    ui.run()
    assert not ui.exception
    assert ui.multiselect(key="alert_cams").value == ["cam04"]
    assert [b.key for b in ui.button if b.label == "Review"] == ["av1"]
