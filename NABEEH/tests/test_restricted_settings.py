"""Restricted-zone rules save coherently through the operator's Settings form."""
from copy import deepcopy
from datetime import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from src import config
from src.dashboard import common, data, settings, wall


CAPACITY = {"cam04_density_1": {"label": "ff", "max_people": 2,
            "points": [[10, 10], [80, 10], [80, 80], [10, 80]]}}
SHAPE = [[20, 20], [160, 20], [160, 120], [20, 120]]


@pytest.fixture
def local(tmp_path, monkeypatch):
    folder = tmp_path / "config"
    folder.mkdir()
    cameras = {"cameras": {cam: {"source": f"rtsp://192.0.2.{n}:554/Streaming/Channels/101",
                                   "recording": False} for n, cam in enumerate(("cam04", "cam05"), 1)}}
    (folder / "cameras.yaml").write_text(yaml.safe_dump(cameras))
    (folder / "zones.yaml").write_text(yaml.safe_dump({"zones": CAPACITY}))
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    monkeypatch.setattr(config, "CONFIG_DIR", folder)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "operator.sqlite3")
    monkeypatch.setattr(data, "_prepared", None)
    frames = {"cam04": np.full((180, 320, 3), 120, np.uint8)}
    changed = []
    runtime = SimpleNamespace(reconcile=changed.append,
        status=lambda _: {"state": "live"},
        latest=lambda cam: SimpleNamespace(image=frames[cam]) if cam in frames else None)
    monkeypatch.setattr(data, "runtime", lambda: runtime)
    common.site.clear()
    common.video.clear()
    wall.settings.clear()
    yield SimpleNamespace(frames=frames, changed=changed, folder=folder)
    common.site.clear()
    common.video.clear()
    wall.settings.clear()


def _rule(**changes):
    return {"label": "Staff entrance", "points": deepcopy(SHAPE), "reference_size": [320, 180],
            "enabled": True, "timezone": "Asia/Riyadh", "entry_alert": True,
            "dwell_seconds": 15.0, "schedule": {"mode": "scheduled", "days": [4],
            "start": "22:00", "end": "06:00"}} | changes


def test_restricted_helpers_reject_incomplete_rules_without_changing_other_zones(local, monkeypatch):
    class State(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    state = State(redraw="cam04_density_1")
    monkeypatch.setattr(settings, "st", SimpleNamespace(session_state=state))
    con = data.connect()
    con.execute("""INSERT INTO alerts (feature,camera_id,subject,severity,t_start,t_raised,t_end,details,decision)
                   VALUES ('restricted','cam04','previous','high',1,1,2,'{}','confirmed')""")
    con.commit()
    earlier = con.execute("SELECT * FROM alerts").fetchall()
    before = (local.folder / "zones.yaml").read_bytes()
    for rule in (_rule(points=[]), _rule(timezone="Not/AZone"),
                 _rule(dwell_seconds=-1), _rule(entry_alert=False, dwell_seconds=None),
                 _rule(schedule={"mode": "scheduled", "days": [], "start": "22:00", "end": "06:00"})):
        with pytest.raises(ValueError):
            settings.save_restricted_zone("cam04", rule)
        assert (local.folder / "zones.yaml").read_bytes() == before
    name = settings.save_restricted_zone("cam04", _rule())
    assert name == "cam04_restricted_1" and data.zones()[name] == _rule()
    assert state.redraw == "cam04_density_1"
    with pytest.raises(ValueError):
        settings.save_restricted_zone("cam05", _rule(), name)
    settings.save_restricted_zone("cam04", _rule(label="Loading bay", enabled=False), name)
    assert data.zones()[name]["label"] == "Loading bay" and not data.zones()[name]["enabled"]
    settings.remove_restricted_zone(name)
    assert data.zones() == CAPACITY and local.changed
    assert con.execute("SELECT * FROM alerts").fetchall() == earlier
    con.close()


def test_restricted_form_create_edit_redraw_and_remove_preserve_capacity(local, monkeypatch):
    drawn = {"points": None}
    drawing_keys = []

    def drawing(**kwargs):
        drawing_keys.append(kwargs["key"])
        return SimpleNamespace(shape=drawn["points"] if kwargs["key"].startswith("restricted_draw_") else None)

    monkeypatch.setattr(settings, "draw_area", drawing)
    app = AppTest.from_string("from src.dashboard import settings\nsettings.page()").run(timeout=10)
    assert not app.exception and data.zones() == CAPACITY
    assert [t.label for t in app.tabs] == ["Cameras and Groups", "Capacity Zones", "Restricted Zones"]
    assert next(b for b in app.button if b.label == "Save Zone").disabled
    drawn["points"] = deepcopy(SHAPE)
    app.run()

    def field(kind, name, zone="new", revision=0):
        return getattr(app, kind)(key=f"restricted_{name}_cam04_{zone}_v{revision}")

    field("text_input", "name").set_value("Staff entrance")
    field("radio", "mode").set_value("scheduled")
    field("multiselect", "days").set_value([4])
    field("time_input", "start").set_value(time(22, 0))
    field("time_input", "end").set_value(time(6, 0))
    field("number_input", "dwell").set_value(15.0)
    field("text_input", "timezone").set_value("Not/AZone")
    next(b for b in app.button if b.label == "Save Zone").click().run()
    assert not app.exception and app.error and data.zones() == CAPACITY
    field("text_input", "timezone").set_value("Asia/Riyadh")
    next(b for b in app.button if b.label == "Save Zone").click().run()
    assert not app.exception
    name = "cam04_restricted_1"
    assert data.zones()[name] == _rule()
    assert data.zones()["cam04_density_1"] == CAPACITY["cam04_density_1"]
    assert app.selectbox(key="restricted_zone").value == name

    field("text_input", "name", name, 1).set_value("Loading bay")
    field("toggle", "enabled", name, 1).set_value(False)
    next(b for b in app.button if b.label == "Save Rule").click().run()
    assert not app.exception and not data.zones()[name]["enabled"]
    assert data.zones()[name]["label"] == "Loading bay"
    local.frames["cam04"] = np.full((360, 640, 3), 120, np.uint8)
    drawn["points"] = [[40, 40], [300, 40], [250, 200]]
    app.button(key="restricted_redraw_button_v2").click().run()
    next(b for b in app.button if b.label == "Save Rule").click().run()
    assert not app.exception
    assert data.zones()[name]["reference_size"] == [640, 360]
    assert data.zones()[name]["points"] == drawn["points"]
    assert data.zones()[name]["schedule"] == _rule()["schedule"]
    assert any(k.startswith("draw_cam04_") for k in drawing_keys)
    assert any(k.startswith("restricted_draw_cam04_") for k in drawing_keys)
    app.button(key="restricted_remove_v3").click().run()
    assert not app.exception and data.zones() == CAPACITY


def test_existing_rule_can_be_disabled_without_a_camera_picture(local, monkeypatch):
    document = CAPACITY | {"cam04_restricted_1": _rule()}
    (local.folder / "zones.yaml").write_text(yaml.safe_dump({"zones": document}))
    local.frames.clear()
    monkeypatch.setattr(settings, "draw_area", lambda **_: SimpleNamespace(shape=None))
    app = AppTest.from_string("from src.dashboard import settings, data\nsettings.restricted_tab(data.site())").run(timeout=10)
    app.selectbox(key="restricted_zone").set_value("cam04_restricted_1").run()
    assert not app.exception
    app.toggle(key="restricted_enabled_cam04_cam04_restricted_1_v0").set_value(False)
    next(b for b in app.button if b.label == "Save Rule").click().run()
    assert not app.exception and not data.zones()["cam04_restricted_1"]["enabled"]
    assert data.zones()["cam04_density_1"] == CAPACITY["cam04_density_1"]
