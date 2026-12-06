"""Deterministic restricted-zone rules, live delivery and persistent decisions."""
from copy import deepcopy
from datetime import datetime
import sqlite3
import time
import threading
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from src import config
from src.alerts.alerts import list_alerts, set_decision
from src.features.restricted import RestrictedZones, parse_restricted_zone
from src.features import zones
from src.pipeline import db, live_archive


NAME = "cam04_restricted_1"


def rule(**changes):
    value = dict(label="Staff only", points=[[0, 0], [100, 0], [100, 100], [0, 100]],
        reference_size=[100, 100], enabled=True, timezone="Asia/Riyadh",
        schedule={"mode": "always"}, entry_alert=True, dwell_seconds=2)
    value.update(changes)
    return value


def person(track=1, *, segment="one", gid=None, state="IDENTIFYING", box=(20, 10, 40, 80)):
    return dict(track_id=track, segment=segment, global_id=gid, state=state, bbox=box, confidence=.95)


def make(document=None, **kwargs):
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    monitor = RestrictedZones(con, document or {"zones": {NAME: rule()}}, **kwargs)
    return con, monitor


def send(monitor, t, rows=None, *, camera="cam04", session="session", seq=None, now=None, size=(100, 100)):
    monitor.observe(camera, session, int(t * 1000) if seq is None else seq, t, *size,
                    [person()] if rows is None else rows, now=t if now is None else now)


def stamp(text, timezone="Asia/Riyadh", fold=0):
    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo(timezone), fold=fold).timestamp()


def test_schedule_boundaries_and_overnight_weekday_anchor():
    zone = parse_restricted_zone(NAME, rule(schedule={"mode": "scheduled", "days": [2], "start": "22:00", "end": "06:00"}))
    assert not zone.active(stamp("2026-11-18T21:59:59"))
    assert zone.active(stamp("2026-11-18T22:00:00"))
    assert zone.active(stamp("2026-11-19T05:59:59"))
    assert not zone.active(stamp("2026-11-19T06:00:00"))
    assert not zone.active(stamp("2026-11-19T22:00:00"))
    assert zone.active(stamp("2026-11-18T19:00:00", "UTC"))


def test_daytime_timezone_and_dst_fold():
    zone = parse_restricted_zone(NAME, rule(timezone="America/New_York",
        schedule={"mode": "scheduled", "days": [6], "start": "01:00", "end": "02:00"}))
    assert zone.active(stamp("2026-11-01T01:30", "America/New_York", fold=0))
    assert zone.active(stamp("2026-11-01T01:30", "America/New_York", fold=1))
    assert not zone.active(stamp("2026-11-01T02:00", "America/New_York"))
    assert not parse_restricted_zone(NAME, rule(enabled=False)).active(100)


@pytest.mark.parametrize("changes", [
    {"reference_size": [0, 100]}, {"reference_size": [True, 100]},
    {"points": [[0, 0], [1, 1], [2, 2]]}, {"points": [[0, 0], [1000, 0], [2, 2]]},
    {"timezone": "Missing/Timezone"}, {"dwell_seconds": 0}, {"dwell_seconds": float("nan")},
    {"entry_alert": False, "dwell_seconds": None},
    {"schedule": {"mode": "scheduled", "days": [0], "start": "22:00", "end": "22:00"}},
    {"schedule": {"mode": "scheduled", "days": [], "start": "22:00", "end": "06:00"}},
    {"schedule": {"mode": "scheduled", "days": [7], "start": "22:00", "end": "06:00"}},
    {"schedule": {"mode": "scheduled", "days": [0], "start": "24:00", "end": "06:00"}},
])
def test_invalid_rule_rejected(changes):
    with pytest.raises(ValueError):
        parse_restricted_zone(NAME, rule(**changes))


def test_scaled_polygon_border_and_cached_overlay_api(monkeypatch):
    document = {"zones": {NAME: rule(points=[[10, 10], [80, 10], [80, 80], [10, 80]])}}
    original = config.load
    monkeypatch.setattr(config, "load", lambda name: document if name == "zones" else original(name))
    zone = zones.load_zones("restricted")["cam04"][0]
    assert zone.reference_size == (100, 100) and zone.restriction.active(100)
    assert np.array_equal(zone.scaled_points(200, 200), [[20, 20], [160, 20], [160, 160], [20, 160]])
    assert zone.restriction.contains(160, 160, 200, 200)
    assert not zone.restriction.contains(161, 160, 200, 200)


def test_two_unidentified_people_get_distinct_entry_and_dwell_alerts():
    con, monitor = make()
    people = [person(1), person(2)]
    for t in (0., .5, 1., 1.5, 2.):
        send(monitor, t, people)
    alerts = list_alerts(con)
    assert len(alerts) == 4
    assert {a["details"]["local_track"] for a in alerts} == {1, 2}
    assert all(len({a["subject"] for a in alerts if a["feature"] == feature}) == 2
               for feature in ("restricted_entry", "restricted_dwell"))
    assert all(a["details"]["global_id"] is None and "person" not in a["details"] for a in alerts)
    assert all(a["details"]["entered_at"] == 0 for a in alerts)
    assert {a["t_raised"] for a in alerts if a["feature"] == "restricted_dwell"} == {2}


@pytest.mark.parametrize(("box", "inside"), [
    ((10, 10, 50, 50), True),       # first visible corner clips the zone, feet are outside
    ((0, 48, 90, 52), True),        # crosses the zone with no rectangle or polygon corner inside the other
    ((10, 10, 90, 90), True),       # whole zone inside the person box
    ((45, 45, 55, 55), True),       # whole person box inside the zone
    ((20, 20, 40, 40), True),       # touches the polygon at a single corner
    ((10, 10, 39.9, 39.9), False),
])
def test_intrusion_uses_entire_box_on_first_observation_at_scaled_resolution(box, inside):
    zone = rule(points=[[20, 20], [30, 20], [30, 30], [20, 30]], dwell_seconds=None)
    con, monitor = make({"zones": {NAME: zone}})
    for t in (10., 10.2):
        send(monitor, t, [person(gid=None, box=box)], size=(200, 200))
    alerts = list_alerts(con)
    if not inside:
        assert alerts == []
        return
    assert len(alerts) == 1
    assert (alerts[0]["feature"], alerts[0]["t_raised"]) == ("restricted_entry", 10.)
    assert alerts[0]["details"]["trigger"] == "box_overlap"
    assert alerts[0]["details"]["global_id"] is None


def test_concave_zone_does_not_alert_in_its_empty_notch():
    zone = rule(points=[[10, 10], [80, 10], [80, 80], [60, 80], [60, 30], [30, 30], [30, 80], [10, 80]])
    con, monitor = make({"zones": {NAME: zone}})
    send(monitor, 10, [person(box=(40, 40, 50, 70))])
    assert list_alerts(con) == []
    send(monitor, 10.1, [person(box=(29, 40, 50, 70))])
    assert [a["t_raised"] for a in list_alerts(con)] == [10.1]


def test_edge_intrusion_does_not_start_or_extend_the_foot_based_stay_timer():
    zone = rule(points=[[40, 30], [70, 30], [70, 80], [40, 80]], dwell_seconds=1)
    con, monitor = make({"zones": {NAME: zone}})
    edge, standing = person(box=(10, 10, 41, 65)), person(box=(38, 10, 62, 65))
    for t, row in ((10, edge), (10.5, standing), (11, edge), (11.5, standing), (12, standing)):
        send(monitor, t, [row])
    assert [(a["feature"], a["t_raised"]) for a in list_alerts(con)] == [("restricted_entry", 10)]
    send(monitor, 12.5, [standing])
    dwell = list_alerts(con)[1]
    assert (dwell["feature"], dwell["t_raised"], dwell["details"]["entered_at"]) == ("restricted_dwell", 12.5, 11.5)


def test_identity_confirmation_does_not_restart_local_dwell_or_invent_a_number():
    con, monitor = make()
    send(monitor, 0, [person(gid="P999", state="OCCLUDED")])
    assert list_alerts(con)[0]["details"]["global_id"] is None
    for t in (.5, 1., 1.5, 2.):
        send(monitor, t, [person(gid="P012", state="MATCHED")])
    assert len(list_alerts(con)) == 2
    assert all(a["details"]["global_id"] == "P012" and a["details"]["entered_at"] == 0 for a in list_alerts(con))


def test_brief_missed_detection_coalesces_entry_but_restarts_dwell():
    con, monitor = make()
    for t in (0., .5, 1.):
        send(monitor, t)
    send(monitor, 1.1, [])
    for t in (1.2, 1.7, 2.2, 2.7):
        send(monitor, t)
    alerts = list_alerts(con)
    assert len(alerts) == 1 and alerts[0]["feature"] == "restricted_entry"
    assert alerts[0]["details"]["entered_at"] == 0
    assert alerts[0]["details"]["continuous_since"] == 1.2
    send(monitor, 3.2)
    assert len(list_alerts(con)) == 2
    assert list_alerts(con)[1]["details"]["entered_at"] == 1.2


def test_entry_after_cooldown_segment_change_session_or_rule_edit_is_distinct():
    con, monitor = make()
    send(monitor, 0)
    for t in (.5, 1., 1.5, 2., 2.5, 3., 3.5):
        send(monitor, t, [])
    send(monitor, 4)
    send(monitor, 4.1, [person(segment="two")])
    send(monitor, 4.2, [person(segment="two")], session="new")
    changed = rule(label="Edited rule", points=[[0, 0], [90, 0], [90, 100], [0, 100]])
    monitor.reload({"zones": {NAME: changed}})
    send(monitor, 4.3, [person(segment="two")], session="new")
    alerts = list_alerts(con)
    assert len(alerts) == 5
    assert alerts[0]["details"]["zone_label"] == "Staff only"
    assert alerts[-1]["details"]["zone_label"] == "Edited rule"
    assert alerts[0]["details"]["points"] == rule()["points"]


@pytest.mark.parametrize("interruption", ["exit", "missing", "session", "segment", "gap"])
def test_observed_exit_missing_track_session_segment_and_gap_restart_dwell(interruption):
    con, monitor = make({"zones": {NAME: rule(entry_alert=False)}})
    send(monitor, 0)
    send(monitor, .5)
    if interruption == "exit":
        send(monitor, .8, [person(box=(150, 10, 170, 80))])
    elif interruption == "missing":
        send(monitor, .8, [])
    start = 2. if interruption == "gap" else 1.
    session = "new" if interruption == "session" else "session"
    segment = "new" if interruption == "segment" else "one"
    for t in (start, start+.5, start+1., start+1.5):
        send(monitor, t, [person(segment=segment)], session=session)
    assert list_alerts(con) == []
    send(monitor, start+2., [person(segment=segment)], session=session)
    assert list_alerts(con)[0]["details"]["entered_at"] == start


def test_future_stale_duplicate_and_out_of_order_observations_do_not_accumulate():
    con, monitor = make({"zones": {NAME: rule(entry_alert=False)}})
    send(monitor, 10)
    send(monitor, 100, now=10)
    send(monitor, 9, [], now=10)
    send(monitor, 10.2, [], seq=10000)
    send(monitor, 10.5)
    send(monitor, 11, now=20)  # old queued picture
    send(monitor, 11.5)
    assert list_alerts(con) == []
    send(monitor, 12)
    assert len(list_alerts(con)) == 1
    assert list_alerts(con)[0]["details"]["entered_at"] == 10


def test_camera_interleaving_does_not_reset_another_cameras_timer():
    con, monitor = make({"zones": {NAME: rule(entry_alert=False), "cam05_restricted_1": rule(entry_alert=False)}})
    for t in (0., .5, 1., 1.5, 2.):
        send(monitor, t)
        send(monitor, t+.1, camera="cam05")
    alerts = list_alerts(con)
    assert {a["camera_id"] for a in alerts} == {"cam04", "cam05"}
    assert [a["details"]["entered_at"] for a in alerts] == [0., .1]


def test_reload_is_atomic_and_only_changed_zone_loses_timer():
    document = {"zones": {NAME: rule(entry_alert=False), "cam04_restricted_2": rule(entry_alert=False)}}
    con, monitor = make(document)
    send(monitor, 0)
    send(monitor, .5)
    bad = deepcopy(document)
    bad["zones"][NAME]["dwell_seconds"] = -1
    with pytest.raises(ValueError):
        monitor.reload(bad)
    assert len(monitor._states) == 2
    changed = deepcopy(document)
    changed["zones"]["cam04_restricted_2"]["label"] = "Changed"
    monitor.reload(changed)
    for t in (1., 1.5, 2.):
        send(monitor, t)
    assert [a["details"]["zone"] for a in list_alerts(con)] == [NAME]
    for t in (2.5, 3.):
        send(monitor, t)
    assert {a["details"]["entered_at"] for a in list_alerts(con)} == {0, 1}
    monitor.reload({"zones": {}})
    assert not monitor._states


def test_schedule_applies_to_both_rules_and_never_counts_inactive_time():
    start = stamp("2026-11-19T10:00:00")
    con, monitor = make({"zones": {NAME: rule(schedule={"mode": "scheduled", "days": [3], "start": "10:00", "end": "10:01"})}})
    send(monitor, start-.5)
    assert list_alerts(con) == []
    for offset in (0., .5, 1., 1.5, 2.):
        send(monitor, start+offset)
    assert len(list_alerts(con)) == 2
    assert all(a["details"]["entered_at"] == start for a in list_alerts(con))
    send(monitor, start+60)
    assert not monitor._states


def test_state_is_bounded_and_alert_geometry_snapshot_and_decisions_survive():
    con, monitor = make(max_states=2)
    send(monitor, 0, [person(i) for i in range(8)])
    assert len(monitor._states) == 2 and len(list_alerts(con)) == 2
    first = list_alerts(con)[0]
    set_decision(con, first["alert_id"], "rejected")
    send(monitor, .5, [person(i) for i in range(8)])
    monitor.reload({"zones": {}})
    kept = list_alerts(con)[0]
    assert kept["decision"] == "rejected" and kept["details"]["points"] == rule()["points"]
    assert kept["details"]["reference_size"] == [100, 100]
    assert con.execute("SELECT decision FROM operator_decision_history").fetchall() == [("rejected",)]


def test_live_archive_alerts_while_recording_disabled(tmp_path, monkeypatch):
    document = {"zones": {NAME: rule()}}
    original = config.load
    def load(name):
        if name == "zones":
            return document
        if name == "cameras":
            return {"cameras": {"cam04": {"recording": False}}}
        return original(name)
    monkeypatch.setattr(config, "load", load)
    path = tmp_path / "archive.sqlite"
    worker = live_archive.LiveArchive(path)
    try:
        worker.observe("cam04", "session", 1, time.time(), np.zeros((200, 200, 3), np.uint8),
                       [person(box=(120, 20, 160, 160))])
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            if path.exists():
                with sqlite3.connect(path) as con:
                    try:
                        if con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]:
                            break
                    except sqlite3.OperationalError:
                        pass
            time.sleep(.01)
        assert worker.error is None
        with sqlite3.connect(path) as con:
            assert len(list_alerts(con)) == 1
            assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (0,)
    finally:
        worker.close()


def test_capacity_recheck_preserves_restricted_alerts_from_a_partially_recorded_visit(tmp_path, monkeypatch):
    document = {"zones": {NAME: rule()}}
    original = config.load
    monkeypatch.setattr(config, "load", lambda name: document if name == "zones" else
        {"cameras": {"cam04": {"recording": False}}} if name == "cameras" else original(name))
    path = tmp_path / "archive.sqlite"
    monkeypatch.setattr(live_archive, "_db_path", lambda: path)
    con = db.connect(path)
    live_archive.ensure_schema(con)
    monitor = RestrictedZones(con, document)
    for t in (100., 100.5, 101., 101.5, 102.):
        send(monitor, t, session="old")
    assert len(list_alerts(con)) == 2
    first = list_alerts(con)[0]
    set_decision(con, first["alert_id"], "confirmed")
    import json
    for seq, t in enumerate((101., 101.5, 102.)):
        con.execute("INSERT INTO live_frames(camera,session,seq,t,local_day,width,height,boxes,jpeg) VALUES(?,?,?,?,?,?,?,?,?)",
            ("cam04", "old", seq, t, "1970-01-01", 100, 100, json.dumps([person()]), b"fixture"))
    con.commit()
    live_archive.recheck_recorded_limits()
    assert len(list_alerts(con)) == 2 and list_alerts(con)[0]["decision"] == "confirmed"
    assert con.execute("SELECT decision FROM operator_decision_history").fetchall() == [("confirmed",)]
    con.close()


def test_live_limits_read_central_thresholds_and_keep_valid_rules_on_bad_reload(monkeypatch):
    document = {"zones": {NAME: rule(entry_alert=False)}}
    original = config.load
    def load(name):
        if name == "zones":
            return document
        values = original(name)
        if name == "thresholds":
            values["restricted"] = {"max_gap_seconds": .75, "max_age_seconds": .8, "max_states": 17}
        return values
    monkeypatch.setattr(config, "load", load)
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    limits = live_archive._LiveLimits(con)
    monitor = limits.restricted
    assert (monitor.max_gap, monitor.max_age, monitor.max_states) == (.75, .8, 17)
    send(monitor, 0)
    send(monitor, .5)
    document["zones"][NAME]["dwell_seconds"] = -1
    with pytest.raises(ValueError):
        limits.reload()
    assert limits.restricted is monitor and len(monitor._states) == 1
    assert monitor.rules[NAME].dwell_seconds == 2


@pytest.mark.parametrize("bad_syntax", [False, True])
def test_recording_off_applies_when_changed_alert_rule_is_invalid(tmp_path, monkeypatch, bad_syntax):
    import yaml
    directory = tmp_path / "config"
    directory.mkdir()
    for name, values in (("thresholds", config.load("thresholds")),
        ("cameras", {"cameras": {"cam04": {"recording": True}}}),
        ("zones", {"zones": {NAME: rule()}})):
        (directory / f"{name}.yaml").write_text(yaml.safe_dump(values))
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    monkeypatch.setattr(config, "CONFIG_DIR", directory)
    observed = threading.Event()
    engines, reloads = [], []
    original = live_archive._LiveLimits
    class WatchedLimits(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            engines.append(self)
        def reload(self):
            reloads.append(True)
            return super().reload()
        def observe(self, *args, **kwargs):
            super().observe(*args, **kwargs)
            observed.set()
    monkeypatch.setattr(live_archive, "_LiveLimits", WatchedLimits)
    path = tmp_path / "live.sqlite"
    worker = live_archive.LiveArchive(path)
    try:
        def submit(sequence):
            observed.clear()
            worker.observe("cam04", "session", sequence, time.time(), np.zeros((100, 100, 3), np.uint8), [person()])
            assert observed.wait(2)
        submit(1)
        before = engines[0].restricted
        entered = next(iter(before._states.values())).entered
        with sqlite3.connect(path) as con:
            # A live intrusion is now published before this frame is recorded.
            deadline = time.monotonic() + 2
            while not con.execute("SELECT 1 FROM live_frames WHERE seq=1").fetchone() and time.monotonic() < deadline:
                time.sleep(.01)
            assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (1,)
        (directory / "zones.yaml").write_text("zones: [invalid" if bad_syntax else
            yaml.safe_dump({"zones": {NAME: rule(dwell_seconds=-1)}}))
        (directory / "cameras.yaml").write_text(yaml.safe_dump({"cameras": {"cam04": {"recording": False}}}))
        submit(2)
        assert "previous valid rules" in worker.error
        attempts = len(reloads)
        submit(3)
        assert len(reloads) == attempts  # no per-frame retries of the same invalid version
        assert len(engines) == 1 and engines[0].restricted is before
        assert next(iter(before._states.values())).entered == entered
        with sqlite3.connect(path) as con:
            assert con.execute("SELECT COUNT(*) FROM live_frames").fetchone() == (1,)
            assert len(list_alerts(con)) == 1
            assert list_alerts(con)[0]["details"]["zone_label"] == "Staff only"
    finally:
        worker.close()
