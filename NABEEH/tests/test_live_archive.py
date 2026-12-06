"""Round trip real observation pixels, UTC seeks, limits, decisions and settings changes."""
from contextlib import closing
from datetime import datetime, timedelta
import sqlite3
import threading
import time

import numpy as np

from src import config
from src.alerts import alerts
from src.dashboard import recordings
from src.features.view import View
from src.pipeline import db, live_archive
from src.pipeline.alert_evidence import read_snapshot


def _wait(function, seconds=4):
    until = time.monotonic()+seconds
    while time.monotonic() < until:
        if function():
            return
        time.sleep(0.01)
    assert function()


def test_archive_playback_alert_decisions_and_recording_switch(tmp_path, monkeypatch):
    path = tmp_path / "test.sqlite3"
    site = {"cameras":{"cam04":{"area":"Hall","recording":True,"max_people":1},
                       "cam05":{"area":"Hall","recording":False}},
            "groups":{"Hall":{"max_people":1}}}
    zones = {"zones":{"cam04_density_1":{"max_people":1,"points":[[0,0],[140,0],[140,140],[0,140]]}}}
    original = config.load
    def load(name):
        if name == "cameras":
            return site
        if name == "zones":
            return zones
        return original(name)
    monkeypatch.setattr(config,"load",load)
    monkeypatch.setattr(live_archive,"_db_path",lambda:path)
    with closing(db.connect(path)) as con:
        live_archive.ensure_schema(con)
        image = np.full((144,144,3), 96, np.uint8)
        rows = [dict(track_id=9,global_id="P012",bbox=[4,2,44,132],confidence=.95),
                dict(track_id=12,global_id=None,bbox=[53,2,94,133],confidence=.95)]
        yesterday = datetime.now().replace(hour=12,minute=0,second=0,microsecond=0)-timedelta(days=1)
        ts = yesterday.timestamp()
        worker = live_archive.LiveArchive(path)
        def send(sequence, t, value=96):
            worker.observe("cam04", "session_A", sequence, t, np.full_like(image,value), rows)
            _wait(lambda: con.execute("SELECT 1 FROM live_frames WHERE camera='cam04' AND seq=?",
                                       (sequence,)).fetchone() is not None)
        try:
            for i in range(8):
                send(i, ts+.5*i)
            worker.observe("cam05","session_B",0,ts+3.6,image,rows)
            send(8, ts+7, 149)
            send(9, ts+86400, 25)
            assert worker.error is None
            assert recordings.recorded_days(con,"cam04")==[yesterday.date(),yesterday.date()+timedelta(days=1)]
            assert recordings.recorded_days(con,"cam05")==[]
            clock = recordings.ArchiveClock(con,"cam04",yesterday.date())
            assert clock.start == ts and clock.end == ts+7
            assert clock.frame_at(ts+5) is None
            assert clock.frame_at(ts-1) is None and clock.frame_at(ts+8) is None
            key = clock.frame_at(ts+.55)
            assert clock.time_of(key)==ts+.5
            view = View(con,{"cam04":clock},ts+.5)
            assert [b.person_id for b in view.current("cam04")] == [12,-1]
            assert np.array_equal(recordings.frame_image(con,"cam04",key),image)
            assert recordings.frame_image(con,"cam05",key) is None
            assert recordings.frame_image(con,"cam04",clock.frame_at(ts+7)).mean()==149
            conditions = {(a['feature'], a['subject']) for a in alerts.list_alerts(con)}
            assert {('occupancy','group:Hall'),('occupancy','cam04'),('density','cam04_density_1')}<=conditions
            first = alerts.list_alerts(con)[0]
            alerts.set_decision(con,first["alert_id"],"confirmed")
            before = len(alerts.list_alerts(con))
            assert live_archive.recheck_recorded_limits()
            assert len(alerts.list_alerts(con)) == before
            assert alerts.list_alerts(con)[0]["decision"] == "confirmed"
            assert con.execute("SELECT kind,decision FROM operator_decision_history").fetchall()==[("alert","confirmed")]
            site["cameras"]["cam04"]["recording"]=False
            time.sleep(.55)
            worker.observe("cam04","session_A",10,ts+86403,image,rows)
        finally:
            worker.close()
        assert worker.error is None
        assert con.execute("SELECT COUNT(*) FROM live_frames WHERE seq=10").fetchone()==(0,)
        assert con.execute("SELECT COUNT(*) FROM recorded_search_samples").fetchone()==(1,)
    with closing(db.connect(path)) as restored:
        assert alerts.count_decided(restored,None,None)==1
        alerts.clear_alerts(restored,None,None)
        assert alerts.count_decided(restored,None,None)==1


def test_brief_intrusion_survives_busy_recorder_and_newer_previews(tmp_path, monkeypatch):
    path = tmp_path / "busy.sqlite3"
    original_load = config.load
    documents = {
        "cameras": {"cameras": {"cam04": {"recording": True}}},
        "zones": {"zones": {"cam04_restricted_1": {
            "label": "Gate", "points": [[0, 0], [50, 0], [50, 100], [0, 100]],
            "reference_size": [100, 100], "entry_alert": True, "dwell_seconds": 5,
            "schedule": {"mode": "always"},
        }}},
    }
    monkeypatch.setattr(config, "load", lambda name: documents[name] if name in documents else original_load(name))
    entered_recorder = {seq: threading.Event() for seq in (1, 3)}
    release_recorder = {seq: threading.Event() for seq in (1, 3)}
    original_record = live_archive.LiveArchive._record

    def slow_record(self, con, cam, session, seq, *args, **kwargs):
        if seq in entered_recorder:
            entered_recorder[seq].set()
            assert release_recorder[seq].wait(5)
        return original_record(self, con, cam, session, seq, *args, **kwargs)

    monkeypatch.setattr(live_archive.LiveArchive, "_record", slow_record)
    active = live_archive.LiveArchive(path)
    person = {"track_id": 9, "segment": "new", "state": "IDENTIFYING", "global_id": None,
              "confidence": 0.9, "bbox": [10, 10, 40, 75]}

    def submit(seq, rows):
        active.observe("cam04", "camera-session", seq, time.time(), np.full((100, 100, 3), seq, np.uint8), rows)

    try:
        submit(1, None)
        assert entered_recorder[1].wait(5)
        submit(2, [])        # No person on this analyzed frame.
        submit(3, [person])  # Only one analyzed frame contains the person.
        submit(3, None)      # The raw version of the same frame cannot replace it.
        submit(4, None)
        for seq in range(5, 13):
            submit(seq, [])
        submit(13, None)
        submit(14, None)
        release_recorder[1].set()
        assert entered_recorder[3].wait(5)
        with closing(db.connect(path)) as con:
            event, = alerts.list_alerts(con)
            assert event["feature"] == "restricted_entry"
            assert event["t_raised"] == event["t_start"]
            assert event["details"]["global_id"] is None
            evidence = read_snapshot(con, event["alert_id"])
            assert evidence["sequence"] == 3 and evidence["rows"][0]["track_id"] == 9
            assert con.execute("SELECT 1 FROM live_frames WHERE seq=3").fetchone() is None
    finally:
        for gate in release_recorder.values():
            gate.set()
        active.close()
    assert active.error is None
    with closing(db.connect(path)) as con:
        assert con.execute("SELECT seq FROM live_frames ORDER BY seq").fetchall() == [(1,), (2,), (3,), (12,), (14,)]
        assert len(alerts.list_alerts(con)) == 1
