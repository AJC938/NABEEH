"""Time-indexed recordings and capacity alerts for SENTRY observations.

The dashboard stores sampled JPEG frames only while recording is enabled. Timestamps
are UTC seconds at local decoding; sequence numbers are scoped to a connection.
"""
from __future__ import annotations

import json
import copy
import sqlite3
import threading
from collections import OrderedDict, deque
from contextlib import closing
from datetime import datetime

import cv2
import yaml

from src import config
from src.alerts.alerts import AlertManager, list_alerts
from src.features.density import Density
from src.features.occupancy import Occupancy
from src.features.restricted import RestrictedZones
from src.features.fall_alerts import FallAlerts, sanitized_fall
from src.features.view import Box
from src.pipeline import db
from src.pipeline.alert_evidence import AlertEvidence

# Keep the earliest two analyzed observations in a burst and its newest one.
# A trailing raw preview has its own slot and cannot erase a detected person.
MAX_PENDING_ANALYZED = 3


def ensure_schema(con):
    con.executescript("""
    CREATE TABLE IF NOT EXISTS live_frames (
        frame_key INTEGER PRIMARY KEY, camera TEXT NOT NULL, session TEXT NOT NULL,
        seq INTEGER NOT NULL, t REAL NOT NULL, local_day TEXT NOT NULL,
        width INTEGER NOT NULL, height INTEGER NOT NULL, boxes TEXT, jpeg BLOB NOT NULL,
        UNIQUE(camera,session,seq)
    );
    CREATE TABLE IF NOT EXISTS live_recorded_spans(
        camera TEXT NOT NULL, local_day TEXT NOT NULL, session TEXT NOT NULL,
        first REAL NOT NULL, last REAL NOT NULL, PRIMARY KEY(camera,local_day,first)
    );
    CREATE INDEX IF NOT EXISTS live_cam_t ON live_frames(camera,t);
    CREATE INDEX IF NOT EXISTS live_cam_day ON live_frames(camera,local_day,t);
    """)


def normalized_rows(rows, session):
    if rows is None:
        return None
    result = [dict(track_id=int(r["track_id"]), global_id=r.get("global_id"),
                 bbox=[float(v) for v in r["bbox"]], confidence=float(r.get("confidence", 0)),
                 session=session, segment=str(r.get("segment") or ""), state=r.get("state"))
            for r in rows]
    for source, row in zip(rows, result):
        fall = sanitized_fall(source.get("fall"), track_id=row["track_id"], segment=row["segment"])
        if fall is not None:
            row["fall"] = fall
    return result


def frame_boxes(cam, key, timestamp, rows):
    boxes = []
    for r in rows or ():
        gid = str(r["global_id"] or "")
        pid = int(gid[1:]) if gid.startswith("P") and gid[1:].isdigit() else -1
        boxes.append(Box(cam, r["track_id"], pid, "person", key, timestamp,
                         *r["bbox"], r["confidence"]))
    return boxes


class _LiveLimits:
    """The existing Density/Occupancy features consume the last real observations."""
    def __init__(self, con, *, include_restricted=True, include_falls=True, on_raised=None, fall_settings=None):
        self._evidence_callback = on_raised
        self.manager = AlertManager(con, config.load("thresholds")["alerts"], on_raised=self._raised)
        self.restricted = None
        self.include_restricted = include_restricted
        self._restricted_options = None
        self.falls = None
        self.include_falls = include_falls
        self._fall_options = copy.deepcopy(fall_settings if fall_settings is not None else
            config.load("thresholds").get("fall") or {"enabled": False})
        self.fall_error = None
        if self.include_falls:
            try:
                self.falls = FallAlerts(self.manager.con, self._fall_options, on_raised=self._raised)
            except (TypeError, ValueError, OverflowError):
                self.fall_error = "Fall alert settings are invalid; fall monitoring is unavailable."
        self.history = {}
        self.frame_number = 0
        self.now = 0.0
        self.reload()

    def reload(self):
        density, occupancy = Density(self.manager), Occupancy(self.manager)
        if self.include_restricted:
            options = config.load("thresholds").get("restricted") or {}
            options = {name: options.get(name, default) for name, default in (
                ("max_gap_seconds", 1.0), ("max_age_seconds", 1.0), ("max_states", 2048),
                ("entry_cooldown_seconds", 3.0))}
            if options != self._restricted_options:
                restricted = RestrictedZones(self.manager.con, **options, on_raised=self._raised)
            else:
                restricted = self.restricted
                restricted.reload()
            self.restricted, self._restricted_options = restricted, options
        self.density, self.occupancy = density, occupancy
        self.window = max(self.density.window_s, self.occupancy.window_s)

    def _raised(self, alert_id, event):
        if self._evidence_callback is None:
            return
        event = copy.deepcopy(event)
        details = event["details"]
        zone_name = details.get("zone", event["subject"])
        for zone in self.density.zones.get(event["camera_id"], ()):
            if zone.name == zone_name:
                details.update(zone=zone.name, zone_label=zone.label, points=zone.points.tolist())
                if zone.reference_size is not None:
                    details["reference_size"] = list(zone.reference_size)
                break
        self._evidence_callback(alert_id, event)

    @property
    def cameras(self):
        return list(self.history)

    def frames(self, camera, since):
        return {key for t, key, boxes in self.history.get(camera, ()) if since < t <= self.now}

    def boxes(self, camera, since):
        return [b for t, _, boxes in self.history.get(camera, ()) if since < t <= self.now for b in boxes]

    def observe(self, camera, timestamp, rows, *, session=None, sequence=None, width=None, height=None,
                replay=False):
        if (self.restricted is not None and session is not None and sequence is not None
                and width is not None and height is not None):
            self.restricted.observe(camera, session, sequence, timestamp, width, height, rows,
                                    now=timestamp if replay else None)
        self.frame_number += 1
        key = self.frame_number
        if timestamp > self.now + self.window and self.now:
            self.history.clear()
            self.manager.end_step(timestamp)
        self.now = max(self.now, timestamp)
        for cam, observations in list(self.history.items()):
            while observations and observations[0][0] <= self.now - self.window:
                observations.popleft()
            if not observations:
                del self.history[cam]
        if rows is not None and timestamp > self.now - self.window:
            observations = self.history.setdefault(camera, deque())
            observations.append((timestamp,key,frame_boxes(camera,key,timestamp,rows)))
        self.density.update(self.now, self)
        self.occupancy.update(self.now, self)
        self.manager.end_step(self.now)
        if self.falls is not None and not replay and session is not None and sequence is not None:
            self.falls.observe(camera, session, sequence, timestamp, rows)


def _db_path():
    return config.project_path(config.load("thresholds")["pipeline"]["db_path"])


class LiveArchive:
    """One background writer serving bounded per-camera queues in round-robin order."""
    def __init__(self, db_path=None):
        self.path = db_path or _db_path()
        self._mail = OrderedDict()
        self._condition = threading.Condition()
        self._stopped = False
        self.error = None
        self._thread = threading.Thread(target=self._run, name="sentry-archive", daemon=True)
        self._thread.start()

    def observe(self, camera_id, session, sequence, timestamp_utc, image, rows):
        observation = (str(session), int(sequence), float(timestamp_utc), image,
                       normalized_rows(rows, str(session)))
        with self._condition:
            if self._stopped:
                return
            pending = self._mail.setdefault(camera_id, deque())
            if pending:
                latest = pending[-1]
                same_frame = latest[:2] == observation[:2]
                if latest[2] > timestamp_utc or (same_frame and latest[4] is not None and rows is None):
                    return
                if latest[4] is None or same_frame:
                    pending.pop()
            if rows is not None and len(pending) >= MAX_PENDING_ANALYZED:
                pending.pop()
            pending.append(observation)
            self._condition.notify()

    def close(self):
        with self._condition:
            self._stopped = True
            self._condition.notify_all()
        self._thread.join()

    def _run(self):
        try:
            with closing(db.connect(self.path)) as con:
                con.execute("PRAGMA journal_mode=WAL")
                ensure_schema(con)
                from src.search.live_index import prepare_index
                prepare_index(con)
                evidence = AlertEvidence(con)
                limits = _LiveLimits(con, on_raised=evidence.capture)
                self.error = limits.fall_error
                settings = {}
                settings_files = [config._path(name) for name in ("cameras", "zones", "thresholds")]
                last_version = None
                latest = {}
                while True:
                    with self._condition:
                        self._condition.wait_for(lambda: self._stopped or bool(self._mail))
                        if not self._mail:
                            return
                        camera, pending = self._mail.popitem(last=False)
                        session, seq, t, image, rows = pending.popleft()
                        if pending:
                            self._mail[camera] = pending
                    try:
                        version = tuple(p.stat().st_mtime_ns for p in settings_files)
                        if version != last_version:
                            camera_error = None
                            try:
                                camera_document = config.load("cameras")
                                if not isinstance(camera_document, dict):
                                    raise ValueError
                                updated_settings = camera_document.get("cameras") or {}
                                if not isinstance(updated_settings, dict) or any(
                                        not isinstance(entry, dict) for entry in updated_settings.values()):
                                    raise ValueError
                            except (ValueError, TypeError, KeyError, yaml.YAMLError):
                                camera_error = "Changed camera settings are invalid; keeping the previous settings."
                            else:
                                # Recording OFF and camera removal must apply
                                # even when a separate alert rule was rejected.
                                settings = updated_settings
                            try:
                                limits.reload()
                            except (ValueError, TypeError, KeyError, yaml.YAMLError):
                                self.error = "Changed alert rules are invalid; keeping the previous valid rules."
                            else:
                                self.error = camera_error or limits.fall_error
                            # Retry failed validation when a file changes, not
                            # on every decoded observation of the same version.
                            last_version = version
                        previous = latest.get(camera)
                        if camera not in settings or (previous and
                            (t < previous[2] or ((session,seq) == previous[:2] and
                             (previous[3] or rows is None)))):
                            continue
                        recording = settings[camera].get("recording", False)
                        if rows is not None:
                            evidence.observe(camera, session, seq, t, image, rows)
                            limits.observe(camera, t, rows, session=session, sequence=seq,
                                           width=image.shape[1], height=image.shape[0])
                            if evidence.error and self.error is None:
                                self.error = evidence.error
                        if recording:
                            # Alert managers have already committed the event and its screenshot.
                            # An optional recording failure must not restart that alert episode.
                            try:
                                self._record(con, camera, session, seq, t, image, rows,
                                             new_span=previous is not None and not previous[4])
                            except Exception as exc:
                                con.rollback()
                                self.error = f"Recording frame failed ({type(exc).__name__})."
                                recording = False
                        con.commit()
                        latest[camera] = (session, seq, t, rows is not None, recording)
                    except Exception as exc:
                        con.rollback()
                        self.error = f"Recording or alert processing failed ({type(exc).__name__})."
                        limits = _LiveLimits(con, on_raised=evidence.capture, fall_settings=limits._fall_options)
        except Exception as exc:
            self.error = f"Archive worker unavailable ({type(exc).__name__})."

    def _record(self, con, cam, session, seq, t, image, rows, new_span=False):
        from src.search.live_index import index_live_frame
        exists = con.execute("SELECT frame_key,boxes FROM live_frames WHERE camera=? AND session=? AND seq=?",
                             (cam, session, seq)).fetchone()
        encoded = json.dumps(rows) if rows is not None else None
        if exists:
            key, prior = exists
            if prior is not None or rows is None:
                return
            con.execute("UPDATE live_frames SET boxes=? WHERE frame_key=?", (encoded, key))
        else:
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise ValueError("Could not encode recording frame")
            day = datetime.fromtimestamp(t).date().isoformat()
            last = con.execute("""SELECT first,last,session FROM live_recorded_spans
                                  WHERE camera=? AND local_day=? ORDER BY first DESC LIMIT 1""",
                               (cam, day)).fetchone()
            if not new_span and last and last[2] == session and 0 <= t - last[1] <= 1.0:
                con.execute("UPDATE live_recorded_spans SET last=? WHERE camera=? AND local_day=? AND first=?",
                            (t, cam, day, last[0]))
            else:
                con.execute("INSERT OR IGNORE INTO live_recorded_spans VALUES (?,?,?,?,?)",
                            (cam, day, session, t, t))
            key = con.execute("""INSERT INTO live_frames
                (camera,session,seq,t,local_day,width,height,boxes,jpeg) VALUES (?,?,?,?,?,?,?,?,?)""",
                (cam, session, seq, t, day, image.shape[1],
                 image.shape[0], encoded, jpeg.tobytes())).lastrowid
        if rows:
            index_live_frame(con, cam, key, t, image, rows)


def recheck_recorded_limits():
    """Recompute recorded capacity episodes and add newly discovered ones.

    Replay uses a temporary alert database so a live decision or live episode cannot
    be overwritten. The brief merge excludes existing overlapping episodes.
    """
    with closing(db.connect(_db_path())) as con, closing(sqlite3.connect(":memory:")) as replay:
        ensure_schema(con)
        db.prepare(replay)
        # This existing action rechecks capacity limits only. Reconstructing a
        # restricted visit from a partial recording could invent an entry time.
        limits = _LiveLimits(replay, include_restricted=False, include_falls=False)
        cameras = set(config.load("cameras").get("cameras") or {})
        for camera, key, t, boxes, session, seq, width, height in con.execute(
                "SELECT camera,frame_key,t,boxes,session,seq,width,height FROM live_frames "
                "WHERE boxes IS NOT NULL ORDER BY t,frame_key"):
            if camera in cameras:
                limits.observe(camera, t, json.loads(boxes), session=session, sequence=seq,
                               width=width, height=height, replay=True)
        candidates = list_alerts(replay)
        with con:
            con.execute("BEGIN IMMEDIATE")
            for a in candidates:
                values = tuple(a[k] for k in ("feature","camera_id","subject","severity","t_start","t_raised","t_end"))
                con.execute("""INSERT INTO alerts(feature,camera_id,subject,severity,t_start,t_raised,t_end,details)
                    SELECT ?,?,?,?,?,?,?,? WHERE NOT EXISTS (SELECT 1 FROM alerts
                    WHERE feature=? AND camera_id=? AND subject=? AND t_start<=? AND t_end>=?)""",
                    (*values, json.dumps(a["details"]), *values[:3], a["t_end"], a["t_start"]))
        return candidates
