"""Immutable alert screenshots from bounded, matching source observations.

The archive worker owns this helper. JPEG encoding occurs at most once per
source frame and only when an alert is first raised, independently of recording.
"""
from collections import OrderedDict
from dataclasses import dataclass
import copy
import json
import math

import cv2
import numpy as np


def ensure_schema(con):
    con.execute("""CREATE TABLE IF NOT EXISTS alert_snapshots (
        alert_id INTEGER PRIMARY KEY, camera TEXT NOT NULL, captured_at REAL NOT NULL,
        session TEXT NOT NULL, sequence INTEGER NOT NULL, width INTEGER NOT NULL,
        height INTEGER NOT NULL, jpeg BLOB NOT NULL, rows TEXT NOT NULL,
        feature TEXT NOT NULL, raised_at REAL NOT NULL, details TEXT NOT NULL
    )""")


def read_snapshot(con, alert_id):
    """Return frozen pixels/metadata, or None for an event without saved evidence."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='alert_snapshots'").fetchone():
        return None
    row = con.execute("""SELECT alert_id,camera,captured_at,session,sequence,width,height,jpeg,
                         rows,feature,raised_at,details FROM alert_snapshots WHERE alert_id=?""", (alert_id,)).fetchone()
    if row is None:
        return None
    result = dict(zip(("alert_id", "camera_id", "captured_at", "session", "sequence", "width", "height",
                       "jpeg", "rows", "feature", "raised_at", "details"), row))
    result["rows"], result["details"] = json.loads(result["rows"]), json.loads(result["details"])
    return result


@dataclass
class _Source:
    session: str
    sequence: int
    captured_at: float
    image: np.ndarray
    rows: str
    jpeg: bytes | None = None


class AlertEvidence:
    def __init__(self, con, *, max_sources=32, max_age_seconds=1.0):
        self.con = con
        self.max_sources, self.max_age = int(max_sources), float(max_age_seconds)
        if self.max_sources <= 0 or not math.isfinite(self.max_age) or self.max_age < 0:
            raise ValueError("Screenshot cache limits must be positive.")
        self.sources = OrderedDict()
        self.error = None
        ensure_schema(con)

    def observe(self, camera, session, sequence, captured_at, image, rows):
        if rows is None or not math.isfinite(captured_at):
            return
        previous = self.sources.get(camera)
        if previous is not None and (captured_at < previous.captured_at or
                (session == previous.session and sequence <= previous.sequence)):
            return
        pixels = np.asarray(image)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3 or not pixels.size:
            self.sources.pop(camera, None)
            return
        # The live capture already owns immutable bytes; generic mutable
        # callers need one background copy before this frame can be retained.
        if pixels.flags.writeable:
            pixels = pixels.copy()
            pixels.setflags(write=False)
        try:
            frozen_rows = json.dumps(list(rows[:512]), allow_nan=False)
        except (ValueError, TypeError):
            self.error = "An alert screenshot's source metadata was unavailable."
            self.sources.pop(camera, None)
            return
        self.sources[camera] = _Source(str(session), int(sequence), float(captured_at), pixels, frozen_rows)
        self.sources.move_to_end(camera)
        while len(self.sources) > self.max_sources:
            self.sources.popitem(last=False)

    def capture(self, alert_id, event):
        """New-alert callback. Never substitute future/other-camera pixels."""
        source = self.sources.get(event["camera_id"])
        raised = float(event["t_raised"])
        if source is None or not math.isfinite(raised) or not 0 <= raised - source.captured_at <= self.max_age:
            return
        try:
            if self.con.execute("SELECT 1 FROM alert_snapshots WHERE alert_id=?", (alert_id,)).fetchone():
                return
            if source.jpeg is None:
                ok, encoded = cv2.imencode(".jpg", source.image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise ValueError("JPEG unavailable")
                source.jpeg = encoded.tobytes()
            details = copy.deepcopy(event.get("details") or {})
            if "points" in details and "reference_size" not in details:
                details["reference_size"] = [source.image.shape[1], source.image.shape[0]]
            packed = json.dumps(details, allow_nan=False)
            # Limit any storage error to evidence; preserve the alert INSERT
            # that happened before this callback in the same transaction.
            self.con.execute("SAVEPOINT alert_screenshot")
            try:
                self.con.execute("""INSERT OR IGNORE INTO alert_snapshots
                    (alert_id,camera,captured_at,session,sequence,width,height,jpeg,rows,feature,raised_at,details)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", (alert_id, event["camera_id"], source.captured_at,
                    source.session, source.sequence, source.image.shape[1], source.image.shape[0], source.jpeg,
                    source.rows, event["feature"], raised, packed))
            except Exception:
                self.con.execute("ROLLBACK TO alert_screenshot")
                raise
            finally:
                self.con.execute("RELEASE alert_screenshot")
        except Exception:
            self.error = "An alert was raised, but its screenshot could not be saved."
