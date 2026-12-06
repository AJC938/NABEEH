"""Persist live fall and sustained person-down episodes independently of recording."""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math
import re
import time

from src.alerts.alerts import AlertManager


EVIDENCE_FIELDS = frozenset(("torso_angle_degrees", "shoulder_drop_ratio", "drop_speed_ratio",
    "body_height_ratio", "box_height_ratio", "lower_body_vertical_ratio", "horizontal_span_ratio",
    "supported_seconds", "leg_angle_degrees", "body_aspect", "box_aspect", "lower_body_ratio",
    "body_span_pixels"))
EVENT_LABELS = {"fall": "Possible fall", "person_down": "Person down"}


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def sanitized_fall(value, *, track_id, segment):
    """Copy only finite, bounded event metadata; never retain pose coordinates."""
    if not isinstance(value, dict) or value.get("state") not in {"suspected", "confirmed"}:
        return None
    kind = value.get("kind", "fall")
    if not isinstance(kind, str) or kind not in EVENT_LABELS:
        return None
    episode = value.get("episode_id")
    if not isinstance(episode, str) or not 1 <= len(episode) <= 128:
        return None
    onset, confirmed, observed = (value.get(key) for key in ("onset_at", "confirmed_at", "observed_at"))
    if not all(_number(v) for v in (onset, observed)) or onset > observed:
        return None
    if value["state"] == "confirmed":
        if not _number(confirmed) or not onset <= confirmed <= observed:
            return None
    elif confirmed is not None:
        return None
    result = {"kind": kind, "state": value["state"], "episode_id": episode, "onset_at": float(onset),
              "confirmed_at": float(confirmed) if confirmed is not None else None,
              "observed_at": float(observed)}
    def evidence(source):
        return {key: float(item) for key, item in (source or {}).items()
                if key in EVIDENCE_FIELDS and _number(item)} if isinstance(source, dict) else {}
    result["evidence"] = evidence(value.get("evidence"))
    if value["state"] == "confirmed":
        event = value.get("event")
        if not isinstance(event, dict) or event.get("track_id") != track_id or str(event.get("segment") or "") != segment:
            return None
        if event.get("kind", kind) != kind:
            return None
        box = event.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(_number(v) for v in box):
            return None
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        if event.get("onset_at") != onset or event.get("confirmed_at") != confirmed:
            return None
        gid = event.get("global_id")
        gid = gid if isinstance(gid, str) and re.fullmatch(r"P[0-9]{1,12}", gid) else None
        result["event"] = {"kind": kind, "track_id": int(track_id), "segment": segment, "global_id": gid,
            "onset_at": float(onset), "confirmed_at": float(confirmed), "bbox": [float(v) for v in box],
            "evidence": evidence(event.get("evidence"))}
    return result


class FallAlerts:
    """One persisted alert for each detector episode, with immutable first evidence."""
    def __init__(self, con, settings=None, *, on_raised=None, clock=time.time):
        if settings is None:
            from src import config
            settings = config.load("thresholds").get("fall") or {"enabled": False}
        if not isinstance(settings, dict):
            raise ValueError("Fall settings must be a mapping.")
        self.enabled = settings.get("enabled", True)
        options = settings if self.enabled else {}
        self.person_down_enabled = options.get("person_down_enabled", True)
        self.max_age = options.get("max_frame_age_seconds", .75)
        self.ttl = options.get("state_ttl_seconds", 30.)
        self.limit = options.get("max_states", 2048)
        if (not isinstance(self.enabled, bool) or not isinstance(self.person_down_enabled, bool)
                or not _number(self.max_age) or not 0 < self.max_age <= 10
                or not _number(self.ttl) or not 0 < self.ttl <= 3600 or isinstance(self.limit, bool)
                or not isinstance(self.limit, int) or not 1 <= self.limit <= 16384):
            raise ValueError("Fall alert bounds must be finite positive values within their supported limits.")
        self.con, self.clock, self.callback = con, clock, on_raised
        self._last, self._events = OrderedDict(), OrderedDict()

    def observe(self, camera, session, sequence, timestamp, rows, *, now=None):
        now = self.clock() if now is None else now
        if (not self.enabled or not all(_number(v) for v in (timestamp, now))
                or not _number(sequence) or sequence < 0 or sequence != int(sequence)
                or not 0 <= now - timestamp <= self.max_age or rows is None):
            return
        camera, session = str(camera), str(session)
        previous = self._last.get(camera)
        if previous and (timestamp <= previous[2] or (session == previous[0] and sequence <= previous[1])):
            return
        self._last[camera] = (session, sequence, timestamp)
        self._last.move_to_end(camera)
        for collection in (self._last, self._events):
            while len(collection) > self.limit:
                collection.popitem(last=False)
        for key, cached in list(self._events.items()):
            if now - cached[1] > self.ttl:
                del self._events[key]
        # AlertManager owns only this camera's newly raised step. Durable subject
        # deduplication below preserves episodes across missed observations.
        manager = None
        seen = set()
        for row in rows[:self.limit]:
            try:
                track, segment = int(row["track_id"]), str(row.get("segment") or "")
                fall = sanitized_fall(row.get("fall"), track_id=track, segment=segment)
            except (TypeError, ValueError, OverflowError):
                continue
            if (fall is None or fall["state"] != "confirmed" or abs(fall["observed_at"] - timestamp) > 1e-6
                    or row.get("session", session) != session
                    or (fall["kind"] == "person_down" and not self.person_down_enabled)):
                continue
            scope = (camera, session, segment, track, fall["episode_id"])
            subject = "fall:" + hashlib.sha256(json.dumps(scope, separators=(",", ":")).encode()).hexdigest()
            if subject in seen:
                continue
            seen.add(subject)
            key = (camera, subject)
            cached = self._events.get(key)
            if cached is None:
                stored = self.con.execute("SELECT alert_id FROM alerts WHERE feature IN ('fall','person_down') AND camera_id=? "
                    "AND subject=? ORDER BY alert_id LIMIT 1", (camera, subject)).fetchone()
                if stored is not None:
                    cached = (stored[0], timestamp)
            if cached is not None:
                self.con.execute("UPDATE alerts SET t_end=MAX(t_end,?) WHERE alert_id=?", (timestamp, cached[0]))
                self._events[key] = (cached[0], timestamp)
                self._events.move_to_end(key)
                continue
            event = deepcopy(fall["event"])
            details = dict(event, camera_id=camera, session=session, segment=segment,
                           episode_id=fall["episode_id"], observed_at=timestamp, label=EVENT_LABELS[fall["kind"]])
            if manager is None:
                manager = AlertManager(self.con,
                    {name: {"min_duration_s": 0., "cooldown_s": 0.} for name in EVENT_LABELS}, on_raised=self.callback)
            alert_id = manager.send_alert(timestamp, fall["kind"], camera, subject, "high", details)
            self._events[key] = (alert_id, timestamp)
        if manager is not None:
            manager.end_step(timestamp)
        for collection in (self._last, self._events):
            while len(collection) > self.limit:
                collection.popitem(last=False)
