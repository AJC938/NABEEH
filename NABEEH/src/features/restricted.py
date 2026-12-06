"""Scheduled restricted-area entry and continuously observed dwell alerts.

Identity is optional: timers follow one camera/session/local logical track. No
location or time is inferred through missing detections, stale frames or outages.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import hashlib
import json
import math
import re
import time
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import cv2
import numpy as np

from src import config
from src.alerts.alerts import AlertManager
from src.features.zones import parse_name
from src.live.tracking import published_global_id

FEATURES = ("restricted_entry", "restricted_dwell")
ALERT_RULES = {name: {"min_duration_s": 0, "cooldown_s": 0} for name in FEATURES}


@dataclass(frozen=True)
class Schedule:
    mode: str
    days: tuple[int, ...] = tuple(range(7))
    start: str = "00:00"
    end: str = "00:00"


@dataclass(frozen=True)
class RestrictedZone:
    name: str
    camera_id: str
    label: str
    points: tuple[tuple[float, float], ...]
    reference_size: tuple[int, int]
    enabled: bool
    timezone: str
    schedule: Schedule
    entry_alert: bool
    dwell_seconds: float | None

    def active_window(self, timestamp: float) -> str | None:
        """Return this active window's anchor date; overnight days mean start day."""
        if not self.enabled or not math.isfinite(timestamp):
            return None
        if self.schedule.mode == "always":
            return "always"
        local = datetime.fromtimestamp(timestamp, ZoneInfo(self.timezone))
        minute = local.hour * 60 + local.minute + local.second / 60 + local.microsecond / 60e6
        start, end = (_minute(value) for value in (self.schedule.start, self.schedule.end))
        anchor = local.date()
        if start < end:
            if not start <= minute < end:
                return None
        elif minute < end:
            anchor -= timedelta(days=1)
        elif minute < start:
            return None
        return anchor.isoformat() if anchor.weekday() in self.schedule.days else None

    def active(self, timestamp: float) -> bool:
        return self.active_window(timestamp) is not None

    def scaled_points(self, width: int, height: int) -> np.ndarray:
        return np.asarray(self.points, np.float32) * np.asarray(
            (width / self.reference_size[0], height / self.reference_size[1]), np.float32)

    def contains(self, x: float, y: float, width: int, height: int) -> bool:
        return cv2.pointPolygonTest(self.scaled_points(width, height), (float(x), float(y)), False) >= 0


def _minute(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
        raise ValueError("Schedule times must use HH:MM (00:00 to 23:59).")
    hour, minute = map(int, value.split(":"))
    return hour * 60 + minute


def parse_restricted_zone(name: str, value: dict) -> RestrictedZone:
    """Validate the complete rule before publishing it or changing any timers."""
    camera, kind = parse_name(name)
    if kind != "restricted" or not isinstance(value, dict):
        raise ValueError("A restricted zone must have a restricted zone name and rule fields.")
    size = value.get("reference_size")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(x) is not int or x <= 0 for x in size):
        raise ValueError("Reference size must contain positive integer width and height.")
    try:
        points = np.asarray(value.get("points"), dtype=np.float64)
    except (ValueError, TypeError):
        raise ValueError("Zone points must be finite x/y coordinates.") from None
    if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 128
            or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > size)
            or abs(cv2.contourArea(points.astype(np.float32))) <= 1e-6):
        raise ValueError("Draw a nonempty polygon with 3 to 128 points inside the reference picture.")
    enabled, entry = value.get("enabled", True), value.get("entry_alert", True)
    if type(enabled) is not bool or type(entry) is not bool:
        raise ValueError("Enabled and entry alert must be true or false.")
    dwell = value.get("dwell_seconds")
    if dwell is not None and (isinstance(dwell, bool) or not isinstance(dwell, (int, float))
                              or not math.isfinite(dwell) or dwell <= 0):
        raise ValueError("Stay duration must be a positive number of seconds.")
    if not entry and dwell is None:
        raise ValueError("Enable an entry alert or a stay-duration alert.")
    timezone = value.get("timezone", "Asia/Riyadh")
    try:
        if not isinstance(timezone, str):
            raise ValueError
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError("Choose a valid timezone, such as Asia/Riyadh.") from None
    rule = value.get("schedule", {"mode": "always"})
    if not isinstance(rule, dict) or rule.get("mode") not in ("always", "scheduled"):
        raise ValueError("Schedule mode must be always or scheduled.")
    if rule["mode"] == "scheduled":
        days = rule.get("days")
        if (not isinstance(days, (list, tuple)) or not days
                or any(type(day) is not int or not 0 <= day <= 6 for day in days) or len(set(days)) != len(days)):
            raise ValueError("Choose at least one weekday, numbered Monday 0 to Sunday 6.")
        start, end = rule.get("start"), rule.get("end")
        if _minute(start) == _minute(end):
            raise ValueError("Scheduled start and end times must differ; use Always for a full day.")
        schedule = Schedule("scheduled", tuple(sorted(days)), start, end)
    else:
        schedule = Schedule("always")
    label = value.get("label", name)
    if not isinstance(label, str) or len(label) > 120 or any(ord(c) < 32 for c in label):
        raise ValueError("Zone label must be plain text of at most 120 characters.")
    return RestrictedZone(name, camera, label, tuple(map(tuple, points.tolist())), tuple(size),
        enabled, timezone, schedule, entry, float(dwell) if dwell is not None else None)


def load_restricted_zones(document=None) -> dict[str, list[RestrictedZone]]:
    document = config.load("zones") if document is None else document
    if not isinstance(document, dict) or not isinstance(document.get("zones") or {}, dict):
        raise ValueError("Zones must be a mapping of named rules.")
    result = {}
    for name, value in (document.get("zones") or {}).items():
        camera, kind = parse_name(name)
        if kind == "restricted":
            result.setdefault(camera, []).append(parse_restricted_zone(name, value))
    return result


def _box_touches_zone(box, polygon, vertices, bounds):
    """Intersect a tracked rectangle with a possibly concave polygon, boundary included."""
    left, top, right, bottom = box
    xmin, ymin, xmax, ymax = bounds
    if right < xmin or bottom < ymin or left > xmax or top > ymax:
        return False
    # This also catches a box wholly enclosed by the zone, with no crossing edges.
    if cv2.pointPolygonTest(polygon, (float(left), float(top)), False) >= 0:
        return True
    # Clip each polygon edge to the horizontal and vertical span of the box.
    # A surviving point suffices, including when the whole zone is inside the box.
    start = vertices[-1]
    for end in vertices:
        enter, leave = 0., 1.
        for a, b, low, high in ((start[0], end[0], left, right), (start[1], end[1], top, bottom)):
            if a == b:
                if not low <= a <= high:
                    break
            else:
                u, v = (low - a) / (b - a), (high - a) / (b - a)
                enter, leave = max(enter, min(u, v)), min(leave, max(u, v))
                if enter > leave:
                    break
        else:
            return True
        start = end
    return False


@dataclass
class _Visit:
    entered: float
    last: float
    window: str
    entry_subject: str
    dwell_entered: float | None = None
    dwell_subject: str = ""


class RestrictedZones:
    """Bounded camera-local timers, with separate AlertManagers for each camera."""
    def __init__(self, con, document=None, *, clock=time.time, max_gap_seconds=1.0,
                 max_age_seconds=1.0, max_states=2048, entry_cooldown_seconds=3.0, on_raised=None):
        self.con, self.clock = con, clock
        self.on_raised = on_raised
        self.max_gap, self.max_age = float(max_gap_seconds), float(max_age_seconds)
        self.max_states = int(max_states)
        self.entry_cooldown = float(entry_cooldown_seconds)
        if (not math.isfinite(self.max_gap) or not math.isfinite(self.max_age)
                or self.max_gap <= 0 or self.max_age <= 0 or self.max_states <= 0
                or isinstance(max_states, bool) or self.max_states != max_states
                or not math.isfinite(self.entry_cooldown) or self.entry_cooldown < 0):
            raise ValueError("Restricted-zone timing and state limits must be positive.")
        self._states = OrderedDict()
        self._last = {}
        self._managers = {}
        self._entry_started = {}
        self.rules = {}
        self.reload(document)

    def reload(self, document=None):
        by_camera = load_restricted_zones(document)  # validate everything before mutation
        rules = {rule.name: rule for values in by_camera.values() for rule in values}
        changed = {name for name in self.rules.keys() | rules.keys() if self.rules.get(name) != rules.get(name)}
        self._states = OrderedDict((key, visit) for key, visit in self._states.items() if key[0] not in changed)
        self.rules, self.by_camera = rules, by_camera
        self._fingerprints = {name: hashlib.sha256(json.dumps(asdict(rule), sort_keys=True).encode()).hexdigest()
                              for name, rule in rules.items()}
        for camera in list(self._last):
            if camera not in by_camera:
                self.reset_camera(camera)

    def reset_camera(self, camera):
        self._states = OrderedDict((key, visit) for key, visit in self._states.items() if key[1] != camera)
        self._last.pop(camera, None)
        self._managers.pop(camera, None)
        self._entry_started = {key: value for key, value in self._entry_started.items() if key[0] != camera}

    def observe(self, camera, session, sequence, timestamp, width, height, rows, *, now=None):
        """Use UTC seconds and exact image size; replay explicitly passes now=timestamp."""
        now = self.clock() if now is None else now
        if (rows is None or camera not in self.by_camera or not math.isfinite(timestamp)
                or not math.isfinite(now) or not 0 <= now - timestamp <= self.max_age
                or width <= 0 or height <= 0):
            return
        previous = self._last.get(camera)
        if previous and (timestamp <= previous[2] or (session == previous[0] and sequence <= previous[1])):
            return
        if previous and (session != previous[0] or timestamp - previous[2] > self.max_gap):
            self.reset_camera(camera)
        for other, observation in list(self._last.items()):
            if other != camera and now - observation[2] > self.max_gap:
                self.reset_camera(other)
        self._entry_started = {key: value for key, value in self._entry_started.items()
                               if (timestamp if key[0] == camera else now) - value[1] <= self.entry_cooldown}
        self._last[camera] = (session, sequence, timestamp)
        alert_rules = {name: dict(values) for name, values in ALERT_RULES.items()}
        alert_rules["restricted_entry"]["cooldown_s"] = self.entry_cooldown
        manager = self._managers.setdefault(camera, AlertManager(self.con, alert_rules, on_raised=self.on_raised))
        people = []
        for row in rows[:self.max_states * 2]:
            try:
                track, segment = row["track_id"], str(row.get("segment") or "")
                box = np.asarray(row["bbox"], float)
                if (type(track) is not int or len(segment) > 256 or box.shape != (4,)
                        or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]):
                    continue
                people.append(((str(session), segment, track), row, box.tolist()))
            except (KeyError, TypeError, ValueError):
                continue
        occurrences = Counter(key for key, _, _ in people)
        seen = set()
        for rule in self.by_camera[camera]:
            window = rule.active_window(timestamp)
            if window is None:
                continue
            if not people:
                continue
            polygon = rule.scaled_points(width, height)
            vertices = polygon.tolist()
            bounds = (*polygon.min(axis=0), *polygon.max(axis=0))
            for identity, row, box in people:
                if occurrences[identity] != 1:
                    continue
                foot = ((box[0] + box[2]) / 2, box[3])
                dwelling = rule.dwell_seconds is not None and cv2.pointPolygonTest(polygon, foot, False) >= 0
                if not dwelling and not (rule.entry_alert and _box_touches_zone(box, polygon, vertices, bounds)):
                    continue
                key = (rule.name, camera, *identity)
                visit = self._states.get(key)
                if visit is None or visit.window != window or timestamp - visit.last > self.max_gap:
                    if visit is None and len(self._states) >= self.max_states:
                        continue
                    entry_token = hashlib.sha256(json.dumps([key, self._fingerprints[rule.name]],
                        separators=(",", ":")).encode()).hexdigest()[:24]
                    visit = self._states[key] = _Visit(timestamp, timestamp, window, f"{rule.name} {entry_token}")
                visit.last = timestamp
                seen.add(key)
                gid = published_global_id(row)
                if not isinstance(gid, str) or not re.fullmatch(r"P\d+", gid):
                    gid = None
                details = {"zone": rule.name, "zone_label": rule.label, "points": [list(p) for p in rule.points],
                    "reference_size": list(rule.reference_size), "track_id": identity[2], "local_track": identity[2],
                    "timezone": rule.timezone, "schedule": asdict(rule.schedule),
                    "session": identity[0], "segment": identity[1], "global_id": gid,
                    "entered_at": visit.entered, "dwell_seconds": rule.dwell_seconds,
                    "duration_seconds": round(timestamp - visit.entered, 6)}
                if gid is not None:
                    details["person"] = int(gid[1:])
                if rule.entry_alert:
                    entry_key = (camera, visit.entry_subject)
                    entry = self._entry_started.get(entry_key)
                    if entry is not None or len(self._entry_started) < self.max_states:
                        first = entry[0] if entry is not None else visit.entered
                        self._entry_started[entry_key] = (first, timestamp)
                        # Close reappearances coalesce as an entry episode, but
                        # never imply continuous dwell through a missed view.
                        entry_details = dict(details, entered_at=first, continuous_since=visit.entered, trigger="box_overlap",
                                             entry_cooldown_seconds=self.entry_cooldown)
                        manager.send_alert(timestamp, "restricted_entry", camera, visit.entry_subject, "high", entry_details)
                if dwelling:
                    if visit.dwell_entered is None:
                        visit.dwell_entered = timestamp
                        token = hashlib.sha256(json.dumps([key, timestamp], separators=(",", ":")).encode()).hexdigest()[:24]
                        visit.dwell_subject = f"{rule.name} {token}"
                    duration = timestamp - visit.dwell_entered
                    if duration >= rule.dwell_seconds:
                        dwell_details = dict(details, entered_at=visit.dwell_entered, duration_seconds=round(duration, 6))
                        manager.send_alert(timestamp, "restricted_dwell", camera, visit.dwell_subject, "high", dwell_details)
                else:
                    visit.dwell_entered = None
        self._states = OrderedDict((key, visit) for key, visit in self._states.items()
            if (key[1] != camera or key in seen) and now - visit.last <= self.max_gap)
        manager.end_step(timestamp)
