"""One replaceable local text snapshot of camera and identity worker performance."""
import json
import math
import os
import re
import time
import uuid

from src.config import _write
from src.live.identity_store import TRACK_ID_RETENTION_SECONDS
from src.live.tracking import TRACK_ID_STATES


_CAPTURE = {"connecting", "live", "stalled", "stopped", "stopping", "reconnecting",
            "disconnected", "authentication_failed", "authentication_required", "error"}
_QUALITY = {"low_confidence", "too_small", "border", "overlap", "blur", "exposure", "contrast",
            "pose_not_matched", "pose_missing", "keypoints", "clean"}
_PHASE = {"collecting", "queued", "encoding", "occluded", "confirmed"}
_STATES = {"IDENTIFYING", "RECOVERING", "LOW_CONFIDENCE", "OCCLUDED", "WAITING_SOURCE", "PENDING",
           "QUARANTINED", "PROVISIONAL", "UNRESOLVED_COHORT", "UNRESOLVED_CONFLICT",
           "UNRESOLVED_RECOVERY", "UNRESOLVED_TIMING", "UNRESOLVED_AMBIGUOUS", "UNRESOLVED_UNCERTAIN"}
_ITEM_LIMIT = 8


def _number(value, digits=3):
    if type(value) in (int, float) and math.isfinite(value):
        return round(value, digits)
    return None


def _gid(value):
    return value if isinstance(value, str) and re.fullmatch(r"P[0-9]{1,16}", value) else None


def _fall_diagnostics(rows, timestamp):
    """Latest bounded scalar reasons only: no frames, pose coordinates or URLs."""
    output = []
    for row in rows or ():
        if len(output) == _ITEM_LIMIT:
            break
        diagnostic = row.get("fall_diagnostic")
        if not isinstance(diagnostic, dict):
            continue
        observed = _number(diagnostic.get("observed_at"), 6)
        if observed is None or abs(observed - timestamp) > .001:
            continue
        item = {"track": _number(row.get("track_id"))}
        for key in ("stage", "reason"):
            value = diagnostic.get(key)
            item[key] = value if isinstance(value, str) and re.fullmatch(r"[a-z_]{1,48}", value) else "other"
        for key in ("torso_angle_degrees", "leg_angle_degrees", "visible_torso_joints", "visible_ankle_joints",
                    "upright_progress_seconds", "transition_progress_seconds", "support_progress_seconds",
                    "person_down_progress_seconds", "shoulder_drop_ratio", "drop_speed_ratio", "body_height_ratio",
                    "box_height_ratio", "lower_body_vertical_ratio", "horizontal_span_ratio",
                    "body_aspect", "box_aspect", "lower_body_ratio", "body_span_pixels"):
            number = _number(diagnostic.get(key))
            if number is not None:
                item[key] = number
        unmet = diagnostic.get("unmet_conditions")
        if isinstance(unmet, (list, tuple)):
            item["unmet_conditions"] = [value for value in unmet[:8]
                if isinstance(value, str) and re.fullmatch(r"[a-z_]{1,48}", value)]
        output.append(item)
    return output


class LivePerformance:
    def __init__(self, path, retention=TRACK_ID_RETENTION_SECONDS):
        self.path = path
        # The same lifetime the catalogue applies to a number nobody holds.
        self.retention = retention
        self.session = uuid.uuid4().hex
        self.previous = None
        self.last_confirmed = {}
        self.last_recovery = {}
        self.active_recoveries = {}
        self.last_write = None
        self.tracked_frames = {}
        self.started_utc = time.time()
        try:
            if path.stat().st_size <= 512_000:
                prior = json.loads(path.read_text(encoding="utf-8"))
                session = prior.get("session")
                if isinstance(session, str) and re.fullmatch("[a-f0-9]{32}", session):
                    self.previous = {"session": session, "pid": _number(prior.get("pid")),
                                     "updated_utc": _number(prior.get("updated_utc"))}
        except (OSError, ValueError, AttributeError):
            pass

    def analyze(self, sample):
        """Called once per new analyzed frame. Never retain the frame or its boxes."""
        if sample.rows is None:
            return
        cam = sample.camera_id
        self.tracked_frames[cam] = self.tracked_frames.get(cam, 0) + 1
        session, old = self.active_recoveries.get(cam, (None, set()))
        if session != sample.session:
            self.last_recovery[cam] = {}
            old = set()
        current = set()
        for row in sample.rows:
            scope, gid = row.get("recovery_scope"), _gid(row.get("global_id"))
            if gid and scope in {"same_camera", "cross_camera"}:
                key = (row.get("segment"), gid)
                current.add(key)
                if key not in old:
                    self.last_recovery[cam][scope] = {
                        "id": gid, "utc": round(sample.timestamp, 3), "basis": row.get("recovery_basis")}
        self.active_recoveries[cam] = sample.session, current
        ids = sorted({gid for row in sample.rows if (gid := _gid(row.get("global_id")))})
        if ids:
            record = {"utc": round(sample.timestamp, 3), "ids": ids[:_ITEM_LIMIT], "count": len(ids)}
            if any(row.get("state") in TRACK_ID_STATES for row in sample.rows):
                record["basis"] = "tracking"
            recovered = sorted({gid for row in sample.rows if row.get("recovery_basis") == "differ"
                                and row.get("recovery_scope") != "same_camera"
                                and (gid := _gid(row.get("global_id")))})
            if recovered:
                record["differ_handoff_ids"] = recovered[:_ITEM_LIMIT]
            self.last_confirmed[cam] = (sample.session, record, getattr(sample, "captured_at", time.monotonic()))

    def last_sighting(self, camera):
        record = self.last_confirmed.get(camera)
        if record is not None and time.monotonic() - record[2] >= self.retention:
            self.last_confirmed.pop(camera, None)
            self.active_recoveries.pop(camera, None)
            return None
        return record

    def camera(self, key, status, sample, elapsed):
        generation = status.get("generation")
        if not isinstance(generation, str) or not re.fullmatch(r"[a-f0-9]{32}", generation):
            generation = None
        conn = _number(status.get("connection_id"))
        session = f"{generation}:{conn}"
        current = sample is not None and sample.session == session
        rows = sample.rows if current else None
        last = self.last_sighting(key)
        confirmed = sum(_gid(row.get("global_id")) is not None for row in rows or ())
        pending = []
        for row in rows or ():
            if len(pending) >= _ITEM_LIMIT:
                break
            if _gid(row.get("global_id")) is not None:
                continue
            progress = row.get("progress") or {}
            state, phase, reason = row.get("state"), progress.get("phase"), progress.get("quality_reason")
            item = {"track": _number(row.get("track_id")), "state": state if state in _STATES else "other",
                    "phase": phase if phase in _PHASE else None,
                    "quality_reason": reason if reason in _QUALITY else None,
                    "recovery_only": row.get("recovery_only") is True}
            for name in ("clean_crops", "required_crops", "encoded_views", "wait_seconds", "visible_keypoints",
                         "required_keypoints", "expired_encodings", "last_encoding_seconds"):
                if (number := _number(progress.get(name))) is not None:
                    item[name] = number
            pending.append(item)
        updates = self.tracked_frames.pop(key, 0)
        result = {"generation": generation, "connection_id": conn,
                  "state": status["state"] if status.get("state") in _CAPTURE else "unknown",
                  "tracking_enabled": status.get("tracking_enabled") is True,
                  "tracking_error": bool(status.get("tracking_error")),
                  "pose_state": (status.get("pose_state") if status.get("pose_state")
                                 in {"off", "loading", "ready", "unavailable"} else "off"),
                  "pose_people": sum(bool(row.get("keypoints")) for row in rows or ()),
                  "fall_state": (status.get("fall_state") if status.get("fall_state")
                                 in {"off", "loading", "ready", "unavailable"} else "off"),
                  "possible_falls": sum((row.get("fall") or {}).get("state") == "confirmed"
                                        and (row.get("fall") or {}).get("kind", "fall") == "fall" for row in rows or ()),
                  "people_down": sum((row.get("fall") or {}).get("state") == "confirmed"
                                     and (row.get("fall") or {}).get("kind") == "person_down" for row in rows or ()),
                  "fall_diagnostics": _fall_diagnostics(rows, sample.timestamp) if rows is not None else [],
                  "sample": "analyzed" if rows is not None else "raw" if current else "none",
                  "tracked": len(rows) if rows is not None else None,
                  "confirmed": confirmed if rows is not None else None, "pending": pending,
                  "last_confirmed": last[1] if last and last[0] == session else None,
                  "analyzed_updates_fps": round(updates / elapsed, 2) if elapsed else None}
        if key in self.last_recovery:
            now = time.time()
            self.last_recovery[key] = {scope: event for scope, event in self.last_recovery[key].items()
                                       if 0 <= now - event["utc"] < self.retention}
            if self.active_recoveries.get(key, (None,))[0] == session:
                result["last_recovery"] = self.last_recovery[key]
        for source, dest in (("frames", "decoded_frames"), ("reconnects", "reconnects"),
                             ("decode_fps", "decode_fps"), ("inference_fps", "inference_fps"),
                             ("frame_age", "decoded_frame_age_seconds"), ("analyzed_frame_age", "analyzed_frame_age_seconds")):
            result[dest] = _number(status.get(source))
        timings = status.get("stage_timings") or {}
        result["stage_timings"] = {name: _number(timings.get(name)) for name in (
            "queue_seconds", "model_seconds", "tracker_total_seconds", "identity_submit_seconds",
            "postprocess_seconds", "capture_to_publish_seconds", "publish_interval_seconds", "pose_seconds")}
        return result

    def write(self, state, cameras, identity=None, *, transport=None):
        record = {"session": self.session, "pid": os.getpid(), "started_utc": self.started_utc,
                  "updated_utc": time.time(), "state": state, "previous": self.previous,
                  "identity": identity if identity in {"ready", "loading", "unavailable", "paused"} else None,
                  "cameras": cameras}
        if transport is not None:
            record["transport"] = {name: (value if type(value := transport.get(name)) is int and value >= 0 else None)
                                   for name in ("routes", "active_routes", "healthy_routes")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write(self.path, json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
