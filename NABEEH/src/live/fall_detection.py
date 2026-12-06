"""Conservative, exact-frame body-pose fall candidates for operator review.

Rapid-fall candidates require an upright encounter followed by rapid descent and
sustained collapsed posture. A separate Person down candidate requires a clearly
lying body for two continuous seconds, including slow descent or first-seen lying.
Both need fresh pose and operator review; neither infers a medical cause. No
identity matching, new model, or frame retention occurs.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass, field
import math
from statistics import median
import time
from uuid import uuid4

from .tracking import published_global_id


DEFAULTS = {
    "keypoint_confidence": .5,
    "min_detection_confidence": .35,
    "min_body_height_pixels": 60.,
    "upright_angle_degrees": 30.,
    "upright_leg_angle_degrees": 35.,
    "upright_seconds": .4,
    "recovery_seconds": 1.,
    "horizontal_angle_degrees": 60.,
    "horizontal_seconds": .7,
    "min_observations": 3,
    "max_transition_seconds": 1.5,
    "min_shoulder_drop_ratio": .20,
    "min_drop_speed_ratio": .60,
    "max_body_height_ratio": .65,
    "max_box_height_ratio": .80,
    "min_horizontal_span_ratio": .45,
    "max_lower_body_vertical_ratio": .30,
    "max_gap_seconds": .5,
    "max_frame_age_seconds": .75,
    "state_ttl_seconds": 30.,
    "max_states": 2048,
    "person_down_enabled": True,
    "person_down_seconds": 2.,
    "person_down_min_body_aspect": 1.4,
    "person_down_min_box_aspect": 1.,
    "person_down_min_leg_angle_degrees": 60.,
    "person_down_max_lower_body_ratio": .5,
    "person_down_min_body_span_pixels": 60.,
}

DIAGNOSTIC_STAGES = frozenset({"unarmed", "armed", "transition", "suspected", "confirmed",
                               "suspended", "blocked", "discarded"})
DIAGNOSTIC_REASONS = frozenset({"no_pose", "low_detection", "torso_joints", "ankles", "too_small",
    "invalid_pose", "unarmed", "upright_collecting", "armed", "wait_rotation", "wait_descent",
    "wait_speed", "settling", "confirming", "confirmed", "gap", "missingtrack", "posture_changed",
    "transition_timeout", "duplicate_track", "invalid_track", "frame_age", "frame_time", "out_of_order", "down_collecting"})
DIAGNOSTIC_CONDITIONS = frozenset({"pose", "detection_confidence", "torso_joints", "ankle_joints",
    "body_size", "upright_posture", "upright_duration", "observations", "rotation", "descent", "speed",
    "transition_deadline", "body_height", "box_height", "lower_body", "horizontal_span", "support_duration",
    "gap", "missingtrack", "duplicate_track", "frame_age", "frame_time", "down_duration", "down_body_aspect",
    "down_box_aspect", "down_leg_angle", "down_lower_body", "down_body_span"})
DIAGNOSTIC_NUMBERS = ("torso_angle_degrees", "leg_angle_degrees", "visible_torso_joints",
    "visible_ankle_joints", "upright_progress_seconds", "transition_progress_seconds", "support_progress_seconds",
    "shoulder_drop_ratio", "drop_speed_ratio", "body_height_ratio", "box_height_ratio",
    "lower_body_vertical_ratio", "horizontal_span_ratio", "person_down_progress_seconds", "body_aspect",
    "box_aspect", "lower_body_ratio", "body_span_pixels")


def _number(value):
    try:
        if isinstance(value, (bool, str, bytes)):
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _settings(values):
    values = {} if values is None else values
    if not isinstance(values, dict):
        raise ValueError("Fall settings must be a mapping.")
    result = dict(DEFAULTS)
    for name, default in DEFAULTS.items():
        if name == "person_down_enabled":
            value = values.get(name, default)
            if not isinstance(value, bool):
                raise ValueError(f"Invalid fall setting: {name}")
            result[name] = value
            continue
        number = _number(values.get(name, default))
        if number is None or number <= 0:
            raise ValueError(f"Invalid fall setting: {name}")
        if name in {"max_states", "min_observations"}:
            if number != int(number) or not 1 <= number <= (16384 if name == "max_states" else 100):
                raise ValueError(f"Invalid fall setting: {name}")
            number = int(number)
        elif name.endswith("confidence") or name.endswith("ratio") and name != "min_drop_speed_ratio":
            if number > 1:
                raise ValueError(f"Invalid fall setting: {name}")
        elif name.endswith("degrees") and number >= 90:
            raise ValueError(f"Invalid fall setting: {name}")
        elif name.endswith("seconds") and number > 300:
            raise ValueError(f"Invalid fall setting: {name}")
        result[name] = number
    if result["min_observations"] < 2 or result["upright_angle_degrees"] >= result["horizontal_angle_degrees"]:
        raise ValueError("Fall confirmation requires distinct postures and repeated observations.")
    if result["state_ttl_seconds"] < max(result["horizontal_seconds"], result["recovery_seconds"], result["max_gap_seconds"],
                                        result["person_down_seconds"] if result["person_down_enabled"] else 0):
        raise ValueError("Fall state retention is shorter than its evidence window.")
    return result


@dataclass
class _Person:
    last_seen: float
    mode: str = "unarmed"
    upright_since: float | None = None
    upright_count: int = 0
    upright_samples: deque = field(default_factory=lambda: deque(maxlen=16))
    baseline: dict | None = None
    last_upright: float | None = None
    onset_at: float | None = None
    confirmed_at: float | None = None
    supported_count: int = 0
    episode_id: str | None = None
    event: dict | None = None
    last_supported: float | None = None
    last_pose: float | None = None
    support_since: float | None = None
    diagnostic_reason: str = "unarmed"
    diagnostic_evidence: dict = field(default_factory=dict)
    kind: str | None = None
    down_since: float | None = None
    down_count: int = 0

    def interrupt(self, reason="unarmed"):
        self.mode = "blocked"
        self.upright_since = None
        self.upright_count = 0
        self.upright_samples.clear()
        self.baseline = None
        self.last_upright = None
        self.support_since = None
        self.diagnostic_reason = reason
        if reason != "transition_timeout":
            self.down_since = None
            self.down_count = 0
        # Keep episode metadata privately until upright recovery. It is never
        # republished through missing/weak pose or used to create a second alert.

    def suspend(self, reason="missingtrack"):
        """Hide a confirmed episode briefly without creating a new candidate."""
        self.down_since = None
        self.down_count = 0
        if self.mode not in {"confirmed", "suspended"}:
            self.interrupt(reason)
            return
        self.mode = "suspended"
        self.upright_since = None
        self.upright_count = 0
        self.upright_samples.clear()
        self.diagnostic_reason = reason


def _local_key(row):
    number = _number(row.get("track_id"))
    segment = row.get("segment", "")
    if number is None or number < 0 or number != int(number) or not isinstance(segment, (str, int)) or isinstance(segment, bool):
        return None
    return int(number), str(segment)


class FallDetector:
    """Owned by the tracking worker; monotonic time and local encounters only.

    ``update`` returns copied rows, each with optional ``fall`` metadata. Only
    ``state == 'confirmed'`` is eligible for a red box and an alert. Every emitted
    ``observed_at`` equals this frame's timestamp. ``event`` freezes the initial
    confirmed bbox, identity *label* (if already accepted), times and evidence.
    Global IDs never determine state ownership, continuity, or episode merging.
    """
    def __init__(self, settings=None, *, clock=time.monotonic):
        self.settings = _settings(settings)
        self._clock = clock
        self._people = OrderedDict()
        self._cameras = OrderedDict()

    def reset(self, camera_id=None):
        if camera_id is None:
            self._people.clear()
            self._cameras.clear()
            return
        self._cameras.pop(str(camera_id), None)
        for key in tuple(self._people):
            if key[0] == str(camera_id):
                del self._people[key]

    def _interrupt_camera(self, camera, reason="gap"):
        for key, person in self._people.items():
            if key[0] == camera:
                person.interrupt(reason)

    def _diagnostic(self, row, pose, person, timestamp, image_size, *, reason=None):
        """Bounded scalar explanation; never retain images, points or identity labels."""
        observed = _number(timestamp)
        result = {"stage": person.mode if person is not None else "discarded",
                  "reason": reason or (person.diagnostic_reason if person is not None else "unarmed"),
                  "observed_at": observed,
                  "visible_torso_joints": 0, "visible_ankle_joints": 0,
                  "upright_progress_seconds": 0., "transition_progress_seconds": 0.,
                  "support_progress_seconds": 0., "person_down_progress_seconds": 0.}
        unmet = []
        if reason is None:
            try:
                width, height = map(float, image_size)
                points = row.get("keypoints")
                if points is None or len(points) != 17:
                    raise ValueError
                def visible(index):
                    point = points[index]
                    if len(point) != 3:
                        return False
                    x, y, confidence = map(_number, point)
                    return (x is not None and y is not None and confidence is not None
                            and 0 <= x < width and 0 <= y < height
                            and self.settings["keypoint_confidence"] <= confidence <= 1.)
                result["visible_torso_joints"] = sum(visible(i) for i in (5, 6, 11, 12))
                result["visible_ankle_joints"] = sum(visible(i) for i in (15, 16))
            except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                points = None
            if pose is None:
                confidence = _number(row.get("confidence"))
                if points is None:
                    result["reason"], unmet = "no_pose", ["pose"]
                elif confidence is None or confidence < self.settings["min_detection_confidence"]:
                    result["reason"], unmet = "low_detection", ["detection_confidence"]
                elif result["visible_torso_joints"] < 4:
                    result["reason"], unmet = "torso_joints", ["torso_joints"]
                elif result["visible_ankle_joints"] < 1:
                    result["reason"], unmet = "ankles", ["ankle_joints"]
                else:
                    try:
                        shoulder = tuple((float(points[5][i]) + float(points[6][i])) / 2 for i in (0, 1))
                        hip = tuple((float(points[11][i]) + float(points[12][i])) / 2 for i in (0, 1))
                        small = math.dist(shoulder, hip) < 10
                    except (ValueError, TypeError, IndexError, OverflowError):
                        small = False
                    result["reason"], unmet = ("too_small", ["body_size"]) if small else ("invalid_pose", ["pose"])
            else:
                result["torso_angle_degrees"] = pose["torso_angle"]
                result["leg_angle_degrees"] = pose["leg_angle"]
                if (not self._is_upright(pose) and person.mode in {"unarmed", "blocked"}
                        and result["reason"] != "down_collecting"):
                    unmet.append("body_size" if pose["body_height"] < self.settings["min_body_height_pixels"]
                                 else "upright_posture")
                    if pose["body_height"] < self.settings["min_body_height_pixels"] and result["reason"] == "unarmed":
                        result["reason"] = "too_small"
                elif result["reason"] == "upright_collecting":
                    needed = self.settings["recovery_seconds"] if person.mode == "blocked" else self.settings["upright_seconds"]
                    if timestamp - person.upright_since + 1e-9 < needed:
                        unmet.append("upright_duration")
                    if person.upright_count < self.settings["min_observations"]:
                        unmet.append("observations")
                evidence = person.diagnostic_evidence
                if evidence and "shoulder_drop_ratio" in evidence and person.mode in {"armed", "transition", "suspected", "confirmed", "suspended"} and result["reason"] != "armed":
                    checks = (("rotation", "torso_angle_degrees", self.settings["horizontal_angle_degrees"], False),
                              ("descent", "shoulder_drop_ratio", self.settings["min_shoulder_drop_ratio"], False))
                    for name, key, threshold, upper in checks:
                        if evidence[key] < threshold:
                            unmet.append(name)
                    if person.mode == "armed" and evidence["drop_speed_ratio"] < self.settings["min_drop_speed_ratio"]:
                        unmet.append("speed")
                    for name, key, threshold in (("body_height", "body_height_ratio", self.settings["max_body_height_ratio"]),
                            ("box_height", "box_height_ratio", self.settings["max_box_height_ratio"]),
                            ("lower_body", "lower_body_vertical_ratio", self.settings["max_lower_body_vertical_ratio"])):
                        if evidence[key] > threshold and not (name == "lower_body" and person.mode in {"confirmed", "suspended"}):
                            unmet.append(name)
                    if evidence["horizontal_span_ratio"] < self.settings["min_horizontal_span_ratio"]:
                        unmet.append("horizontal_span")
                    if person.mode == "suspected":
                        if evidence["supported_seconds"] + 1e-9 < self.settings["horizontal_seconds"]:
                            unmet.append("support_duration")
                        if person.supported_count < self.settings["min_observations"]:
                            unmet.append("observations")
                if self.settings["person_down_enabled"] and person.event is None:
                    down = self._down_evidence(pose)
                    for name, field, threshold, minimum in self._down_gates():
                        if (down[field] < threshold if minimum else down[field] > threshold):
                            unmet.append(name)
                    if result["reason"] == "down_collecting":
                        unmet.append("down_duration")
        if person is not None and observed is not None:
            for name, since in (("upright_progress_seconds", person.upright_since),
                    ("transition_progress_seconds", person.onset_at if person.mode in {"transition", "suspected", "confirmed", "suspended"} else None),
                    ("support_progress_seconds", person.support_since),
                    ("person_down_progress_seconds", person.down_since)):
                result[name] = max(0., min(300., observed - since)) if since is not None else 0.
            for name in DIAGNOSTIC_NUMBERS:
                if name in person.diagnostic_evidence:
                    value = _number(person.diagnostic_evidence[name])
                    if value is not None:
                        result[name] = value
        reason_condition = {"gap": "gap", "missingtrack": "missingtrack", "duplicate_track": "duplicate_track",
                            "frame_age": "frame_age", "frame_time": "frame_time", "out_of_order": "frame_time",
                            "transition_timeout": "transition_deadline"}.get(result["reason"])
        if reason_condition and reason_condition not in unmet:
            unmet.insert(0, reason_condition)
        result["unmet_conditions"] = tuple(condition for condition in unmet if condition in DIAGNOSTIC_CONDITIONS)[:8]
        return result

    def _pose(self, row, image_size):
        try:
            width, height = map(float, image_size)
            box = tuple(float(value) for value in row["bbox"])
            points = tuple(tuple(float(value) for value in point) for point in row["keypoints"])
            confidence = _number(row.get("confidence"))
            if (not all(math.isfinite(value) and value > 0 for value in (width, height))
                    or len(box) != 4 or not all(map(math.isfinite, box))
                    or box[2] <= box[0] or box[3] <= box[1]
                    or len(points) != 17 or any(len(point) != 3 for point in points)
                    or confidence is None or confidence < self.settings["min_detection_confidence"]):
                return None
            def usable(index):
                x, y, score = points[index]
                return (all(map(math.isfinite, points[index])) and 0 <= x < width
                        and 0 <= y < height and self.settings["keypoint_confidence"] <= score <= 1)
            if not all(usable(index) for index in (5, 6, 11, 12)):
                return None
            ankles = [points[index] for index in (15, 16) if usable(index)]
            if not ankles:
                return None
            shoulder = ((points[5][0] + points[6][0]) / 2, (points[5][1] + points[6][1]) / 2)
            hip = ((points[11][0] + points[12][0]) / 2, (points[11][1] + points[12][1]) / 2)
            ankle = (sum(p[0] for p in ankles) / len(ankles), sum(p[1] for p in ankles) / len(ankles))
            torso = math.hypot(hip[0] - shoulder[0], hip[1] - shoulder[1])
            if torso < 10:
                return None
            joints = [points[index] for index in (5, 6, 11, 12)] + ankles
            # Knees need not be straight: curled falls can retain a horizontal
            # torso and collapsed lower-body vertical extent.
            return {"shoulder_y": shoulder[1], "hip_y": hip[1], "ankle_y": ankle[1],
                    "torso_angle": math.degrees(math.atan2(abs(hip[0] - shoulder[0]), abs(hip[1] - shoulder[1]))),
                    "leg_angle": math.degrees(math.atan2(abs(ankle[0] - hip[0]), abs(ankle[1] - hip[1]))),
                    "body_height": max(p[1] for p in joints) - min(p[1] for p in joints),
                    "body_width": max(p[0] for p in joints) - min(p[0] for p in joints),
                    "lower_vertical": max(abs(p[1] - hip[1]) for p in ankles),
                    "box_height": box[3] - box[1], "bbox": box}
        except (ValueError, TypeError, KeyError, OverflowError):
            return None

    def _is_upright(self, pose):
        s = self.settings
        return (pose["torso_angle"] <= s["upright_angle_degrees"]
                and pose["leg_angle"] <= s["upright_leg_angle_degrees"]
                and pose["shoulder_y"] < pose["hip_y"] < pose["ankle_y"]
                and pose["body_height"] >= s["min_body_height_pixels"])

    def _upright(self, person, pose, timestamp):
        if person.mode in {"transition", "suspected", "confirmed", "suspended"}:
            person.interrupt()
        if person.upright_since is None:
            person.upright_since = timestamp
        person.upright_count += 1
        person.upright_samples.append(pose)
        needed = self.settings["recovery_seconds"] if person.mode == "blocked" else self.settings["upright_seconds"]
        if (timestamp - person.upright_since + 1e-9 < needed
                or person.upright_count < self.settings["min_observations"]):
            person.diagnostic_reason = "upright_collecting"
            return
        person.mode = "armed"
        person.last_upright = timestamp
        person.baseline = {name: median(sample[name] for sample in person.upright_samples)
                           for name in ("body_height", "box_height", "shoulder_y")}
        person.onset_at = person.confirmed_at = person.episode_id = person.event = None
        person.last_supported = None
        person.support_since = None
        person.supported_count = 0
        person.diagnostic_reason = "armed"
        person.kind = None
        person.down_since = None
        person.down_count = 0

    def _down_evidence(self, pose):
        box = pose["bbox"]
        return {"torso_angle_degrees": pose["torso_angle"], "leg_angle_degrees": pose["leg_angle"],
                "body_aspect": pose["body_width"] / max(pose["body_height"], 1.),
                "box_aspect": (box[2] - box[0]) / max(pose["box_height"], 1.),
                "lower_body_ratio": pose["lower_vertical"] / max(pose["body_width"], 1.),
                "body_span_pixels": pose["body_width"]}

    def _down_gates(self):
        s = self.settings
        return (("rotation", "torso_angle_degrees", s["horizontal_angle_degrees"], True),
                ("down_leg_angle", "leg_angle_degrees", s["person_down_min_leg_angle_degrees"], True),
                ("down_body_aspect", "body_aspect", s["person_down_min_body_aspect"], True),
                ("down_box_aspect", "box_aspect", s["person_down_min_box_aspect"], True),
                ("down_lower_body", "lower_body_ratio", s["person_down_max_lower_body_ratio"], False),
                ("down_body_span", "body_span_pixels", s["person_down_min_body_span_pixels"], True))

    def _is_down(self, pose):
        evidence = self._down_evidence(pose)
        return all(evidence[field] >= threshold if minimum else evidence[field] <= threshold
                   for _, field, threshold, minimum in self._down_gates())

    def _metadata(self, person, timestamp, evidence):
        return {"state": person.mode, "kind": person.kind or "fall", "episode_id": person.episode_id,
                "onset_at": person.onset_at, "confirmed_at": person.confirmed_at,
                "observed_at": timestamp, "evidence": evidence, "event": deepcopy(person.event)}

    def _freeze_event(self, person, row, pose, timestamp, evidence):
        gid = published_global_id(row)
        if not isinstance(gid, str):
            gid = None
        track, segment = _local_key(row)
        person.confirmed_at = timestamp
        person.event = {"track_id": track, "segment": segment, "global_id": gid, "kind": person.kind,
                        "onset_at": person.onset_at, "confirmed_at": timestamp,
                        "bbox": pose["bbox"], "evidence": dict(evidence)}

    def _person_down(self, person, row, pose, timestamp, fall):
        if not self.settings["person_down_enabled"] or person.event is not None:
            return fall
        if not self._is_down(pose):
            person.down_since = None
            person.down_count = 0
            return fall
        if person.down_since is None:
            person.down_since = timestamp
        person.down_count += 1
        evidence = self._down_evidence(pose)
        evidence["supported_seconds"] = timestamp - person.down_since
        if (evidence["supported_seconds"] + 1e-9 < self.settings["person_down_seconds"]
                or person.down_count < self.settings["min_observations"]):
            if fall is None:
                person.diagnostic_reason = "down_collecting"
                person.diagnostic_evidence = evidence
            return fall
        person.mode, person.kind = "confirmed", "person_down"
        person.episode_id = uuid4().hex
        person.onset_at = person.support_since = person.down_since
        person.last_supported = timestamp
        person.supported_count = person.down_count
        self._freeze_event(person, row, pose, timestamp, evidence)
        person.diagnostic_reason, person.diagnostic_evidence = "confirmed", evidence
        return self._metadata(person, timestamp, evidence)

    def _evidence(self, person, pose, timestamp):
        baseline = person.baseline
        body_height = baseline["body_height"]
        elapsed = timestamp - person.last_upright
        drop = (pose["shoulder_y"] - baseline["shoulder_y"]) / body_height
        return {"torso_angle_degrees": pose["torso_angle"], "shoulder_drop_ratio": drop,
                "drop_speed_ratio": drop / elapsed if elapsed > 0 else 0.,
                "body_height_ratio": pose["body_height"] / body_height,
                "box_height_ratio": pose["box_height"] / baseline["box_height"],
                "lower_body_vertical_ratio": pose["lower_vertical"] / body_height,
                "horizontal_span_ratio": pose["body_width"] / body_height,
                "supported_seconds": 0. if person.support_since is None else timestamp - person.support_since}

    def _horizontal(self, evidence, *, continuation=False):
        s = self.settings
        return (evidence["torso_angle_degrees"] >= s["horizontal_angle_degrees"]
                and evidence["shoulder_drop_ratio"] >= s["min_shoulder_drop_ratio"]
                and evidence["body_height_ratio"] <= s["max_body_height_ratio"]
                and evidence["box_height_ratio"] <= s["max_box_height_ratio"]
                # Once a fall has been confirmed, moving a knee does not undo
                # that episode. Fresh horizontal torso, descent, whole-body
                # collapse and box/span evidence must still support every row.
                and (continuation or evidence["lower_body_vertical_ratio"] <= s["max_lower_body_vertical_ratio"])
                and evidence["horizontal_span_ratio"] >= s["min_horizontal_span_ratio"])

    def _step(self, person, row, pose, timestamp):
        person.diagnostic_evidence = {}
        if self._is_upright(pose):
            self._upright(person, pose, timestamp)
            return None
        if person.kind == "person_down" and person.event is not None and person.mode in {"confirmed", "suspended"}:
            if not self._is_down(pose):
                person.interrupt("posture_changed")
                return None
            person.mode, person.diagnostic_reason = "confirmed", "confirmed"
            person.last_supported = timestamp
            evidence = self._down_evidence(pose)
            evidence["supported_seconds"] = timestamp - person.onset_at
            person.diagnostic_evidence = evidence
            return self._metadata(person, timestamp, evidence)
        person.upright_since = None
        person.upright_count = 0
        person.upright_samples.clear()
        if person.mode not in {"armed", "transition", "suspected", "confirmed", "suspended"} or person.baseline is None:
            return None
        evidence = self._evidence(person, pose, timestamp)
        person.diagnostic_evidence = evidence
        supported = self._horizontal(evidence, continuation=person.mode in {"confirmed", "suspended"})
        if person.mode == "armed":
            elapsed = timestamp - person.last_upright
            if elapsed > self.settings["max_transition_seconds"]:
                person.interrupt("transition_timeout")
                return None
            # Observe the fall motion separately from the settled posture:
            # ankles can be raised during impact. Both stages require actual
            # confident joints; neither a wide box nor missing pose is evidence.
            if evidence["torso_angle_degrees"] < self.settings["horizontal_angle_degrees"]:
                person.diagnostic_reason = "wait_rotation"
                return None
            if evidence["shoulder_drop_ratio"] < self.settings["min_shoulder_drop_ratio"]:
                person.diagnostic_reason = "wait_descent"
                return None
            if evidence["drop_speed_ratio"] < self.settings["min_drop_speed_ratio"]:
                person.diagnostic_reason = "wait_speed"
                return None
            person.mode = "transition"
            person.kind = "fall"
            person.onset_at = timestamp
            person.episode_id = uuid4().hex
            person.supported_count = 0
        if person.mode in {"transition", "suspected"}:
            if timestamp - person.onset_at > self.settings["max_transition_seconds"]:
                person.interrupt("transition_timeout")
                return None
            if not supported:
                person.mode = "transition"
                person.support_since = None
                person.supported_count = 0
                person.diagnostic_reason = "settling"
                return None
            if person.support_since is None:
                person.support_since = timestamp
                evidence["supported_seconds"] = 0.
            person.mode = "suspected"
        elif not supported:
            person.interrupt("posture_changed")
            return None
        elif person.mode == "suspended":
            person.mode = "confirmed"
        person.supported_count += 1
        person.last_supported = timestamp
        if (person.mode == "suspected"
                and evidence["supported_seconds"] + 1e-9 >= self.settings["horizontal_seconds"]
                and person.supported_count >= self.settings["min_observations"]):
            person.mode = "confirmed"
            self._freeze_event(person, row, pose, timestamp, evidence)
        person.diagnostic_reason = "confirmed" if person.mode == "confirmed" else "confirming"
        return self._metadata(person, timestamp, evidence)

    def update(self, camera_id, session, sequence, timestamp, rows, image_size, *, now=None):
        output = tuple({key: value for key, value in row.items() if key not in {"fall", "fall_diagnostic"}} for row in rows)
        camera, session = str(camera_id), str(session)
        current, captured, seq = _number(self._clock() if now is None else now), _number(timestamp), _number(sequence)
        if (current is None or captured is None or seq is None or seq < 0 or seq != int(seq)
                or captured < 0 or captured > current):
            for row in output:
                row["fall_diagnostic"] = self._diagnostic(row, None, None, timestamp, image_size, reason="frame_time")
            return output
        for key, person in tuple(self._people.items()):
            if current - person.last_seen > self.settings["state_ttl_seconds"]:
                del self._people[key]
        previous = self._cameras.get(camera)
        if previous is not None and previous[0] == session and (seq <= previous[1] or captured <= previous[2]):
            for row in output:
                row["fall_diagnostic"] = self._diagnostic(row, None, None, timestamp, image_size, reason="out_of_order")
            return output
        if current - captured > self.settings["max_frame_age_seconds"]:
            self._interrupt_camera(camera)
            for row in output:
                row["fall_diagnostic"] = self._diagnostic(row, None, None, timestamp, image_size, reason="frame_age")
            return output
        if previous is not None and previous[0] != session:
            self.reset(camera)
        elif previous is not None and captured - previous[2] > self.settings["max_gap_seconds"]:
            self._interrupt_camera(camera)
        self._cameras[camera] = session, int(seq), captured
        self._cameras.move_to_end(camera)
        while len(self._cameras) > 64:
            self.reset(next(iter(self._cameras)))
        local_keys = [_local_key(row) for row in output]
        counts = {}
        for key in local_keys:
            counts[key] = counts.get(key, 0) + 1
        visible = {key for key in local_keys if key is not None and counts[key] == 1}
        for key, person in self._people.items():
            if key[:2] == (camera, session) and key[2:] not in visible:
                if counts.get(key[2:], 0) > 1:
                    person.interrupt("duplicate_track")
                else:
                    person.suspend()
        for row, local_key in zip(output, local_keys):
            if local_key is None or counts[local_key] != 1:
                row["fall_diagnostic"] = self._diagnostic(row, None, None, timestamp, image_size,
                    reason="invalid_track" if local_key is None else "duplicate_track")
                continue
            key = (camera, session, *local_key)
            person = self._people.get(key)
            if person is None:
                person = self._people[key] = _Person(captured)
            elif captured - person.last_seen > self.settings["max_gap_seconds"]:
                person.interrupt("gap")
            if (person.mode in {"armed", "transition", "suspected"} and person.last_pose is not None
                    and captured - person.last_pose > self.settings["max_gap_seconds"]):
                person.interrupt("gap")
            if (person.mode == "suspended" and (person.last_supported is None
                    or captured - person.last_supported > self.settings["max_gap_seconds"])):
                person.interrupt("gap")
            person.last_seen = captured
            self._people.move_to_end(key)
            pose = self._pose(row, image_size)
            if pose is None:
                person.diagnostic_evidence = {}
                person.down_since = None
                person.down_count = 0
                if person.mode == "armed":
                    # Keep recent upright history only while the same detected
                    # local encounter remains present. Its deadline never moves.
                    person.upright_since = None
                    person.upright_count = 0
                    person.upright_samples.clear()
                elif person.mode in {"transition", "suspected"}:
                    person.mode = "transition"
                    person.support_since = None
                    person.supported_count = 0
                else:
                    person.suspend("unarmed")
                row["fall_diagnostic"] = self._diagnostic(row, None, person, captured, image_size)
                continue
            person.last_pose = captured
            fall = self._step(person, row, pose, captured)
            fall = self._person_down(person, row, pose, captured, fall)
            if fall is not None:
                row["fall"] = fall
            row["fall_diagnostic"] = self._diagnostic(row, pose, person, captured, image_size)
        while len(self._people) > self.settings["max_states"]:
            self._people.popitem(last=False)
        return output
