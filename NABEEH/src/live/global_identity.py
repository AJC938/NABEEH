"""Conservative, shared DIFFER identity decisions for independent live cameras.

The service supplies fresh, human-verified crop cohorts. This module performs no
camera, model or UI work. It borrows SENTRY's joint assignment and keeps local
encounters separate from accepted people. Uncertainty never consumes an ID.
All timestamps are Unix seconds; logical track keys must be unique per encounter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import math
from typing import Any, Protocol

import numpy as np

from .crowd_assignment import assign_identities


TrackKey = tuple[str, str]
BBox = tuple[float, float, float, float]


class Store(Protocol):
    def records(self) -> dict[str, dict]: ...
    def create_identity(self, vector: np.ndarray, templates: list[np.ndarray], last_seen: dict) -> str: ...
    def update_identity(self, gid: str, templates: list[np.ndarray], last_seen: dict) -> None: ...
    def record_sighting(self, gid: str, key: TrackKey, camera_id: str, timestamp: float,
                        bbox: BBox | None, confidence: float | None) -> None: ...
    def people(self, query: str = "") -> list[dict]: ...


@dataclass(frozen=True)
class Evidence:
    key: TrackKey
    timestamp: float
    vectors: np.ndarray
    version: int
    bbox: BBox | None = None
    # A recent tracking interruption can be a returning known person even if
    # its next clean appearance is temporarily below the gallery threshold.
    # Such evidence may recover an existing ID, but cannot create a new one.
    allow_new: bool = True
    capture_times: tuple[float, ...] = ()


@dataclass(frozen=True)
class Decision:
    key: TrackKey
    global_id: str | None
    state: str
    similarity: float | None = None
    margin: float | None = None
    observations: int = 0
    reason: str = ""
    version: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _vector(value: Any, dim: int) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (dim,) or not np.all(np.isfinite(vector)):
        raise ValueError("Identity vector has an invalid shape or non-finite values.")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("Identity vector is empty.")
    return vector / norm


def _bbox(value: Any) -> BBox | None:
    if value is None:
        return None
    values = tuple(float(item) for item in value)
    if (len(values) != 4 or not all(math.isfinite(item) for item in values)
            or values[2] <= values[0] or values[3] <= values[1]):
        raise ValueError("Identity bounding box is invalid.")
    return values


def camera_relationships(cameras, supplied: Any) -> dict[str, dict[str, str]]:
    if not isinstance(supplied, dict):
        raise ValueError("Camera relationships must be a mapping.")
    result = {camera: {other: "non_overlapping" for other in cameras if other != camera}
              for camera in cameras}
    explicit = {}
    for source, destinations in supplied.items():
        if source not in result or not isinstance(destinations, dict):
            raise ValueError("Camera relationship names must refer to configured cameras.")
        for destination, mode in destinations.items():
            if (destination not in result or destination == source
                    or mode not in ("overlapping", "non_overlapping")):
                raise ValueError("Camera relationship pair or mode is invalid.")
            explicit[(source, destination)] = mode
    for (source, destination), mode in explicit.items():
        if explicit.get((destination, source), mode) != mode:
            raise ValueError("Camera relationships must be symmetric.")
        result[source][destination] = result[destination][source] = mode
    return result

def mutual_crop_support(left, left_mean, right, right_mean, threshold, minimum, latest_left, latest_right):
    return bool(float(left_mean @ right_mean) >= threshold
                and (not latest_left or float(left[-1] @ right_mean) >= threshold)
                and (not latest_right or float(right[-1] @ left_mean) >= threshold)
                and np.count_nonzero(left @ right_mean >= threshold) >= minimum
                and np.count_nonzero(right @ left_mean >= threshold) >= minimum)


class Coordinator:
    """Single-owner identity state, called only from the evidence service thread.

    Model-specific defaults reflect the existing local DIFFER calibration, not
    OSNet thresholds. Their accuracy still requires physical-camera validation.
    The store owns durable number allocation; only accepted profiles reach it.
    """

    def __init__(self, store: Store, camera_ids: list[str], settings: dict | None = None):
        self.store = store
        self.cameras = tuple(dict.fromkeys(str(camera) for camera in camera_ids))
        if not self.cameras:
            raise ValueError("At least one camera is required.")
        self.settings = dict(settings or {})
        self.dim = int(self.settings.get("vector_dim", 1024))
        self.match = float(self.settings.get("match_min_similarity", 0.82))
        self.uncertain = float(self.settings.get("new_max_similarity", self.settings.get("uncertain_min_similarity", 0.80)))
        self.cohort_min = float(self.settings.get("cohort_min_similarity", 0.82))
        self.margin = float(self.settings.get("assignment_margin", 0.08))
        self.min_obs = int(self.settings.get("min_observations", 3))
        self.max_templates = int(self.settings.get("template_limit", self.settings.get("gallery_template_limit", 8)))
        self.grace = float(self.settings.get("missing_grace_seconds", 0.5))
        self.skew = float(self.settings.get("handoff_clock_skew_seconds", 15.0))
        self.minimum = float(self.settings.get("min_transition_seconds", 0.0))
        self.maximum = float(self.settings.get("max_transition_seconds", 900.0))
        self.same_camera_maximum = float(self.settings.get("same_camera_reentry_seconds", 900.0))
        self.overlap_profile_ttl = float(self.settings.get("overlap_profile_ttl_seconds", 8.0))
        self.recovery_profile_ttl = float(self.settings.get("recovery_profile_ttl_seconds", 15.0))
        self.recovery_profile_limit = int(self.settings.get("recovery_profile_limit", 512))
        if (self.dim < 1 or self.min_obs < 3 or self.max_templates < 1
                or self.recovery_profile_limit < 1
                or not -1 <= self.uncertain <= self.match <= 1
                or not -1 <= self.cohort_min <= 1
                or not all(math.isfinite(item) and item >= 0 for item in (
                    self.margin, self.grace, self.skew, self.minimum, self.maximum,
                    self.same_camera_maximum, self.overlap_profile_ttl, self.recovery_profile_ttl))
                or self.minimum > self.maximum):
            raise ValueError("Invalid identity settings.")
        transitions = self.settings.get("transitions")
        self.transitions = ({camera: set(self.cameras) - {camera} for camera in self.cameras}
                            if transitions is None else {camera: set(transitions.get(camera, [])) for camera in self.cameras})
        self.relationships = camera_relationships(self.cameras, self.settings.get("camera_relationships", {}))
        self._visible = {camera: set() for camera in self.cameras}
        self._watermarks = {camera: float("-inf") for camera in self.cameras}
        self._unavailable: set[str] = set()
        self._last_seen: dict[TrackKey, dict] = {}
        self._first_seen: dict[TrackKey, float] = {}
        self._decisions: dict[TrackKey, Decision] = {}
        self._owners: dict[TrackKey, str] = {}
        self._versions: dict[TrackKey, int] = {}
        self._waiting: dict[TrackKey, tuple[str, int, float]] = {}
        self._quarantined: set[TrackKey] = set()
        self._records: dict[str, dict] = {}
        self._accepted_profiles: dict[TrackKey, tuple[str, Evidence, np.ndarray]] = {}
        # Recent recovery appearances can arrive in a different model batch
        # from another view. They defer enrollment only; they never assign IDs.
        self._recovery_profiles: dict[TrackKey, tuple[Evidence, np.ndarray]] = {}
        self._recovery_clock = float("-inf")
        self._closed = False
        for gid, saved in store.records().items():
            anchor = _vector(saved.get("anchor", saved.get("vector")), self.dim)
            templates = [_vector(value, self.dim) for value in saved.get("templates", [])]
            self._records[gid] = {"anchor": anchor.copy(), "templates": [anchor.copy()] + [
                item.copy() for item in templates if float(np.dot(item, anchor)) < 0.99999],
                "last_seen": dict(saved["last_seen"]), "restored": True}
            self._records[gid]["templates"] = self._records[gid]["templates"][:self.max_templates]

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Identity coordinator is closed.")

    def overlaps(self, left: str, right: str) -> bool:
        return left != right and self.relationships.get(left, {}).get(right) == "overlapping"

    def _check_camera(self, camera_id: str) -> None:
        if camera_id not in self._visible:
            raise ValueError("Unknown identity camera.")

    def observe(self, camera_id: str, timestamp: float, tracks: dict[str, BBox], available: bool = True) -> None:
        self._check_open()
        self._check_camera(camera_id)
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("Identity timestamp must be finite.")
        if not available:
            self.mark_unavailable(camera_id)
            return
        # Delayed inference cannot release current people or move their location
        # backwards. A reconnect must provide a new logical track segment.
        if timestamp < self._watermarks[camera_id]:
            return
        boxes = {str(segment): _bbox(box) for segment, box in tracks.items()}
        self._unavailable.discard(camera_id)
        self._watermarks[camera_id] = timestamp
        self._visible[camera_id] = set(boxes)
        for segment, box in boxes.items():
            key = camera_id, segment
            self._first_seen.setdefault(key, timestamp)
            latest = {"camera_id": camera_id, "timestamp": timestamp, "bbox": box}
            self._last_seen[key] = latest
            # Raw tracker visibility is not identity evidence. Last-known
            # location advances only after a fresh accepted DIFFER cohort.

    def mark_unavailable(self, camera_id: str) -> None:
        self._check_open()
        self._check_camera(camera_id)
        # A failed stream provides no evidence of departure. Keep ownership.
        self._unavailable.add(camera_id)

    def _occupied(self, key: TrackKey) -> bool:
        if key in self._quarantined:
            return False
        camera, segment = key
        latest = self._last_seen.get(key)
        return bool(latest is not None and (segment in self._visible[camera]
                    or self._watermarks[camera] - latest["timestamp"] <= self.grace))

    def _blockers(self, gid: str, key: TrackKey) -> list[TrackKey]:
        # Shared ownership is pairwise: A overlaps B and B overlaps C does not
        # imply that A overlaps C. Same-camera ownership is always exclusive.
        return [owner for owner, value in self._owners.items()
                if value == gid and owner != key and self._occupied(owner)
                and not self.overlaps(owner[0], key[0])]

    def _score(self, gid: str, vector: np.ndarray) -> float:
        return max(float(np.dot(vector, item)) for item in self._records[gid]["templates"])

    def _coherent(self, vectors: np.ndarray) -> np.ndarray | None:
        """Return a coherent >=3 crop clique; reject tied incompatible groups.

        Cohorts are small (service cap 5); exhaustive cliques avoid a mixed
        mean inventing an appearance between two people. There are no extra
        embeddings and no averaging across incompatible samples.
        """
        if len(vectors) < self.min_obs:
            return None
        similarities = vectors @ vectors.T
        for size in range(len(vectors), self.min_obs - 1, -1):
            cliques = []
            for indices in itertools.combinations(range(len(vectors)), size):
                block = similarities[np.ix_(indices, indices)]
                if float(np.min(block)) + 1e-6 >= self.cohort_min:
                    cliques.append(indices)
            if not cliques:
                continue
            profiles = [_vector(np.mean(vectors[list(indices)], axis=0), self.dim) for indices in cliques]
            if any(float(np.dot(a, b)) < self.cohort_min for a in profiles for b in profiles):
                return None
            return vectors[list(cliques[0])]
        return None

    def _individual_support(self, gid: str, vectors: np.ndarray, require_latest=False) -> bool:
        scores = [self._score(gid, item) for item in vectors]
        return (sum(score >= self.match for score in scores) >= self.min_obs
                and (not require_latest or scores[-1] >= self.match))

    def _mutual_support(self, left: tuple[Evidence, np.ndarray], right: tuple[Evidence, np.ndarray]) -> bool:
        a, av = left
        b, bv = right
        return mutual_crop_support(a.vectors, av, b.vectors, bv, self.match, self.min_obs,
                                   bool(a.capture_times), bool(b.capture_times))

    def _remember_profile(self, gid: str, evidence: Evidence, vector: np.ndarray) -> None:
        if not any(self.overlaps(evidence.key[0], camera) for camera in self.cameras):
            return
        vectors, profile = evidence.vectors.copy(), vector.copy()
        vectors.setflags(write=False)
        profile.setflags(write=False)
        saved = Evidence(evidence.key, evidence.timestamp, vectors, evidence.version, evidence.bbox,
                         evidence.allow_new, evidence.capture_times)
        self._accepted_profiles[evidence.key] = gid, saved, profile

    def _remember_recovery(self, evidence: Evidence, vector: np.ndarray) -> None:
        if self._recovery_clock - evidence.timestamp > self.recovery_profile_ttl:
            return
        old = self._recovery_profiles.get(evidence.key)
        if old is not None and old[0].timestamp > evidence.timestamp:
            return
        vectors, profile = evidence.vectors.copy(), vector.copy()
        vectors.setflags(write=False)
        profile.setflags(write=False)
        saved = Evidence(evidence.key, evidence.timestamp, vectors, evidence.version, evidence.bbox, False)
        self._recovery_profiles[evidence.key] = saved, profile
        if len(self._recovery_profiles) > self.recovery_profile_limit:
            keep = sorted(self._recovery_profiles, key=lambda key: (
                self._recovery_profiles[key][0].timestamp, key))[-self.recovery_profile_limit:]
            self._recovery_profiles = {key: self._recovery_profiles[key] for key in keep}

    def _recent_recovery_support(self, evidence: Evidence, vector: np.ndarray) -> bool:
        for key, (recent, profile) in self._recovery_profiles.items():
            if key == evidence.key or abs(evidence.timestamp - recent.timestamp) > self.recovery_profile_ttl:
                continue
            # Near-match ambiguity is sufficient to defer NEW. Actual ID
            # recovery still uses the unchanged, stronger matching policy.
            if (float(np.dot(vector, profile)) >= self.uncertain
                    and np.count_nonzero(evidence.vectors @ profile >= self.uncertain) >= self.min_obs
                    and np.count_nonzero(recent.vectors @ vector >= self.uncertain) >= self.min_obs):
                return True
        return False

    def clear_recovery(self, camera_id: str | None = None) -> None:
        """Forget transient recovery evidence on a camera/session reset only.

        Ordinary local-track invalidation retains these hints until expiry;
        losing the track is precisely when a new fragment can consume an alias.
        Accepted IDs, appearance templates and history are never changed here.
        """
        self._check_open()
        if camera_id is None:
            self._recovery_profiles.clear()
            self._recovery_clock = float("-inf")
        else:
            self._check_camera(camera_id)
            self._recovery_profiles = {key: value for key, value in self._recovery_profiles.items()
                                       if key[0] != camera_id}

    def _shared_rejections(self, fresh: list[tuple[Evidence, np.ndarray]]) -> set[TrackKey]:
        """Check all proposed shared known claims before any gallery learning.

        Similarity to a common anchor is not transitive. Two incompatible
        incoming views cannot independently claim that anchor. An established
        owner has priority over a contradictory new claimant; its accepted
        history is not revoked by somebody else's resemblance. Recent active
        owner profiles cover claims that arrive in separate inference batches.
        """
        if not any(self.overlaps(a, b) for a in self.cameras for b in self.cameras):
            return set()
        proposed = []
        incoming = []
        for evidence, vector in fresh:
            gid = self._owners.get(evidence.key)
            if gid is None:
                incoming.append((evidence, vector))
            elif self._score(gid, vector) >= self.match and self._individual_support(gid, evidence.vectors, bool(evidence.capture_times)):
                proposed.append((gid, evidence, vector, True))
        gallery = sorted(self._records)
        if incoming:
            scores = np.asarray([[self._score(gid, vector) for gid in gallery] for _, vector in incoming], dtype=np.float64)
            if not gallery:
                scores = np.zeros((len(incoming), 0), dtype=np.float64)
            assignments = self._assign_existing(scores, incoming)
            for (evidence, vector), decision in zip(incoming, assignments):
                if decision["status"] == "MATCH":
                    gid = gallery[decision["candidate"]]
                    if self._individual_support(gid, evidence.vectors, bool(evidence.capture_times)):
                        proposed.append((gid, evidence, vector, False))
        rejected = set()
        for left, right in itertools.combinations(proposed, 2):
            lgid, le, lv, established_left = left
            rgid, re, rv, established_right = right
            if lgid != rgid or not self.overlaps(le.key[0], re.key[0]) or self._mutual_support((le, lv), (re, rv)):
                continue
            if established_left and not established_right:
                rejected.add(re.key)
            elif established_right and not established_left:
                rejected.add(le.key)
            else:
                rejected.update((le.key, re.key))
        fresh_keys = {evidence.key for _, evidence, _, _ in proposed}
        for gid, evidence, vector, _ in proposed:
            for owner, (owned_gid, accepted, profile) in self._accepted_profiles.items():
                if (owned_gid != gid or owner == evidence.key or owner in fresh_keys
                        or not self._occupied(owner) or not self.overlaps(owner[0], evidence.key[0])
                        or abs(evidence.timestamp - accepted.timestamp) > self.overlap_profile_ttl):
                    continue
                if not self._mutual_support((evidence, vector), (accepted, profile)):
                    rejected.add(evidence.key)
        # Keep transient accepted cohorts bounded after encounters end. Durable
        # appearance templates and location history remain in the catalogue.
        now = max((evidence.timestamp for evidence, _ in fresh), default=float("-inf"))
        for key, (_, accepted, _) in list(self._accepted_profiles.items()):
            if not self._occupied(key) and now - accepted.timestamp > self.overlap_profile_ttl:
                del self._accepted_profiles[key]
        return rejected

    def _assign_existing(self, scores: np.ndarray, incoming: list) -> list[dict]:
        """One identity per camera; share only inside explicit overlap cliques.

        Independent competition components can be solved separately. A clique
        of overlapping cameras has one independent identity slot per camera.
        Mixed topology components retain the original global exclusive solver,
        conservatively withholding labels instead of inventing transitive
        overlap or selecting an arbitrary pair of competing physical areas.
        """
        if not any(self.overlaps(a[0].key[0], b[0].key[0]) for a in incoming for b in incoming):
            return assign_identities(scores, self.match, self.uncertain, self.margin)
        rows = len(incoming)
        plausible = np.isfinite(scores) & (scores >= self.uncertain)
        unseen = set(range(rows))
        decisions = [None] * rows
        while unseen:
            component = {min(unseen)}
            pending = list(component)
            while pending:
                row = pending.pop()
                columns = plausible[row]
                linked = {other for other in unseen if np.any(plausible[other] & columns)} - component
                component.update(linked)
                pending.extend(linked)
            unseen.difference_update(component)
            cameras = {incoming[row][0].key[0] for row in component}
            clique = all(left == right or self.overlaps(left, right) for left in cameras for right in cameras)
            groups = ([[row for row in sorted(component) if incoming[row][0].key[0] == camera]
                       for camera in sorted(cameras)] if clique else [sorted(component)])
            for indices in groups:
                results = assign_identities(scores[indices], self.match, self.uncertain, self.margin)
                for row, decision in zip(indices, results):
                    decisions[row] = decision
        return decisions

    def _new_groups(self, incoming: list, assignments: list[dict], fresh: list) -> list[list[int]]:
        """Coherent mutual overlap bootstraps, plus safe singleton new people.

        A new row's strong resemblance to any fresh known/uncertain companion
        prevents NEW: resemblance to a newly observed profile cannot bypass a
        failed direct gallery match. Near-threshold overlapping views wait for
        more evidence instead of consuming two anonymous identity numbers.
        """
        eligible = {row for row, decision in enumerate(assignments) if decision["status"] == "NO_MATCH"}
        indices = {evidence.key: row for row, (evidence, _) in enumerate(incoming)}
        neighbours = {row: [] for row in eligible}
        edges = {row: set() for row in eligible}
        for row in eligible:
            evidence, vector = incoming[row]
            for other_evidence, other_vector in fresh:
                if other_evidence.key == evidence.key:
                    continue
                score = float(np.dot(vector, other_vector))
                threshold = self.uncertain if self.overlaps(evidence.key[0], other_evidence.key[0]) else self.match
                if score >= threshold:
                    neighbours[row].append((other_evidence.key, score))
            for other in eligible:
                if other <= row:
                    continue
                other_evidence, other_vector = incoming[other]
                score = float(np.dot(vector, other_vector))
                if not self.overlaps(evidence.key[0], other_evidence.key[0]) or score < self.match:
                    continue
                # Both profiles need support from actual individual crops.
                if (np.count_nonzero(evidence.vectors @ other_vector >= self.match) < self.min_obs
                        or np.count_nonzero(other_evidence.vectors @ vector >= self.match) < self.min_obs):
                    continue
                alternatives_left = [float(np.dot(vector, value)) for candidate, value in fresh
                                     if candidate.key != other_evidence.key and candidate.key[0] == other_evidence.key[0]]
                alternatives_right = [float(np.dot(other_vector, value)) for candidate, value in fresh
                                      if candidate.key != evidence.key and candidate.key[0] == evidence.key[0]]
                alternatives = [value for value in alternatives_left + alternatives_right if value >= self.uncertain]
                if alternatives and score - max(alternatives) + 1e-6 < self.margin:
                    continue
                edges[row].add(other)
                edges[other].add(row)
        groups = []
        unseen = set(eligible)
        while unseen:
            component = {min(unseen)}
            pending = list(component)
            while pending:
                row = pending.pop()
                linked = edges[row] - component
                component.update(linked)
                pending.extend(linked)
            unseen.difference_update(component)
            if len(component) == 1:
                row = next(iter(component))
                if not neighbours[row]:
                    groups.append([row])
                continue
            cameras = [incoming[row][0].key[0] for row in component]
            clique = len(cameras) == len(set(cameras)) and all(
                right in edges[left] for left in component for right in component if left != right)
            if not clique:
                continue
            blocked = any(
                (indices.get(key) not in eligible)
                or (indices.get(key) not in component and not self.overlaps(incoming[row][0].key[0], key[0]))
                for row in component for key, score in neighbours[row] if score >= self.match)
            if not blocked:
                groups.append(sorted(component, key=lambda row: incoming[row][0].key))
        return sorted(groups, key=lambda group: incoming[group[0]][0].key)

    def _timing(self, gid: str, evidence: Evidence) -> tuple[bool, str]:
        record = self._records[gid]
        latest = record["last_seen"]
        source, destination = latest["camera_id"], evidence.key[0]
        dt = evidence.timestamp - float(latest["timestamp"])
        overlapping = self.overlaps(source, destination)
        if source != destination and not overlapping and destination not in self.transitions.get(source, set()):
            return False, "The last known camera has no allowed transition to this camera."
        if record.get("restored"):
            # Historical sessions provide appearance anchors, not current
            # occupancy. Local track numbers and ownership are never restored.
            return True, "Historical gallery appearance."
        if overlapping:
            # Different views have unrelated pixel coordinate systems. Their
            # fresh evidence may complete slightly out of order; never apply
            # same-camera geometry or a source-departure requirement here.
            return (-self.skew <= dt <= self.maximum,
                    "Valid overlapping camera sighting." if -self.skew <= dt <= self.maximum
                    else "Overlapping appearance is outside the allowed timestamp window.")
        limit = self.same_camera_maximum if source == destination else self.maximum
        minimum = 0.0 if source == destination else self.minimum
        if not minimum <= dt <= limit:
            return False, "Known appearance is outside the allowed travel time."
        a, b = latest.get("bbox"), evidence.bbox
        if source == destination and dt <= 2.0 and a is not None and b is not None:
            a, b = np.asarray(a), np.asarray(b)
            distance = float(np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2))
            height = max(a[3] - a[1], b[3] - b[1], 1.0)
            if distance > height * (1.5 + 1.5 * dt):
                return False, "Same-camera fragment would require an implausible position jump."
        return True, "Valid camera transition."

    def _ready(self, evidence: Evidence) -> bool:
        # Freeze chronological identity creation until every possible source
        # has processed beyond the arrival. Offline/unavailable source streams
        # are treated separately by ownership blocking, never as empty views.
        for source in self.cameras:
            if source == evidence.key[0] or evidence.key[0] not in self.transitions.get(source, set()):
                continue
            if self.overlaps(source, evidence.key[0]):
                continue
            if source not in self._unavailable and self._watermarks[source] < evidence.timestamp:
                return False
        return True

    def _decision(self, evidence: Evidence, state: str, reason: str, similarity: float | None = None,
                  margin: float | None = None, gid: str | None = None) -> Decision:
        result = Decision(evidence.key, gid, state, similarity, margin, len(evidence.vectors), reason, evidence.version)
        self._decisions[evidence.key] = result
        return result

    def _templates(self, gid: str, vector: np.ndarray) -> list[np.ndarray]:
        record = self._records[gid]
        values = [item.copy() for item in record["templates"]]
        if max(float(np.dot(vector, item)) for item in values) < 0.995:
            values.append(vector.copy())
        if len(values) > self.max_templates:
            values = [record["anchor"].copy()] + values[-(self.max_templates - 1):] if self.max_templates > 1 else [record["anchor"].copy()]
        return values

    def _touch(self, gid: str, key: TrackKey, latest: dict) -> None:
        record = self._records[gid]
        if float(latest["timestamp"]) >= float(record["last_seen"]["timestamp"]):
            record["last_seen"] = dict(latest)
        # Overlapping cameras may finish fresh cohorts out of timestamp order.
        # Persist every accepted template without moving last-known location
        # backwards; the older sighting still belongs in its camera history.
        self.store.update_identity(gid, record["templates"], record["last_seen"])
        decision = self._decisions.get(key)
        similarity = decision.similarity if decision is not None else None
        similarity = max(0.0, min(1.0, similarity)) if similarity is not None else None
        self.store.record_sighting(gid, key, key[0], float(latest["timestamp"]), latest.get("bbox"), similarity)

    def _accept(self, evidence: Evidence, vector: np.ndarray, gid: str | None,
                similarity: float | None, margin: float | None) -> Decision:
        latest = {"camera_id": evidence.key[0], "timestamp": evidence.timestamp, "bbox": evidence.bbox}
        if gid is None:
            if not evidence.allow_new:
                raise ValueError("Recovery evidence cannot allocate a new identity.")
            gid = self.store.create_identity(vector, [vector], latest)
            self._records[gid] = {"anchor": vector.copy(), "templates": [vector.copy()], "last_seen": latest, "restored": False}
            state, reason = "NEW", "Sufficient clean evidence has no plausible known-person match."
        else:
            record = self._records[gid]
            record["templates"] = self._templates(gid, vector)
            record["restored"] = False
            state, reason = "MATCHED", "Joint DIFFER assignment passed similarity, uniqueness and travel checks."
        self._owners[evidence.key] = gid
        self._waiting.pop(evidence.key, None)
        result = self._decision(evidence, state, reason, similarity, margin, gid)
        self._touch(gid, evidence.key, latest)
        self._remember_profile(gid, evidence, vector)
        return result

    def resolve(self, evidences: list[Evidence]) -> dict[TrackKey, Decision]:
        self._check_open()
        # Validate the whole cohort before changing any accepted state.
        validated: list[tuple[Evidence, np.ndarray | None]] = []
        keys: set[TrackKey] = set()
        for original in evidences:
            key = str(original.key[0]), str(original.key[1])
            self._check_camera(key[0])
            if key in keys:
                raise ValueError("One evidence cohort may contain each logical track only once.")
            keys.add(key)
            timestamp = float(original.timestamp)
            if (not math.isfinite(timestamp) or isinstance(original.version, bool)
                    or int(original.version) != original.version or int(original.version) < 1):
                raise ValueError("Invalid evidence version or timestamp.")
            if not isinstance(original.allow_new, bool):
                raise ValueError("Identity enrollment permission must be a boolean.")
            vectors = np.asarray(original.vectors, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] != self.dim or len(vectors) > 12 or not np.all(np.isfinite(vectors)):
                raise ValueError("Evidence vectors have an invalid shape or non-finite values.")
            norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
            if np.any(norms < 1e-9):
                raise ValueError("Evidence contains an empty vector.")
            vectors = (vectors / np.maximum(norms[:, None], 1e-9)).astype(np.float32)
            times = original.capture_times
            if times and (len(times) != len(vectors) or not all(math.isfinite(ts) for ts in times)
                          or any(b <= a for a, b in zip(times, times[1:])) or times[-1] != timestamp):
                raise ValueError("Incremental evidence requires distinct chronological capture times.")
            evidence = Evidence(key, timestamp, vectors, int(original.version), _bbox(original.bbox),
                                original.allow_new, times)
            coherent = self._coherent(vectors)
            if times and coherent is not None and len(coherent) != len(times):
                coherent = None
            if coherent is not None:
                evidence = Evidence(key, timestamp, coherent, int(original.version), _bbox(original.bbox),
                                    original.allow_new, times)
            vector = _vector(np.mean(coherent, axis=0), self.dim) if coherent is not None else None
            validated.append((evidence, vector))
        output: dict[TrackKey, Decision] = {}
        fresh = []
        for evidence, vector in validated:
            old = self._decisions.get(evidence.key)
            if evidence.version <= self._versions.get(evidence.key, 0):
                if old is not None:
                    output[evidence.key] = old
                continue
            # A source-watermark wait may be retried with this same fresh
            # cohort; it has never entered the identity assignment.
            if evidence.key not in self._owners and not self._ready(evidence):
                output[evidence.key] = self._decision(evidence, "PENDING", "Waiting for other cameras to process this arrival.")
                continue
            self._versions[evidence.key] = evidence.version
            if evidence.key in self._quarantined:
                output[evidence.key] = self._decision(evidence, "QUARANTINED", "This encounter needs a new logical segment.")
            elif len(evidence.vectors) < self.min_obs:
                output[evidence.key] = self._decision(evidence, "PROVISIONAL", "At least three fresh clean crops are required.")
            elif vector is None:
                if evidence.key in self._owners:
                    self.invalidate(evidence.key, "The fresh crop cohort contains incompatible appearances.")
                    output[evidence.key] = self._decision(evidence, "QUARANTINED", "The fresh crop cohort contains incompatible appearances.")
                else:
                    output[evidence.key] = self._decision(evidence, "UNRESOLVED_COHORT", "At least three mutually consistent crop appearances are required.")
            else:
                fresh.append((evidence, vector))
        incoming = []
        if fresh:
            self._recovery_clock = max(self._recovery_clock, max(evidence.timestamp for evidence, _ in fresh))
            self._recovery_profiles = {key: value for key, value in self._recovery_profiles.items()
                                       if self._recovery_clock - value[0].timestamp <= self.recovery_profile_ttl}
            for evidence, vector in fresh:
                if not evidence.allow_new:
                    self._remember_recovery(evidence, vector)
        shared_rejections = self._shared_rejections(fresh)
        # Validate established labels before any template learning. A foreign
        # cohort never overwrites its old person's immutable anchor or history.
        for evidence, vector in fresh:
            if evidence.key in shared_rejections:
                output[evidence.key] = self._decision(evidence, "UNRESOLVED_CONFLICT",
                    "Fresh overlapping views disagree about the same known person; waiting for mutually consistent evidence.")
                continue
            gid = self._owners.get(evidence.key)
            if gid is None:
                incoming.append((evidence, vector))
                continue
            own = self._score(gid, vector)
            others = [(other, self._score(other, vector)) for other in self._records if other != gid]
            foreign, other_score = max(others, key=lambda item: item[1], default=(None, -1.0))
            if (own < self.match or not self._individual_support(gid, evidence.vectors, bool(evidence.capture_times))
                    or other_score - own >= self.margin or self._blockers(gid, evidence.key)):
                self._quarantined.add(evidence.key)
                output[evidence.key] = self._decision(evidence, "QUARANTINED",
                    "Fresh appearance contradicts the accepted identity; confirming a new encounter.", own,
                    own - other_score)
                continue
            result = self._decision(evidence, "CONFIRMED", "Fresh DIFFER evidence agrees with the accepted person.",
                                    own, own - other_score, gid)
            output[evidence.key] = result
            if own - other_score >= self.margin:
                self._records[gid]["templates"] = self._templates(gid, vector)
            self._touch(gid, evidence.key, {"camera_id": evidence.key[0], "timestamp": evidence.timestamp, "bbox": evidence.bbox})
            self._remember_profile(gid, evidence, vector)
        if not incoming:
            return output
        gallery = sorted(self._records)
        scores = np.asarray([[self._score(gid, vector) for gid in gallery] for _, vector in incoming], dtype=np.float64)
        if not gallery:
            scores = np.zeros((len(incoming), 0), dtype=np.float64)
        assignments = self._assign_existing(scores, incoming)
        new_groups = self._new_groups(incoming, assignments, fresh)
        new_rows = set()
        recovery_rows = {row for row, ((evidence, _), assignment) in enumerate(zip(incoming, assignments))
                         if assignment["status"] == "NO_MATCH" and (not evidence.allow_new
                             or self._recent_recovery_support(evidence, incoming[row][1]))}
        recent_conflicts = {row for row, ((evidence, _), assignment) in enumerate(zip(incoming, assignments))
                            if evidence.capture_times and assignment["status"] == "NO_MATCH"
                            and any(self._score(gid, evidence.vectors[-1]) >= self.uncertain for gid in gallery)}
        for group in new_groups:
            # Sharing a newly allocated ID is still enrollment. Withhold the
            # whole overlap group before any write, regardless of row order.
            if any(row in recovery_rows for row in group):
                recovery_rows.update(group)
                continue
            if any(row in recent_conflicts for row in group):
                continue
            gid = None
            for row in group:
                evidence, vector = incoming[row]
                best_score = float(scores[row].max()) if gallery else None
                result = self._accept(evidence, vector, gid, best_score if gid is None else self._score(gid, vector), None)
                gid = result.global_id
                output[evidence.key] = result
                new_rows.add(row)
        for row in recovery_rows:
            self._remember_recovery(*incoming[row])
        for row, ((evidence, vector), assignment) in enumerate(zip(incoming, assignments)):
            if assignment["status"] == "NO_MATCH":
                if row in recovery_rows:
                    output[evidence.key] = self._decision(evidence, "UNRESOLVED_RECOVERY",
                        "Recovering after a tracking interruption; waiting for a confident existing-person match before publishing an ID.",
                        float(scores[row].max()) if gallery else None)
                elif row not in new_rows:
                    output[evidence.key] = self._decision(evidence, "UNRESOLVED_CONFLICT",
                        "Concurrent encounters have plausible competing appearance; waiting for uniquely separated views.",
                        float(scores[row].max()) if gallery else None)
                continue
            if assignment["status"] != "MATCH":
                output[evidence.key] = self._decision(evidence, "UNRESOLVED_" + assignment["status"],
                    "Appearance or alternative assignments remain ambiguous; no identity is published.",
                    assignment["similarity"], assignment["margin"])
                continue
            gid = gallery[assignment["candidate"]]
            if not self._individual_support(gid, evidence.vectors, bool(evidence.capture_times)):
                output[evidence.key] = self._decision(evidence, "UNRESOLVED_COHORT",
                    "The average resembles a known person, but fewer than three individual crops support it.",
                    assignment["similarity"], assignment["margin"])
                continue
            blockers = self._blockers(gid, evidence.key)
            if blockers:
                latest_source = max(float(self._last_seen[key]["timestamp"]) for key in blockers)
                wait_state = "UNRESOLVED_CONFLICT" if any(key[0] == evidence.key[0] for key in blockers) else "WAITING_SOURCE"
                self._waiting[evidence.key] = (gid, evidence.version, latest_source)
                output[evidence.key] = self._decision(evidence, wait_state,
                    "Known appearance is still owned by another active track; waiting for release and fresh evidence.",
                    assignment["similarity"], assignment["margin"])
                continue
            waiting = self._waiting.get(evidence.key)
            if waiting is not None and waiting[0] == gid and (
                    evidence.version <= waiting[1] or (evidence.capture_times or (evidence.timestamp,))[0] < waiting[2]):
                output[evidence.key] = self._decision(evidence, "WAITING_SOURCE",
                    "A new destination crop cohort after source release is required.", assignment["similarity"], assignment["margin"])
                continue
            valid, reason = self._timing(gid, evidence)
            if not valid:
                # Clock-skew tolerance applies only to a prior known occupied
                # match that has since released, with genuinely fresh evidence.
                latest = self._records[gid]["last_seen"]
                dt = evidence.timestamp - float(latest["timestamp"])
                valid = bool(waiting is not None and waiting[0] == gid
                             and -self.skew <= dt < self.minimum
                             and self._last_seen.get(evidence.key, {}).get("timestamp", evidence.timestamp)
                             >= float(latest["timestamp"]) + self.minimum)
            if valid:
                output[evidence.key] = self._accept(evidence, vector, gid, assignment["similarity"], assignment["margin"])
            else:
                output[evidence.key] = self._decision(evidence, "UNRESOLVED_TIMING", reason,
                    assignment["similarity"], assignment["margin"])
        return output

    def resolve_chronological(self, evidences: list[Evidence]) -> dict[TrackKey, Decision]:
        """Resolve earlier encounters before later handoffs, preserving crowds.

        The service may finish several expensive profile jobs at once. Source
        and destination encounters that happened at different times must not
        be treated as simultaneous new people merely because their model work
        completed together. Arrivals within the configured entry window are
        one joint cohort across cameras; a source-watermark wait freezes every
        later cohort rather than allowing premature NEW IDs.
        """
        self._check_open()
        window = float(self.settings.get("arrival_batch_seconds", 0.8))
        if not math.isfinite(window) or window < 0:
            raise ValueError("Arrival batch duration must be finite and non-negative.")
        ordered = sorted(evidences, key=lambda evidence: (
            self._first_seen.get(evidence.key, float(evidence.timestamp)), evidence.timestamp, evidence.key))
        if len({evidence.key for evidence in ordered}) != len(ordered):
            raise ValueError("One evidence cohort may contain each logical track only once.")
        groups = []
        for evidence in ordered:
            entry = self._first_seen.get(evidence.key, float(evidence.timestamp))
            if not groups or entry > groups[-1][0] + window:
                groups.append((entry, []))
            groups[-1][1].append(evidence)
        output = {}
        for _, group in groups:
            if any(e.capture_times and e.key not in self._owners and not self._ready(e) for e in group):
                for evidence in group:
                    if evidence.key not in self._owners:
                        output[evidence.key] = self._decision(evidence, "PENDING",
                            "Waiting for all cameras to process this group of arrivals.")
                break
            decisions = self.resolve(group)
            output.update(decisions)
            if any(decision.state == "PENDING" for decision in decisions.values()):
                break
        return output

    def decision(self, key: TrackKey) -> Decision | None:
        return self._decisions.get(key)

    def invalidate(self, key: TrackKey, reason: str = "This encounter needs fresh identity confirmation.") -> None:
        """Withdraw a live label after a local-tracking hazard, preserving history."""
        self._check_open()
        self._check_camera(key[0])
        self._quarantined.add(key)
        self._accepted_profiles.pop(key, None)
        old = self._decisions.get(key)
        self._decisions[key] = Decision(key, None, "QUARANTINED", observations=old.observations if old else 0,
                                        reason=reason, version=old.version if old else 0)

    def snapshot(self) -> list[dict]:
        people = self.store.people()
        # Encounters accumulate over a session. Group them once instead of
        # scanning that history again for every person in the catalogue.
        active_by_gid: dict[str, set[str]] = {}
        unavailable_gids: set[str] = set()
        latest_by_gid: dict[str, tuple[float, Decision]] = {}
        for key, gid in self._owners.items():
            if not self._occupied(key):
                continue
            if key[0] in self._unavailable:
                unavailable_gids.add(gid)
            else:
                decision = self._decisions.get(key)
                if decision is not None and decision.global_id == gid:
                    active_by_gid.setdefault(gid, set()).add(key[0])
        for key, decision in self._decisions.items():
            gid = self._owners.get(key)
            if gid is None or key in self._quarantined or decision.global_id != gid:
                continue
            timestamp = self._last_seen.get(key, {}).get("timestamp", float("-inf"))
            if gid not in latest_by_gid or timestamp > latest_by_gid[gid][0]:
                latest_by_gid[gid] = (timestamp, decision)
        for person in people:
            gid = person.get("global_id")
            active = sorted(active_by_gid.get(gid, ()))
            person["active_cameras"] = active
            person["status"] = "visible" if active else "camera_unavailable" if gid in unavailable_gids else "last_seen"
            if gid in latest_by_gid:
                person["decision"] = latest_by_gid[gid][1].to_dict()
        return people

    def close(self) -> None:
        # The service that owns the store closes it after taking its snapshot.
        self._closed = True
