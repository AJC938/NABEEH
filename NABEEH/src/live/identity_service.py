"""Bounded background appearance evidence for the shared live identity catalogue.

The detector submits snapshots without waiting for pose/ReID/DIFFER. Encounters
are scoped to this service session, camera connection and a logical segment.
Crossings and raw tracker reuse retire segments before another label can appear.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import math
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from src import config
from .global_identity import Coordinator, Evidence
from .incremental import Continuity, IncrementalCohort
from .identity_store import IdentityStore, IdentityStoreBusy
from .reid_models import LiveReIDModels
from .detection_geometry import TrackingDetections, occluded_track_ids


@dataclass
class _Segment:
    key: tuple[str, str]
    raw_id: int
    context: tuple
    last_seen: float
    bbox: tuple
    blocked: bool = False
    crops: list = field(default_factory=list)
    last_sample: float = float("-inf")
    last_embedding: float = float("-inf")
    next_embedding: float = float("-inf")
    osnet_vector: np.ndarray | None = None
    version: int = 0
    validated_at: float = float("-inf")
    validated_since: float | None = None
    # These are recovery hints, never labels or appearance-match overrides.
    # Once set, recovery_only survives local replacements until a new camera
    # connection/session. Even expired hints may not turn this track into NEW.
    recovery_only: bool = False
    known_id: str | None = None
    first_seen: float | None = None
    quality: dict = field(default_factory=dict)
    quality_at: float = float("-inf")
    near_keypoint_misses: int = 0
    expired_encodings: int = 0
    last_encoding_seconds: float | None = None
    encoding_target: int = 0
    continuity_check_after: float = float("-inf")
    continuity: Continuity = field(default_factory=Continuity)

    def record_quality(self, quality, timestamp):
        visible = quality.get("visible_keypoints")
        required = quality.get("required_keypoints")
        if (quality.get("reason_code") == "keypoints" and isinstance(visible, int)
                and isinstance(required, int) and 1 <= required - visible <= 2):
            consecutive = self.near_keypoint_misses if 0 < timestamp - self.quality_at <= 1.0 else 0
            self.near_keypoint_misses = min(2, consecutive + 1)
        else:
            self.near_keypoint_misses = 0
        self.quality = dict(quality)
        self.quality_at = timestamp


@dataclass(frozen=True)
class _RecoveryHint:
    context: tuple
    timestamp: float
    bbox: tuple
    known_id: str | None


class GlobalIdentityService:
    def __init__(self, camera_ids, settings=None, *, models_factory=LiveReIDModels,
                 store_factory=IdentityStore, coordinator_factory=Coordinator):
        self.settings = dict(config.load("live_identity") if settings is None else settings)
        self._parallel_differ = self.settings.get("parallel_differ", False)
        if not isinstance(self._parallel_differ, bool):
            raise ValueError("Parallel DIFFER must be enabled with a boolean.")
        self._rolling = None
        collection_window = float(self.settings.get("continuous_evidence_window_seconds", 0))
        if collection_window:
            ttl = float(self.settings.get("validation_ttl_seconds", 8.))
            if not self._parallel_differ or not math.isfinite(collection_window) or not ttl <= collection_window <= 60.:
                raise ValueError("Continuous evidence requires parallel DIFFER and a bounded collection window.")
            self._rolling = IncrementalCohort(collection_window,
                min(1., float(self.settings.get("local_gap_seconds", 1.))),
                int(self.settings.get("minimum_observations", 3)), int(self.settings.get("maximum_observations", 5)),
                int(self.settings.get("max_profiles_per_batch", 4)),
                float(self.settings.get("association", {}).get("cohort_min_similarity", .82)),
                float(self.settings.get("association", {}).get("arrival_batch_seconds", .8)))
        self._deadline_aware_submission = self.settings.get("deadline_aware_submission", False)
        if not isinstance(self._deadline_aware_submission, bool):
            raise ValueError("Deadline-aware submission must be enabled with a boolean.")
        self._detail_pose_retry = self.settings.get("detail_pose_retry", False)
        if not isinstance(self._detail_pose_retry, bool):
            raise ValueError("Detailed pose retries must be enabled with a boolean.")
        recovery_window = self.settings.get("recovery_fragment_window_seconds", 15.0)
        try:
            self._recovery_window_seconds = float(recovery_window)
        except (TypeError, ValueError):
            raise ValueError("The recovery fragment window must be finite and non-negative.") from None
        if (isinstance(recovery_window, bool) or not math.isfinite(self._recovery_window_seconds)
                or self._recovery_window_seconds < 0):
            raise ValueError("The recovery fragment window must be finite and non-negative.")
        self.cameras = tuple(camera_ids)
        self._models_factory, self._store_factory = models_factory, store_factory
        self._coordinator_factory = coordinator_factory
        self._lock = threading.RLock()
        self._lifecycle = threading.Lock()
        self._wake, self._stop = threading.Event(), threading.Event()
        self._session = uuid.uuid4().hex
        self._counter = 0
        self._epoch = 0
        self._segments: dict[str, dict[int, _Segment]] = {cam: {} for cam in self.cameras}
        self._recovery_hints = {cam: {} for cam in self.cameras}
        self._recovery_resets = set()
        self._camera_context = {}
        self._mailbox = {}
        self._last_input = {}
        self._last_submitted = {}
        # This camera-level budget survives local-track churn, AI resets and
        # reconnects. None of those events may manufacture more extra work.
        self._initial_extra_submissions = {cam: [] for cam in self.cameras}
        self._sample_cursors = {cam: 0 for cam in self.cameras}
        self._last_detail_pose = {cam: float("-inf") for cam in self.cameras}
        self._invalidated = set()
        self._decisions = {}
        self._inflight_counts = {}
        self._history_requested = None
        self._snapshot = {"state": "loading", "message": "Preparing the shared identity catalogue.",
                          "people": [], "tracks": [], "history": {}}
        self._clock_offset = time.time() - time.monotonic()
        self._thread = threading.Thread(target=self._run, name="spd-live-identity", daemon=True)
        self._last_publish = float("-inf")
        self._thread.start()

    def _recovery_window(self):
        return self._recovery_window_seconds

    def _detail_pose_tracks(self, camera, current, timestamp):
        # Called under the service lock. Local track churn cannot replenish
        # the camera-level budget or transfer near misses to another segment.
        if not self._detail_pose_retry or timestamp - self._last_detail_pose[camera] < 1.0:
            return set()
        tracks = {raw_id for raw_id in current
                  if (segment := self._segments[camera][raw_id]).near_keypoint_misses >= 2
                  and 0 < timestamp - segment.quality_at <= 1.0}
        if tracks:
            self._last_detail_pose[camera] = timestamp
        return tracks

    def _remember_recovery(self, camera, segment):
        if segment.known_id is not None or segment.recovery_only:
            self._recovery_hints[camera][segment.key] = _RecoveryHint(
                segment.context, segment.last_seen, segment.bbox, segment.known_id)
            limit = max(1, int(self.settings.get("recovery_hint_limit", 512)))
            if len(self._recovery_hints[camera]) > limit:
                self._recovery_hints[camera] = dict(sorted(self._recovery_hints[camera].items(),
                    key=lambda pair: pair[1].timestamp)[-limit:])

    def _prune_recovery(self, camera, context, timestamp):
        window = self._recovery_window()
        hints = {key: hint for key, hint in self._recovery_hints[camera].items()
                 if hint.context == context and 0 <= timestamp - hint.timestamp <= window}
        limit = max(1, int(self.settings.get("recovery_hint_limit", 512)))
        if len(hints) > limit:
            hints = dict(sorted(hints.items(), key=lambda pair: pair[1].timestamp)[-limit:])
        self._recovery_hints[camera] = hints

    @staticmethod
    def _near_recovery(left, right):
        # Restrict enrollment near a lost/crossing track, without deciding
        # which person it is. A DIFFER match must still establish the ID.
        scale = max(left[3] - left[1], right[3] - right[1], 1.0)
        dx = (left[0] + left[2] - right[0] - right[2]) / 2
        dy = (left[1] + left[3] - right[1] - right[3]) / 2
        return math.hypot(dx, dy) <= 0.75 * scale

    def _new_segment(self, camera, raw_id, context, timestamp, bbox, old=None, recovery_hints=()):
        self._counter += 1
        segment = _Segment((camera, f"{self._session}:{self._epoch}:{self._counter}"), raw_id,
                           context, timestamp, tuple(bbox))
        segment.first_seen = timestamp
        if old is not None and old.context == context:
            self._remember_recovery(camera, old)
            if (old.recovery_only or (old.known_id is not None
                    and 0 <= timestamp - old.last_seen <= self._recovery_window())):
                segment.recovery_only = True
                segment.known_id = old.known_id
        nearby = [hint for hint in recovery_hints if self._near_recovery(bbox, hint.bbox)]
        if nearby:
            segment.recovery_only = True
            known = {hint.known_id for hint in nearby if hint.known_id is not None}
            if segment.known_id is None and len(known) == 1:
                segment.known_id = known.pop()
        self._segments[camera][raw_id] = segment
        if old is not None:
            self._invalidated.add(old.key)
            self._decisions.pop(old.key, None)
        return segment

    def _current_raw_ids(self, camera, epoch, timestamp, mapping, candidates=None):
        """Snapshot work that can still become usable identity evidence.

        Model calls run outside our lock. Recheck this at every model boundary
        because reset, reconnection and occlusion can retire a queued mapping.
        The existing evidence TTL is the age limit; continuity checks are not
        throttled for eligible fresh tracks.
        """
        with self._lock:
            now = time.monotonic()
            ttl = float(self.settings.get("validation_ttl_seconds", 8.0))
            if self._stop.is_set() or epoch != self._epoch or not 0 <= now - timestamp <= ttl:
                return set()
            raw_ids = mapping if candidates is None else candidates
            return {raw_id for raw_id in raw_ids
                    if (segment := self._segments[camera].get(raw_id)) is not None
                    and segment.key == mapping.get(raw_id) and not segment.blocked
                    and timestamp >= segment.continuity_check_after
                    and 0 <= now - segment.last_seen <= 1.0}

    def reset(self) -> None:
        """An AI off/on or tracker epoch may not inherit previous local mappings."""
        with self._lifecycle, self._lock:
            self._epoch += 1
            for segments in self._segments.values():
                self._invalidated.update(segment.key for segment in segments.values())
                segments.clear()
            self._mailbox.clear()
            self._last_submitted.clear()
            self._last_input.clear()
            self._decisions.clear()
            self._camera_context.clear()
            self._recovery_resets.update(self.cameras)
            for hints in self._recovery_hints.values():
                hints.clear()
        self._wake.set()

    def _initial_submission_due(self, camera, timestamp, detections, last_submitted):
        """One bounded extra snapshot when an initial clean crop becomes due.

        A 0.2-second mailbox gate otherwise rounds 0.3-second crop spacing up
        to approximately 0.4 seconds. One clean crop must already exist;
        rejected views and new tracker IDs cannot request speculative work.
        Keep the ordinary cadence, a 0.1-second floor and at most two extra
        admissions in any rolling second per camera. Crossing a deadline
        consumes its opportunity even if pose rejects the extra snapshot.
        """
        if not self._deadline_aware_submission or timestamp - last_submitted < 0.10:
            return False
        recent = [at for at in self._initial_extra_submissions[camera] if timestamp - at < 1.0]
        self._initial_extra_submissions[camera] = recent
        if len(recent) >= 2:
            return False
        minimum = int(self.settings.get("minimum_observations", 3))
        interval = float(self.settings.get("sample_interval_seconds", 0.3))
        confidence = float(self.settings.get("quality", {}).get("min_detection_confidence", 0.5))
        for detection in detections:
            segment = self._segments[camera].get(detection.track_id)
            if (segment is None or segment.blocked or detection.conf < confidence
                    or not 1 <= len(segment.crops) < minimum
                    or segment.last_embedding != float("-inf")
                    or segment.key in self._inflight_counts
                    or self._decisions.get(segment.key, {}).get("global_id") is not None):
                continue
            if not math.isfinite(segment.last_sample):
                continue
            due = segment.last_sample + interval
            if last_submitted < due <= timestamp:
                return True
        return False

    def submit(self, camera_id, frame, detections) -> dict[int, dict]:
        """Quick geometry guard plus a single replaceable snapshot per camera."""
        timestamp = float(frame.captured_at)
        if (camera_id not in self._segments or not math.isfinite(timestamp)
                or not 0 <= time.monotonic() - timestamp <= 1.0):
            return {}
        people = TrackingDetections(occlusion_blockers=getattr(detections, "occlusion_blockers", ()))
        for detection in detections:
            box = tuple(float(v) for v in detection.box)
            if (detection.cls == "person" and len(box) == 4 and all(math.isfinite(v) for v in box)
                    and box[2] > box[0] and box[3] > box[1]):
                people.append(SimpleNamespace(track_id=int(detection.track_id), cls="person", box=box,
                                              conf=float(detection.conf)))
        overlap_limit = float(self.settings.get("quality", {}).get("max_overlap", 0.25))
        minimum_conf = float(self.settings.get("quality", {}).get("min_detection_confidence", 0.5))
        occluded = occluded_track_ids(people, max_overlap=overlap_limit,
                                     min_detection_confidence=minimum_conf)
        context = (getattr(frame, "generation", None), int(frame.connection_id))
        with self._lock:
            if self._stop.is_set():
                return {}
            if self._camera_context.get(camera_id, context) != context:
                for segment in self._segments[camera_id].values():
                    self._invalidated.add(segment.key)
                    self._decisions.pop(segment.key, None)
                self._segments[camera_id].clear()
                self._recovery_hints[camera_id].clear()
                self._recovery_resets.add(camera_id)
                self._last_submitted.pop(camera_id, None)
                self._mailbox.pop(camera_id, None)
            self._camera_context[camera_id] = context
            previous_input = self._last_input.get(camera_id)
            self._last_input[camera_id] = timestamp
            self._prune_recovery(camera_id, context, timestamp)
            present = {d.track_id for d in people}
            # Snapshot before mutating any segment: the processing order of
            # boxes must not decide whether an entering fragment is protected.
            recovery_hints = list(self._recovery_hints[camera_id].values())
            recovery_hints.extend(_RecoveryHint(old.context, old.last_seen, old.bbox, old.known_id)
                for raw_id, old in self._segments[camera_id].items()
                if old.context == context and (old.known_id is not None or old.recovery_only)
                and 0 <= timestamp - old.last_seen <= self._recovery_window()
                and (raw_id not in present or old.blocked or raw_id in occluded))
            for raw_id, old in list(self._segments[camera_id].items()):
                if self._rolling and raw_id not in present:
                    old.continuity.interrupt(timestamp)
                if timestamp - old.last_seen > 120.0:
                    self._invalidated.add(old.key)
                    self._decisions.pop(old.key, None)
                    del self._segments[camera_id][raw_id]
            mapping = {}
            for detection in people:
                raw_id, box = detection.track_id, detection.box
                old = self._segments[camera_id].get(raw_id)
                gap = timestamp - old.last_seen if old else 0.0
                jump = False
                if old is not None:
                    old_center = np.array(old.bbox[:2]) + np.array(old.bbox[2:])
                    center = np.array(box[:2]) + np.array(box[2:])
                    scale = max(old.bbox[3] - old.bbox[1], box[3] - box[1], 1.0)
                    jump = np.linalg.norm(center - old_center) / 2 > scale * (0.75 + 2 * max(0.0, gap))
                blocked = raw_id in occluded
                gap_limit = float(self.settings.get("local_gap_seconds", 1.0))
                delayed_analysis = (old is not None and gap > gap_limit
                    and old.last_seen == previous_input and old.context == context
                    and old.osnet_vector is not None and not old.blocked and not blocked
                    and gap <= float(self.settings.get("validation_ttl_seconds", 8.0)))
                if (old is None or old.context != context or (gap > gap_limit and not delayed_analysis)
                        or jump or (blocked and not old.blocked)):
                    segment = self._new_segment(camera_id, raw_id, context, timestamp, box, old,
                                                recovery_hints)
                else:
                    segment = old
                    if delayed_analysis:
                        # The camera produced no intervening tracker observation.
                        # Keep its encounter but hide labels and pending decisions
                        # until a clean crop from this update checks continuity.
                        segment.continuity_check_after = timestamp
                        segment.continuity.interrupt(timestamp)
                if self._rolling and (blocked or detection.conf < minimum_conf):
                    segment.continuity.interrupt(timestamp)
                # A fragment can appear briefly beside its old raw ID before
                # that old ID becomes missing. Tighten its pending policy as
                # soon as this loss is known; in-flight evidence rechecks it.
                if not segment.recovery_only and segment.known_id is None:
                    nearby = [hint for hint in recovery_hints if self._near_recovery(box, hint.bbox)]
                    if nearby:
                        segment.recovery_only = True
                        known = {hint.known_id for hint in nearby if hint.known_id is not None}
                        if len(known) == 1:
                            segment.known_id = known.pop()
                segment.last_seen, segment.bbox, segment.blocked = timestamp, box, blocked
                mapping[raw_id] = segment.key
            # The regular continuity cadence is unchanged. Initial cohorts
            # may request one extra picture at each unmet sample deadline;
            # the camera still has only one replaceable mailbox, never a FIFO.
            last_submitted = self._last_submitted.get(camera_id, float("-inf"))
            regular_due = timestamp - last_submitted >= float(self.settings.get("submit_interval_seconds", 0.2))
            extra_due = not regular_due and self._initial_submission_due(camera_id, timestamp, people, last_submitted)
            if regular_due or extra_due:
                image = np.array(frame.image, copy=True)
                image.setflags(write=False)
                self._mailbox[camera_id] = (self._epoch, timestamp, image, people, mapping)
                self._last_submitted[camera_id] = timestamp
                if extra_due:
                    self._initial_extra_submissions[camera_id].append(timestamp)
                self._wake.set()
            labels = {}
            now = time.monotonic()
            for detection in people:
                segment = self._segments[camera_id][detection.track_id]
                decision = self._decisions.get(segment.key)
                if segment.blocked:
                    labels[detection.track_id] = {"global_id": None, "state": "OCCLUDED", "reason": "Waiting for a clean separated view."}
                elif detection.conf < minimum_conf:
                    labels[detection.track_id] = {"global_id": None, "state": "LOW_CONFIDENCE", "reason": "Waiting for a confident person detection."}
                elif decision is not None and (decision.get("global_id") is None or
                        (timestamp - segment.validated_at <= float(self.settings.get("validation_ttl_seconds", 8.0))
                         and self._verified_continuity(segment, now))):
                    labels[detection.track_id] = dict(decision)
                else:
                    labels[detection.track_id] = {"global_id": None, "state": "IDENTIFYING", "reason": "Collecting fresh clean appearance evidence."}
                labels[detection.track_id]["segment"] = segment.key[1]
                labels[detection.track_id]["recovery_only"] = segment.recovery_only
                if labels[detection.track_id]["global_id"] is None:
                    labels[detection.track_id]["progress"] = self._progress(segment, now)
            return labels

    def _verified_continuity(self, segment, now):
        rolling = getattr(self, "_rolling", None)
        return (segment.continuity_check_after == float("-inf") and
                (not rolling or (segment.validated_since is not None
                and segment.continuity.since == segment.validated_since
                and 0 <= now - segment.continuity.last_clean <= rolling.max_gap)))

    def _progress(self, segment, now, gid=None):
        count = getattr(self, "_inflight_counts", {}).get(segment.key)
        quality = segment.quality if 0 <= now - segment.quality_at <= 1.5 else {}
        phase = ("occluded" if segment.blocked else "confirmed" if gid is not None else
                 "encoding" if count is not None else "queued" if len(segment.crops) >= int(
                     self.settings.get("minimum_observations", 3)) else "collecting")
        result = {"phase": phase, "clean_crops": count if count is not None else len(segment.crops),
                  "required_crops": int(self.settings.get("minimum_observations", 3)),
                  "wait_seconds": max(0., now - (segment.first_seen if segment.first_seen is not None else segment.last_seen)),
                  "recovery_only": segment.recovery_only,
                  "quality_reason": quality.get("reason_code")}
        for field in ("visible_keypoints", "required_keypoints"):
            if field in quality:
                result[field] = quality[field]
        if getattr(segment, "expired_encodings", 0):
            result["expired_encodings"] = segment.expired_encodings
        if getattr(self, "_rolling", None):
            result["required_crops"] = segment.encoding_target or result["required_crops"]
            result["encoded_views"] = min(result["required_crops"], len(segment.continuity.views))
        if getattr(segment, "last_encoding_seconds", None) is not None:
            result["last_encoding_seconds"] = segment.last_encoding_seconds
        return result

    @staticmethod
    def _encode_differ(models, crops):
        # CPU denormal handling is thread-local on this Mac. Model loading and
        # the shared torch thread budget are prepared on the owner first.
        prepare = getattr(models, "prepare_differ_worker", None)
        if callable(prepare):
            prepare()
        return models.differ(crops)

    def _completed_evidence(self, jobs, differ_vectors, awaiting, ttl):
        """Only the identity owner consumes a whole frozen model batch."""
        cursor = 0
        with self._lock:
            current_keys = {segment.key for segments in self._segments.values() for segment in segments.values()}
            for segment, version, crops, box in jobs:
                vectors = differ_vectors[cursor:cursor + len(crops)]
                cursor += len(crops)
                self._inflight_counts.pop(segment.key, None)
                if (segment.key not in current_keys or segment.blocked or self._stop.is_set()
                        or segment.continuity_check_after != float("-inf")):
                    continue
                now = time.monotonic()
                fresh = [i for i, (ts, _, _) in enumerate(crops) if 0 <= now - ts <= ttl]
                if len(fresh) < int(self.settings.get("minimum_observations", 3)):
                    segment.expired_encodings += 1
                    continue
                newest = crops[fresh[-1]]
                evidence = Evidence(segment.key, newest[0] + self._clock_offset,
                                    vectors[fresh].copy(), version, newest[2],
                                    allow_new=not segment.recovery_only)
                # Watermark waits must not let a now-expired member of the
                # encoded cohort take part in a later assignment.
                awaiting[segment.key] = evidence, crops[fresh[0]][0] + ttl, None, None
                segment.expired_encodings = 0
                segment.next_embedding = now + float(self.settings.get("refresh_seconds", 2.0))

    def health(self):
        with self._lock:
            return self._snapshot["state"], self._snapshot["message"]

    def snapshot(self, selected_gid=None) -> dict:
        with self._lock:
            history_changed = False
            if isinstance(selected_gid, str) and selected_gid.startswith("P") and selected_gid[1:].isdigit():
                history_changed = selected_gid != self._history_requested
                self._history_requested = selected_gid
            # Published nested values are replaced, never mutated in place.
            # Capture the view and current freshness facts under the lock, but
            # copy the potentially large catalogue after releasing submit().
            published = dict(self._snapshot)
            now = time.monotonic()
            ttl = float(self.settings.get("validation_ttl_seconds", 8.0))
            active_by_gid = {}
            fresh_keys, blocked_keys = set(), set()
            for camera, segments in self._segments.items():
                input_fresh = now - self._last_input.get(camera, float("-inf")) <= 1.5
                for segment in segments.values():
                    if segment.blocked:
                        blocked_keys.add(segment.key)
                    elif (input_fresh and now - segment.last_seen <= 1.0 and self._verified_continuity(segment, now)
                          and now - segment.validated_at <= ttl):
                        fresh_keys.add(segment.key)
                        gid = self._decisions.get(segment.key, {}).get("global_id")
                        if gid is not None:
                            active_by_gid.setdefault(gid, set()).add(camera)
        if history_changed:
            self._wake.set()
        result = copy.deepcopy(published)
        for person in result["people"]:
            allowed = active_by_gid.get(person["global_id"], ())
            active = [camera for camera in person.get("active_cameras", []) if camera in allowed]
            if person.get("active_cameras") and not active:
                person["status"] = "verification_pending"
            person["active_cameras"] = active
        # Diagnostics follow the same freshness/occlusion rules as the video
        # labels, including between throttled catalogue/history refreshes.
        for track in result.get("tracks", []):
            key = tuple(track.get("key", ()))
            if track.get("global_id") is not None and key not in fresh_keys:
                track.update(global_id=None, state="OCCLUDED" if key in blocked_keys else "IDENTIFYING",
                             reason="Waiting for fresh, separated appearance evidence.")
                if "phase" in track:
                    track["phase"] = "occluded" if key in blocked_keys else "collecting"
        return result

    def stop(self, timeout=4.0) -> bool:
        self._stop.set()
        self._wake.set()
        with self._lock:
            self._decisions.clear()
            self._mailbox.clear()
            self._snapshot.update(state="paused", message="Global identity processing is paused.", tracks=[])
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def _publish(self, coordinator, store, state="ready", message="Shared DIFFER identity verification is active."):
        now = time.monotonic()
        refresh_catalogue = now - self._last_publish >= float(self.settings.get("snapshot_interval_seconds", 0.5))
        with self._lock:
            selected = self._history_requested
            people, history = self._snapshot["people"], self._snapshot["history"]
            # New claims must appear in the catalogue together with their
            # video label. Steady confirmations and incoming frame mail do
            # not need another full catalogue/history read.
            new_claim = any(
                now - segment.last_seen <= 2.0
                and (decision := coordinator.decision(segment.key)) is not None
                and decision.global_id is not None
                and decision.global_id != self._decisions.get(segment.key, {}).get("global_id")
                for segments in self._segments.values() for segment in segments.values())
            refresh_catalogue = refresh_catalogue or new_claim or (selected is not None and selected not in history)
        if refresh_catalogue:
            people = coordinator.snapshot()
            if selected is None and people:
                selected = people[0]["global_id"]
            history = {selected: store.history(selected, limit=50)} if selected is not None else {}
        with self._lock:
            if self._stop.is_set():
                return
            tracks = []
            for camera, segments in self._segments.items():
                for raw_id, segment in segments.items():
                    if now - segment.last_seen > 2.0:
                        continue
                    decision = coordinator.decision(segment.key)
                    if decision is not None:
                        value = decision.to_dict()
                        value.update(camera_id=camera, local_track=raw_id)
                        self._decisions[segment.key] = value
                        if decision.global_id is not None:
                            segment.known_id = decision.global_id
                        tracks.append(value)
                    else:
                        tracks.append({"key": segment.key, "camera_id": camera, "local_track": raw_id,
                                       "global_id": None, "state": "OCCLUDED" if segment.blocked else "PROVISIONAL",
                                       "observations": len(segment.crops), "similarity": None, "margin": None,
                                       "reason": "Waiting for a clean, pose-verified appearance cohort."})
                    tracks[-1].update(self._progress(segment, now, tracks[-1].get("global_id")))
            self._snapshot = {"state": state, "message": message, "people": people,
                              "tracks": tracks, "history": history,
                              "camera_relationships": copy.deepcopy(getattr(coordinator, "relationships", {}))}
            # Decisions above reach camera labels after every worker pass.
            # SQLite-backed catalogue/history reads are separately bounded.
            if refresh_catalogue:
                self._last_publish = now

    def _run(self) -> None:
        store = coordinator = None
        encoder = None
        inflight = None
        differ_prepared = False
        awaiting = {}
        try:
            models = self._models_factory(self.settings)
            path = config.project_path(str(self.settings.get("store_path", "data/live_identities.sqlite3")))
            deadline = time.monotonic() + float(self.settings.get("store_open_timeout_seconds", 10.0))
            while not self._stop.is_set():
                try:
                    store = self._store_factory(path, models.embedding_namespace)
                    break
                except IdentityStoreBusy:
                    if time.monotonic() >= deadline:
                        raise
                    with self._lock:
                        self._snapshot.update(state="loading", message="Waiting for the previous identity session to finish.")
                    self._stop.wait(0.10)
            if self._stop.is_set():
                return
            coordinator = self._coordinator_factory(store, list(self.cameras), self.settings.get("association", {}))
            self._publish(coordinator, store, "loading", "Waiting for clean person observations.")
            while not self._stop.is_set():
                completed_batch = False
                decisions = {}
                self._wake.wait(0.05)
                self._wake.clear()
                with self._lock:
                    mail, self._mailbox = self._mailbox, {}
                    invalidated, self._invalidated = self._invalidated, set()
                    recovery_resets, self._recovery_resets = self._recovery_resets, set()
                    last_input = dict(self._last_input)
                for camera in recovery_resets:
                    if hasattr(coordinator, "clear_recovery"):
                        coordinator.clear_recovery(camera)
                for key in invalidated:
                    if hasattr(coordinator, "invalidate"):
                        coordinator.invalidate(key, "Local tracking changed or people crossed; verifying a new encounter.")
                    awaiting.pop(key, None)
                for camera in self.cameras:
                    if time.monotonic() - last_input.get(camera, float("-inf")) > float(self.settings.get("input_timeout_seconds", 1.5)):
                        coordinator.mark_unavailable(camera)
                # Apply all camera visibility before any identity batch, regardless of iteration order.
                for camera, (epoch, timestamp, image, detections, mapping) in mail.items():
                    coordinator.observe(camera, timestamp + self._clock_offset,
                                        {mapping[d.track_id][1]: d.box for d in detections})
                for camera, (epoch, timestamp, image, detections, mapping) in mail.items():
                    if self._stop.is_set():
                        break
                    with self._lock:
                        current = self._current_raw_ids(camera, epoch, timestamp, mapping)
                        if not current:
                            continue
                        detail_tracks = self._detail_pose_tracks(camera, current, timestamp)
                    # All original boxes remain blockers for crop quality and
                    # one-to-one pose matching, even when only some track
                    # mappings are current. Filtering detections here could
                    # hide an overlapping person from those safeguards.
                    if detail_tracks:
                        clean = models.clean_crops(image, detections, detail_tracks=detail_tracks)
                    else:
                        clean = models.clean_crops(image, detections)
                    with self._lock:
                        current = self._current_raw_ids(camera, epoch, timestamp, mapping)
                        diagnostics = getattr(models, "last_crop_diagnostics", {})
                        for raw_id in current:
                            segment = self._segments[camera][raw_id]
                            segment.record_quality(diagnostics.get(raw_id, {}), timestamp)
                            if self._rolling and raw_id not in clean:
                                segment.continuity.interrupt(timestamp)
                    if not clean:
                        continue
                    raw_ids = sorted(self._current_raw_ids(camera, epoch, timestamp, mapping, clean))
                    if not raw_ids:
                        continue
                    cap = max(1, int(self.settings.get("max_osnet_crops_per_camera", 8)))
                    cursor = self._sample_cursors[camera] % len(raw_ids)
                    raw_ids = (raw_ids[cursor:] + raw_ids[:cursor])[:cap]
                    self._sample_cursors[camera] = cursor + len(raw_ids)
                    vectors = models.osnet([clean[raw_id].image for raw_id in raw_ids])
                    with self._lock:
                        current = self._current_raw_ids(camera, epoch, timestamp, mapping, raw_ids)
                        if not current:
                            continue
                        for raw_id, vector in zip(raw_ids, vectors):
                            if raw_id not in current:
                                continue
                            segment = self._segments[camera].get(raw_id)
                            if segment is None or segment.key != mapping.get(raw_id) or segment.blocked:
                                continue
                            if (segment.osnet_vector is not None and float(vector @ segment.osnet_vector)
                                    < float(self.settings.get("local_appearance_veto", 0.65))):
                                old_key = segment.key
                                segment = self._new_segment(camera, raw_id, segment.context, segment.last_seen,
                                                            segment.bbox, segment)
                                if hasattr(coordinator, "invalidate"):
                                    coordinator.invalidate(old_key, "Fresh local appearance changed.")
                            segment.osnet_vector = vector.copy()
                            if timestamp >= segment.continuity_check_after:
                                segment.continuity_check_after = float("-inf")
                            if self._rolling:
                                segment.continuity.observe_clean(timestamp, self._rolling.max_gap)
                            if timestamp - segment.last_sample < float(self.settings.get("sample_interval_seconds", 0.3)):
                                continue
                            segment.last_sample = timestamp
                            segment.crops.append((timestamp, clean[raw_id].image, clean[raw_id].bbox))
                            segment.crops = segment.crops[-int(self.settings.get("maximum_observations", 5)):]
                ttl = float(self.settings.get("validation_ttl_seconds", 8.0))
                if inflight is not None and inflight[0].done():
                    future, completed_jobs, ticket, submitted = inflight
                    inflight = None
                    vectors = future.result()
                    if ticket is None:
                        for segment, _, _, _ in completed_jobs:
                            segment.last_encoding_seconds = time.monotonic() - submitted
                        self._completed_evidence(completed_jobs, vectors, awaiting, ttl)
                    else:
                        with self._lock:
                            current = {s.key: s for group in self._segments.values() for s in group.values()}
                            self._inflight_counts.pop(ticket[0].segment.key, None)
                            ticket[0].segment.last_encoding_seconds = time.monotonic() - submitted
                            self._rolling.complete(ticket, vectors[0], time.monotonic(), ttl, current, self._last_input)
                    completed_batch = True
                with self._lock:
                    current_keys = {segment.key for segments in self._segments.values() for segment in segments.values()}
                    ttl = float(self.settings.get("validation_ttl_seconds", 8.0))
                    for segments in self._segments.values():
                        for segment in segments.values():
                            segment.crops = [crop for crop in segment.crops
                                             if 0 <= time.monotonic() - crop[0] <= ttl]
                    awaiting = {key: packet for key, packet in awaiting.items() if key in current_keys
                                and time.monotonic() <= packet[1]}
                    minimum = int(self.settings.get("minimum_observations", 3))
                    # The first accepted observation can start cold model loading.
                    # A decision still waits for the full cohort after preparation.
                    needs_warmup = self._parallel_differ and not differ_prepared
                    required_crops = 1 if needs_warmup else minimum
                    ready = [segment for segments in self._segments.values() for segment in segments.values()
                             if not segment.blocked and len(segment.crops) >= required_crops
                             and segment.continuity_check_after == float("-inf")
                             and segment.key not in self._inflight_counts
                             and time.monotonic() >= segment.next_embedding
                             and time.monotonic() - segment.last_seen <= 1.0]
                    ready.sort(key=lambda segment: (segment.last_embedding, segment.key))
                    jobs = []
                    ticket = None
                    warmup = bool(ready and needs_warmup)
                    if self._rolling and differ_prepared and inflight is None and not self._stop.is_set():
                        current = {s.key: s for group in self._segments.values() for s in group.values()}
                        ticket = self._rolling.plan(current, self._last_input, ready, coordinator, awaiting,
                                                    time.monotonic(), ttl, self._clock_offset,
                                                    float(self.settings.get("refresh_seconds", 2.)))
                        if ticket is not None:
                            segment = ticket[0].segment
                            self._inflight_counts[segment.key] = len(segment.continuity.views) + 1
                    for segment in (ready[:int(self.settings.get("max_profiles_per_batch", 4))]
                                    if not self._rolling and inflight is None and not warmup and not self._stop.is_set() else []):
                        segment.version += 1
                        # Use the newest complete minimum cohort for a first decision.
                        # A previously compared ambiguous or known appearance still
                        # gets up to the full configured evidence buffer on retry.
                        comparison = coordinator.decision(segment.key)
                        first_comparison = comparison is None or comparison.state == "PENDING"
                        crops = list(segment.crops[-minimum:] if first_comparison else segment.crops)
                        jobs.append((segment, segment.version, crops, crops[-1][2]))
                        segment.crops.clear()
                        segment.last_embedding = time.monotonic()
                        self._inflight_counts[segment.key] = len(jobs[-1][2])
                if warmup:
                    started = time.monotonic()
                    prepare = getattr(models, "prepare_differ", None)
                    if callable(prepare):
                        prepare()
                    differ_prepared = True
                    if time.monotonic() - started >= float(self.settings.get("sample_interval_seconds", .3)):
                        # Model loading can take several seconds. The owner could not
                        # check new poses/continuity while loading. Collect a new
                        # cohort after warmup; never restamp the waiting pictures.
                        with self._lock:
                            for segments in self._segments.values():
                                for segment in segments.values():
                                    segment.crops.clear()
                                    if self._rolling:
                                        segment.continuity.interrupt(time.monotonic())
                        continue
                if jobs or ticket is not None:
                    flattened = ([ticket[1][1]] if ticket is not None else
                                 [crop for segment, version, crops, box in jobs for _, crop, _ in crops])
                    if self._parallel_differ:
                        if encoder is None:
                            encoder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spd-live-differ")
                        submitted = time.monotonic()
                        future = encoder.submit(self._encode_differ, models, flattened)
                        future.add_done_callback(lambda _future: self._wake.set())
                        inflight = (future, jobs, ticket, submitted)
                    else:
                        self._completed_evidence(jobs, models.differ(flattened), awaiting, ttl)
                if awaiting and not self._stop.is_set():
                    with self._lifecycle:
                        with self._lock:
                            current = {segment.key: segment for segments in self._segments.values()
                                       for segment in segments.values()}
                            awaiting = {key: packet for key, packet in awaiting.items() if key in current
                                        and not current[key].blocked
                                        and current[key].continuity_check_after == float("-inf")
                                        and time.monotonic() <= packet[1]
                                        and (packet[2] is None or self._rolling.live(
                                            current[key], packet[2], time.monotonic(), current, self._last_input))}
                            awaiting = {key: packet for key, packet in awaiting.items()
                                        if packet[3] is None or packet[3].issubset(awaiting)}
                            candidates = {key: replace(packet[0], allow_new=not current[key].recovery_only)
                                          for key, packet in awaiting.items()}
                            # Atomically resolve the latest policy/geometry.
                            # Only coordinator/store work holds this lock;
                            # model inference remains outside it.
                            resolver = getattr(coordinator, "resolve_chronological", coordinator.resolve)
                            decisions = resolver(list(candidates.values()))
                            for key, decision in decisions.items():
                                evidence = candidates.get(key)
                                since = awaiting[key][2] if key in awaiting else None
                                if decision.state != "PENDING":
                                    awaiting.pop(key, None)
                                for segment in self._segments.get(key[0], {}).values():
                                    if segment.key == key:
                                        if decision.global_id is not None and evidence is not None:
                                            segment.validated_at = evidence.timestamp - self._clock_offset
                                            segment.validated_since = since
                                            segment.known_id = decision.global_id
                                        elif decision.state == "UNRESOLVED_RECOVERY":
                                            segment.recovery_only = True
                                        elif decision.state == "QUARANTINED":
                                            self._new_segment(key[0], segment.raw_id, segment.context,
                                                              segment.last_seen, segment.bbox, segment)
                                            break
                with self._lock:
                    history_pending = (self._history_requested is not None
                                       and self._history_requested not in self._snapshot["history"])
                if mail or jobs or completed_batch or decisions or history_pending or time.monotonic() - self._last_publish >= float(self.settings.get("snapshot_interval_seconds", 0.5)):
                    self._publish(coordinator, store)
        except Exception:
            # No exception details: external readers and libraries can include credentialed URLs.
            with self._lock:
                self._decisions.clear()
                self._snapshot.update(state="unavailable", message="Global identity is unavailable. Check the local identity models and catalogue.", tracks=[])
        finally:
            # Keep the catalogue lease until all owned model work is done.
            # stop(timeout) remains bounded for callers and reports False
            # while an in-flight model is still finishing; it never detaches
            # work that could publish into a replacement service session.
            if encoder is not None:
                encoder.shutdown(wait=True, cancel_futures=True)
            with self._lock:
                self._inflight_counts.clear()
            if coordinator is not None:
                coordinator.close()
            if store is not None:
                store.close()
