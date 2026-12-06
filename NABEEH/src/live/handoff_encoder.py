"""One bounded worker for fresh same-segment DIFFER handoff evidence."""
from collections import OrderedDict
from dataclasses import dataclass, field
import math
import threading
import time

import numpy as np

from .detection_geometry import OcclusionBox, TrackingDetections, occluded_track_ids, overlap_interruptions
from .reid_models import LiveReIDModels


@dataclass(frozen=True)
class _Person:
    track_id: int
    box: tuple
    conf: float
    cls: str = "person"


@dataclass(eq=False)
class _Track:
    raw: int
    segment: str
    pending: bool
    first_seen: float
    retry_appearance: bool = False
    crops: list = field(default_factory=list)
    bank: list = field(default_factory=list)
    encoding: bool = False
    last_attempt: float = float("-inf")
    next_sample: float = float("-inf")
    quality_at: float = float("-inf")
    near_misses: int = 0
    quality: dict = field(default_factory=dict)
    encoding_views: int = 0
    published_views: int = 0
    published_at: float = -math.inf
    rejected: bool = False
    # A tolerated weak frame: no crop is taken from it, and nothing is discarded.
    soft_at: float = -math.inf
    soft_since: float = -math.inf
    # The local appearance changed abruptly. DIFFER checks the number promptly.
    verify: bool = False

    def record_pose(self, stamp, diagnostics):
        visible = diagnostics.get("visible_keypoints")
        required = diagnostics.get("required_keypoints")
        near = (diagnostics.get("reason_code") == "keypoints" and isinstance(visible, int)
                and isinstance(required, int) and 1 <= required - visible <= 2)
        previous = self.near_misses if 0 < stamp - self.quality_at <= 1 else 0
        self.near_misses = min(2, previous + 1) if near else 0
        self.quality_at = stamp
        self.quality = {key: diagnostics[key] for key in
                        ("reason_code", "visible_keypoints", "required_keypoints") if key in diagnostics}


class HandoffEncoder:
    """Never assigns an ID. Only the caller owns the camera and identity decisions."""

    def __init__(self, settings, *, models_factory=LiveReIDModels):
        self._settings = dict(settings, differ_device="cpu")
        self._factory = models_factory
        self._legacy = settings.get("handoff_matcher") == "legacy_differ"
        self._prewarm = settings.get("prewarm_tracking_models", True)
        if not isinstance(self._prewarm, bool):
            raise ValueError("Tracking-model prewarming must be enabled with a boolean.")
        self._local_veto = float(settings.get("local_appearance_veto", .65))
        action = settings.get("local_appearance_veto_action", "discontinue")
        if action not in ("discontinue", "verify"):
            raise ValueError("The local appearance veto action must be discontinue or verify.")
        # One OSNet comparison is a hint, not proof. "verify" keeps the number
        # on the tracked person and asks for a fresh DIFFER cohort instead.
        self._veto_verify = action == "verify"
        self._reverify = {}
        self._coherence = float(settings.get("association", {}).get("cohort_min_similarity", .82))
        self._refresh = float(settings.get("refresh_seconds", 2.0) if self._legacy
                              else settings.get("handoff_profile_refresh_seconds", 8.0))
        self._confidence = float(settings.get("quality", {}).get("min_detection_confidence", .5))
        self._max_overlap = float(settings.get("quality", {}).get("max_overlap", .25))
        self._detail_retry = settings.get("detail_pose_retry", False)
        self._partial_pose = settings.get("handoff_partial_pose", False)
        if not isinstance(self._partial_pose, bool):
            raise ValueError("Partial handoff pose must be enabled with a boolean.")
        if not isinstance(self._detail_retry, bool):
            raise ValueError("Detailed pose retries must be enabled with a boolean.")
        if not (.0 < self._coherence <= 1 and 1 <= self._refresh <= 60):
            raise ValueError("Invalid handoff evidence settings.")
        # A weak frame shorter than this keeps the clean crops already collected.
        self._tolerance = float(settings.get("evidence_interruption_tolerance_seconds", 0.))
        if not 0 <= self._tolerance <= 2:
            raise ValueError("Invalid handoff evidence settings.")
        # One worker serves every camera. With this priority on, the scheduled
        # refresh of an already profiled person waits while somebody has no
        # number, and a deadline number awaiting its first verdict is sampled
        # promptly. Off keeps the original first-come order.
        self._prioritize = settings.get("prioritize_unnumbered", False)
        if not isinstance(self._prioritize, bool):
            raise ValueError("Priority for unnumbered people must be enabled with a boolean.")
        self._deferral = min(4., self._refresh / 2)
        self._retry_interval = min(2., self._refresh) if self._prioritize else self._refresh
        self._condition = threading.Condition()
        self._closing = False
        self._state = "loading"
        self._tracks = {}
        self._departed = {}
        self._interruptions = {}
        self._context = {}
        self._last_frame = {}
        self._last_mail = {}
        self._last_detail = {}
        self._mail = OrderedDict()
        self._completed = OrderedDict()
        self._local_views = {}
        self._discontinuities = set()
        self._worker = threading.Thread(target=self._run, name="nabeeh-handoff-evidence", daemon=True)
        self._worker.start()

    def local_view(self, camera, segment):
        """The capture time and fast local-appearance vector of a live segment's latest clean crop."""
        with self._condition:
            view = self._local_views.get(camera, {}).get(segment)
            return None if view is None else (view[0], view[1].copy())

    def _urgent(self):
        """Somebody visible on any live camera is still waiting for a number."""
        if not self._prioritize:
            return False
        now = time.monotonic()
        return any(t.pending and not t.rejected
                   for camera, tracks in self._tracks.items()
                   if now - self._last_frame.get(camera, -math.inf) <= 1.5
                   for t in tracks.values())

    def _postponed(self, t, stamp, urgent):
        # Only a refresh waits. A first profile is the source another camera
        # needs, and an overdue refresh keeps the owner's fresh view current.
        return (urgent and not t.pending and not t.retry_appearance and not t.verify
                and t.published_views > 0 and stamp - t.published_at < self._refresh + self._deferral)

    def _due(self, camera, stamp):
        # Four incomplete cohorts per camera. Finish admitted cohorts before
        # starting another, and share slots across pending and settled people.
        active = [t for t in self._tracks[camera].values() if not t.rejected]
        for t in active:
            if t.crops and stamp - t.crops[0][0] > 4:
                t.crops.clear()
            if t.bank and stamp - t.bank[0][0] > 4:
                t.bank.clear()
        urgent = self._urgent()
        # A postponed refresh is paused and gives its slot to the newcomer. A
        # track on a tolerated weak frame keeps its slot and only skips the frame.
        active = [t for t in active if not self._postponed(t, stamp, urgent)]
        partial = [t for t in active if t.crops or t.bank]
        active = [t for t in active if t.soft_at != stamp]
        due = [t for t in active if (t.crops or t.bank) and stamp >= t.next_sample]
        if len(due) > 4:
            # Paused refreshes resumed together. Keep the per-camera bound.
            due = sorted(due, key=lambda t: (not t.pending, t.last_attempt))[:4]
        new = sorted((t for t in active if not t.crops and not t.bank and stamp >= t.next_sample),
                     key=lambda t: t.last_attempt)
        destinations = [t for t in new if t.pending]
        sources = [t for t in new if not t.pending]
        spaces = max(0, 4 - len(partial))
        # Reserve one of four cohort slots for proactive source work.
        if sources and spaces and not any(not t.pending for t in partial):
            due.append(sources.pop(0))
            spaces -= 1
        return due + (destinations + sources)[:spaces]

    def submit(self, camera, frame, detections, labels):
        """Receive an exact admitted tracker frame and immutable logical segment labels."""
        stamp = float(frame.captured_at)
        if not math.isfinite(stamp) or not 0 <= time.monotonic() - stamp <= 1.5:
            return
        context = (frame.generation, frame.connection_id)
        with self._condition:
            if self._closing or self._state == "unavailable" or stamp <= self._last_frame.get(camera, -math.inf):
                return
            if camera not in self._tracks and len(self._tracks) >= 16:
                return
            previous_stamp = self._last_frame.get(camera, -math.inf)
            self._last_frame[camera] = stamp
            if self._context.get(camera) != context:
                self._context[camera] = context
                self._tracks[camera] = {}
                self._departed[camera] = {}
                self._local_views[camera] = {}
                self._discontinuities = {key for key in self._discontinuities if key[0] != camera}
                self._reverify = {key: at for key, at in self._reverify.items() if key[0] != camera}
                self._mail.pop(camera, None)
                self._last_mail.pop(camera, None)
                for key in tuple(self._completed):
                    if key[0] == camera:
                        del self._completed[key]
            old = self._tracks[camera]
            current = {}
            interruptions = {}
            softened = set()
            blockers = getattr(detections, "occlusion_blockers", ())
            if len(detections) <= 256 and len(blockers) <= 256:
                blocked, grazed = set(), set()
                if self._legacy or any(row.get("global_id") is None or row.get("retry_appearance")
                                       for row in labels.values()):
                    if self._tolerance > 0:
                        blocked, grazed = overlap_interruptions(detections, max_overlap=self._max_overlap,
                                                                min_detection_confidence=self._confidence)
                    else:
                        blocked = occluded_track_ids(detections, max_overlap=self._max_overlap,
                                                     min_detection_confidence=self._confidence)
                present = {d.track_id for d in detections if d.cls == "person"}
                seen = set()
                duplicate = set()
                for d in detections:
                    row = labels.get(d.track_id, {})
                    segment = row.get("segment")
                    if d.cls != "person" or not isinstance(segment, str) or not segment:
                        continue
                    pending = row.get("global_id") is None
                    retry_appearance = bool(row.get("retry_appearance"))
                    guarded = self._legacy or pending or retry_appearance
                    reason, soft = None, False
                    if row.get("state") == "OCCLUDED" or (d.track_id in blocked and guarded):
                        reason = "overlap"
                    elif row.get("state") == "LOW_CONFIDENCE":
                        reason = "low_confidence"
                    elif d.track_id in grazed and guarded:
                        reason, soft = "overlap", True
                    elif not d.conf >= self._confidence:
                        reason, soft = "low_confidence", self._tolerance > 0 and math.isfinite(d.conf)
                    if soft:
                        # Only weak geometry touched this track, or its own
                        # detection dipped. A brief run keeps the collected
                        # clean crops. A sustained run interrupts as before.
                        known = old.get(segment)
                        soft = (known is not None and known.raw == d.track_id
                                and not (self._legacy and stamp - previous_stamp > 1.))
                        if soft:
                            if known.soft_at != previous_stamp:
                                known.soft_since = stamp
                            known.soft_at = stamp
                            soft = stamp - known.soft_since < self._tolerance
                    if reason and not soft:
                        interruptions[segment] = reason
                        continue
                    if soft:
                        softened.add(segment)
                    if segment in seen:
                        duplicate.add(segment)
                        continue
                    seen.add(segment)
                    track = old.get(segment)
                    if self._legacy and stamp - previous_stamp > 1.:
                        self._local_views[camera].pop(segment, None)
                        track = None
                    if track is None or track.raw != d.track_id:
                        track = _Track(d.track_id, segment, pending, stamp)
                    if track.pending and not pending:
                        track.bank.clear()
                        # The recovery window may expire with an inconclusive
                        # bank. Its newly assigned number needs a source profile
                        # immediately for the next camera.
                        if row.get("state") == "TRACK_RECOVERED" and track.published_views:
                            track.next_sample = track.published_at + self._refresh
                        elif not track.crops:
                            track.next_sample = stamp
                    track.pending = pending
                    track.retry_appearance = retry_appearance
                    current[segment] = track
                for segment in duplicate | interruptions.keys():
                    current.pop(segment, None)
                # Finish only a known source's already captured final view or
                # in-flight cohort. Reused raw IDs, blocked rows and camera
                # generation changes can never qualify as ordinary departures.
                departed = self._departed[camera]
                for key, (t, expiry) in tuple(departed.items()):
                    if t.raw in present or expiry < stamp:
                        del departed[key]
                for key, t in old.items():
                    if (t.pending or (t.retry_appearance and t.raw in present)) and current.get(key) is not t:
                        self._completed.pop((camera, key), None)
                    if (not t.pending and t.raw not in present and stamp - previous_stamp <= 2
                            and (t.encoding or len(t.crops) == 2)
                            and len(departed) < 8):
                        departed[key] = (t, previous_stamp + 2)
            else:
                self._departed[camera].clear()
                for key, t in old.items():
                    if t.pending or t.retry_appearance:
                        self._completed.pop((camera, key), None)
            self._tracks[camera] = current
            if self._legacy:
                # Retain continuity across a briefly blocked clean crop on the
                # same logical track. Discard old segments and disconnected views.
                local = self._local_views[camera]
                for key, (at, _) in tuple(local.items()):
                    if key not in current and stamp - at > 1.:
                        del local[key]
            self._interruptions[camera] = interruptions
            if stamp - self._last_mail.get(camera, -math.inf) < .15 or not self._due(camera, stamp):
                return
            pixels = np.asarray(frame.image)
            if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8 or pixels.nbytes > 16_777_216:
                return
            image = np.frombuffer(pixels.tobytes(), np.uint8).reshape(pixels.shape)
            people = TrackingDetections(
                (_Person(int(d.track_id), tuple(d.box), float(d.conf)) for d in detections if d.cls == "person"),
                occlusion_blockers=(OcclusionBox(tuple(b.box), float(b.conf)) for b in blockers))
            self._mail[camera] = (stamp, image, people,
                                  {key: t for key, t in current.items() if key not in softened})
            self._last_mail[camera] = stamp
            self._condition.notify()

    def drain(self):
        """Return (camera, segment, last capture, 3–5 unit vectors, first capture)."""
        with self._condition:
            self._expire(time.monotonic())
            rows = list(self._completed.values())
            self._completed.clear()
            return rows

    def drain_discontinuities(self):
        """Local tracks whose latest clean OSNet observation changed person."""
        with self._condition:
            keys = list(self._discontinuities)
            self._discontinuities.clear()
            return keys

    def drain_reverifications(self):
        """(camera, segment, last consistent capture) where the local appearance changed abruptly."""
        with self._condition:
            rows = [(camera, segment, at) for (camera, segment), at in self._reverify.items()]
            self._reverify.clear()
            return rows

    def progress(self, camera, segment):
        now = time.monotonic()
        with self._condition:
            if now - self._last_frame.get(camera, -math.inf) > 1.5:
                return {}
            reason = self._interruptions.get(camera, {}).get(segment)
            if reason:
                return {"phase": "occluded" if reason == "overlap" else "collecting",
                        "clean_crops": 0, "encoded_views": 0, "required_crops": 3, "quality_reason": reason}
            t = self._tracks.get(camera, {}).get(segment)
            if t is None:
                return {}
            result = {"phase": "encoding" if t.encoding else "collecting", "encoded_views": len(t.bank),
                      "clean_crops": t.encoding_views if t.encoding else len(t.crops) + len(t.bank),
                      "required_crops": max(3, len(t.bank) + 1), "wait_seconds": max(0., now - t.first_seen)}
            if not t.encoding and not t.crops and not t.bank and now - t.published_at < self._refresh:
                result.update(phase="queued", encoded_views=t.published_views, clean_crops=t.published_views,
                              required_crops=t.published_views)
            if now - t.quality_at <= 1.5:
                result["quality_reason"] = t.quality.get("reason_code")
                for key in ("visible_keypoints", "required_keypoints"):
                    if key in t.quality:
                        result[key] = t.quality[key]
            return result

    def status(self):
        with self._condition:
            message = "Handoff appearance evidence is unavailable." if self._state == "unavailable" else ""
            return {"state": self._state, "message": message}

    def stop(self, timeout=5.0):
        with self._condition:
            self._closing = True
            self._mail.clear()
            self._tracks.clear()
            self._departed.clear()
            self._interruptions.clear()
            self._completed.clear()
            self._discontinuities.clear()
            self._reverify.clear()
            self._local_views.clear()
            self._context.clear()
            self._last_frame.clear()
            self._last_mail.clear()
            self._last_detail.clear()
            self._condition.notify_all()
        self._worker.join(timeout)
        with self._condition:
            if self._worker.is_alive():
                return False
            self._state = "stopped"
            return True

    def _expire(self, now):
        for departed in self._departed.values():
            for key, (_, expiry) in tuple(departed.items()):
                if expiry < now:
                    del departed[key]
        for cam, at in tuple(self._last_frame.items()):
            if now - at > 8:
                self._tracks.pop(cam, None)
                self._departed.pop(cam, None)
                self._interruptions.pop(cam, None)
                self._mail.pop(cam, None)
                self._context.pop(cam, None)
                self._local_views.pop(cam, None)
                self._discontinuities = {key for key in self._discontinuities if key[0] != cam}
                self._reverify = {key: at for key, at in self._reverify.items() if key[0] != cam}
                self._last_mail.pop(cam, None)
                self._last_detail.pop(cam, None)
                del self._last_frame[cam]
        for key, row in tuple(self._completed.items()):
            if now - row[2] > 8:
                del self._completed[key]

    def _valid(self, camera, t):
        if self._tracks.get(camera, {}).get(t.segment) is t:
            return True
        departed = self._departed.get(camera, {}).get(t.segment)
        return departed is not None and departed[0] is t and time.monotonic() <= departed[1]

    def _run(self):
        try:
            models = self._factory(self._settings)
            models.prepare_differ()
            initializer = getattr(models, "prepare_differ_worker", None)
            if initializer is not None:
                initializer()
            if self._legacy and self._prewarm:
                warm_tracking = getattr(models, "prepare_tracking_models", None)
                if warm_tracking is not None:
                    warm_tracking()
            with self._condition:
                self._state = "ready"
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closing or self._mail, timeout=1.0)
                    if self._closing:
                        return
                    self._expire(time.monotonic())
                    if not self._mail:
                        continue
                    camera, (stamp, image, detections, original) = self._mail.popitem(last=False)
                    tracks = [t for t in self._due(camera, stamp) if original.get(t.segment) is t]
                    tracks.extend(t for t, _ in self._departed[camera].values()
                                  if original.get(t.segment) is t and len(t.crops) == 2
                                  and stamp >= t.next_sample)
                    for t in tracks:
                        t.last_attempt = stamp
                    detail = set()
                    if self._detail_retry and stamp - self._last_detail.get(camera, -math.inf) >= 1:
                        detail = {t.raw for t in tracks if t.near_misses >= 2 and 0 < stamp - t.quality_at <= 1
                                  and self._tracks[camera].get(t.segment) is t}
                        if detail:
                            self._last_detail[camera] = stamp
                if not tracks or time.monotonic() - stamp > 1.5:
                    continue
                pose_options = {}
                if detail:
                    pose_options["detail_tracks"] = detail
                if self._partial_pose:
                    pose_options["partial_tracks"] = {t.raw for t in tracks}
                clean = models.clean_crops(image, detections, **pose_options)
                local_vectors = {}
                if self._legacy:
                    with self._condition:
                        eligible = [t.raw for t in tracks if t.raw in clean and self._valid(camera, t)]
                    if eligible:
                        vectors = models.osnet([clean[raw].image for raw in eligible])
                        local_vectors = dict(zip(eligible, vectors, strict=True))
                ready = []
                with self._condition:
                    for t in tracks:
                        if not self._valid(camera, t) or stamp < t.next_sample:
                            continue
                        diagnostics = getattr(models, "last_crop_diagnostics", {})
                        t.record_pose(stamp, diagnostics.get(t.raw, {}))
                        crop = clean.get(t.raw)
                        if crop is None:
                            # Original SPD skips a poor image without discarding
                            # prior clean observations on the uninterrupted track.
                            # Unmatched/ambiguous poses and unknown failures reset.
                            reason = diagnostics.get(t.raw, {}).get("reason_code")
                            if (not self._legacy or self._partial_pose
                                    or reason not in ("blur", "keypoints", "pose_missing")):
                                t.crops.clear()
                                t.bank.clear()
                            t.next_sample = stamp + .3
                            continue
                        if self._legacy:
                            vector = local_vectors.get(t.raw)
                            if vector is None or t.rejected:
                                continue
                            local = self._local_views[camera]
                            previous = local.get(t.segment)
                            if previous is not None and float(vector @ previous[1]) < self._local_veto:
                                if not self._veto_verify:
                                    t.rejected = True
                                    t.crops.clear()
                                    t.bank.clear()
                                    self._completed.pop((camera, t.segment), None)
                                    self._discontinuities.add((camera, t.segment))
                                    continue
                                # Only views a moment apart are comparable. A
                                # person may simply have turned since an older
                                # one. The number stays on the track; earlier
                                # crops are dropped and this one starts the
                                # cohort that confirms or contradicts it.
                                if stamp - previous[0] <= 2.5:
                                    t.crops.clear()
                                    t.bank.clear()
                                    t.verify = True
                                    self._completed.pop((camera, t.segment), None)
                                    self._reverify[camera, t.segment] = max(
                                        previous[0], self._reverify.get((camera, t.segment), -math.inf))
                            local[t.segment] = (stamp, vector.copy())
                        t.crops.append((stamp, crop.image))
                        t.next_sample = stamp + .30
                        if t.bank or len(t.crops) == 3:
                            ready.append((t, t.crops, list(t.bank)))
                            t.encoding_views = len(t.crops) + len(t.bank)
                            t.crops = []
                            t.encoding = True
                if not ready:
                    continue
                # Unnumbered people first, then deadline numbers awaiting
                # their verdict, then first profiles, then routine refreshes.
                if self._prioritize:
                    ready.sort(key=lambda job: (not job[0].pending, not (job[0].retry_appearance or job[0].verify),
                                                job[0].published_views > 0))
                else:
                    ready.sort(key=lambda job: not job[0].pending)
                for t, crops, bank in ready:
                    with self._condition:
                        if self._closing or not self._valid(camera, t) or (bank and not (self._legacy or t.pending)):
                            t.encoding = False
                            continue
                        refresh = (self._prioritize and not t.pending and not t.retry_appearance
                                   and not t.verify and t.published_views > 0)
                    if time.monotonic() - crops[0][0] > 8:
                        with self._condition:
                            t.encoding = False
                        continue
                    if refresh:
                        # A refresh yields between crops to a newly arrived
                        # person. Its crops are simply collected again later.
                        features = []
                        for _, crop in crops:
                            with self._condition:
                                if (self._closing or not self._valid(camera, t)
                                        or self._postponed(t, stamp, self._urgent())):
                                    t.encoding = False
                                    features = None
                                    break
                            features.append(np.asarray(models.differ([crop]), dtype=np.float32))
                        if features is None:
                            continue
                        if any(part.shape != (1, 1024) for part in features):
                            raise ValueError("Invalid appearance vectors.")
                        features = np.concatenate(features)
                    else:
                        features = np.asarray(models.differ([crop for _, crop in crops]), dtype=np.float32)
                    if features.shape != (len(crops), 1024) or not np.isfinite(features).all():
                        raise ValueError("Invalid appearance vectors.")
                    norms = np.linalg.norm(features, axis=1, keepdims=True)
                    if not np.isfinite(norms).all() or (norms < 1e-8).any():
                        raise ValueError("Invalid appearance norms.")
                    bank.extend((at, vec) for (at, _), vec in zip(crops, features / norms))
                    features = np.stack([vec for _, vec in bank])
                    agrees = features @ features.T + 1e-6 >= self._coherence
                    coherent = any(agrees[i, j] and agrees[i, -1] and agrees[j, -1]
                                   for j in range(len(bank)-1) for i in range(j))
                    with self._condition:
                        t.encoding = False
                        if (self._closing or not self._valid(camera, t)
                                or (len(bank) > 3 and not (self._legacy or t.pending))
                                or time.monotonic() - bank[0][0] > 8):
                            continue
                        last_capture = crops[-1][0]
                        if (self._legacy or t.pending) and len(bank) < 5:
                            t.bank = bank
                            t.next_sample = last_capture + .3
                        else:
                            t.bank.clear()
                            if coherent or len(bank) == 5:
                                t.next_sample = last_capture + (
                                    self._retry_interval if t.retry_appearance else self._refresh)
                        # A fresh contradiction must revoke previously published
                        # pending support, even if its older three views agreed.
                        # The gallery independently validates the newest view.
                        # The original coordinator selects its own largest
                        # coherent subset. It needs all chronological views,
                        # including a weak final one, to make that decision.
                        if not self._legacy and not coherent and not (t.pending and t.published_views):
                            continue
                        features.setflags(write=False)
                        t.verify = False
                        t.published_views, t.published_at = (len(bank), last_capture) if coherent else (0, -math.inf)
                        self._completed[camera, t.segment] = (camera, t.segment, last_capture, features, bank[0][0])
                        self._completed.move_to_end((camera, t.segment))
                        if len(self._completed) > 256:
                            self._completed.popitem(last=False)
        except Exception:
            with self._condition:
                self._state = "unavailable"
                self._mail.clear()
                self._completed.clear()
                self._reverify.clear()
                self._tracks.clear()
                self._departed.clear()
        finally:
            with self._condition:
                if self._closing:
                    self._state = "stopped"
