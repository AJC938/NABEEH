"""Latest-frame live detection and camera-local tracking, independent of capture.

The worker owns all model state. Readers return immutable capture snapshots; neither
the Streamlit rendering thread nor the camera decoder ever waits for inference.
Shared identity evidence runs in a separate worker. It never writes the
prerecorded search database or blocks camera capture.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field, replace
from contextlib import nullcontext
from typing import Any, Callable, Protocol
from types import SimpleNamespace

import cv2
import numpy as np

from .model_lock import GPU_EXECUTION_LOCK, gpu_execution
from .detection_geometry import OcclusionBox, TrackingDetections
from .calibrated_display import CalibratedDisplay


class CapturedFrame(Protocol):
    image: np.ndarray
    sequence: int
    captured_at: float
    connection_id: int


class Tracker(Protocol):
    def update(self, image: np.ndarray) -> list[Any]: ...


@dataclass(frozen=True)
class TrackingResult:
    camera_id: str
    image: np.ndarray | None
    sequence: int
    captured_at: float
    connection_id: int
    people_count: int
    inference_fps: float
    processed_at: float
    generation: str | None = None
    identities: tuple[dict, ...] = ()
    source_image: np.ndarray | None = None
    rows: tuple[dict, ...] = ()
    identity_enabled: bool = True
    timings: dict[str, float | None] = field(default_factory=dict)


@dataclass
class _CameraState:
    connection_key: tuple[Any, Any]
    tracker: Tracker | None = None
    sequence: int | None = None
    last_processed_at: float | None = None
    inference_fps: float = 0.0
    retry_at: float = 0.0
    tracker_epoch: int = 0
    last_published_at: float | None = None


# Ultralytics' BaseTrack counter is global even when YOLO instances are separate.
# Its value is scoped to one live camera for the duration of each update.
_ULTRALYTICS_TRACKER_LOCK = threading.Lock()


def _person_sized(rows, smallest):
    """Tracked boxes big enough to be a person in the room: the longer side reaches ``smallest`` pixels.

    The detector also fires on figures far outside a window and on printed
    pictures. Such a box is never boxed, counted or numbered.
    """
    return [row for row in rows if max(row[2] - row[0], row[3] - row[1]) >= smallest]


class _LocalYoloTracker:
    def __init__(self, camera_id: str | None = None) -> None:
        # Lazy imports keep dashboard startup and the disabled worker lightweight.
        import torch
        from ultralytics import YOLO
        from src import config

        settings = config.load("thresholds")["pipeline"]
        display = settings.get("live_display_calibrations", {}).get(camera_id)
        self._display_filter = CalibratedDisplay(display) if display else None
        model_path = config.project_path(str(settings["model"]))
        tracker_path = config.project_path(str(settings["tracker"]))
        # Passing an absent model name to YOLO can trigger a network download.
        if not model_path.is_file() or not tracker_path.is_file():
            raise FileNotFoundError("The local live-tracking model or tracker settings are missing.")
        self.model = YOLO(str(model_path))
        # Install after tracker initialization. Ultralytics refreshes its own
        # callbacks in place on track(), preserving this per-model hook order.
        from ultralytics.trackers import register_tracker
        register_tracker(self.model, persist=True)
        self.model.add_callback("on_predict_start", self._capture_raw_tracking_evidence)
        self._occlusion_blockers = ()
        self.imgsz = min(int(settings["imgsz"]), 768)
        self.conf = float(settings["conf"])
        self.min_side = float(settings.get("live_min_person_side", 0.))
        if not 0 <= self.min_side < math.inf:
            raise ValueError("The smallest live person box must be a number of pixels.")
        self.tracker_path = str(tracker_path)
        mps = getattr(torch.backends, "mps", None)
        self.device = ("mps" if mps is not None and mps.is_available()
                       else "cuda:0" if torch.cuda.is_available() else "cpu")
        self._counter = 0

    def _capture_raw_tracking_evidence(self, predictor) -> None:
        """Preserve unmatched boxes at ByteTrack's existing CPU boundary.

        Ultralytics replaces detector results with confirmed tracks. The raw
        detections it drops still describe possible occluders. Capture them
        using the exact source row indices returned by ByteTrack, without a
        second detector pass, GPU transfer, or geometric matching guess.
        """
        for tracker in predictor.trackers:
            if getattr(tracker, "_spd_occlusion_capture", False):
                continue
            original_update = tracker.update

            def update(results, *args, _original=original_update, **kwargs):
                # The Ultralytics tracking callback has already moved these
                # post-NMS boxes to NumPy on CPU. Own a tiny geometry copy.
                rows = np.asarray(results.data).copy()
                source_indices = None
                display = getattr(self, "_display_filter", None)
                if display is not None and args:
                    kept = display.keep_indices(rows, args[0])
                    if len(kept) != len(rows):
                        source_indices = kept
                        results = results[kept]
                        rows = rows[kept]
                        features = kwargs.get("feats")
                        if features is not None and len(features):
                            kwargs["feats"] = features[kept]
                tracks = _original(results, *args, **kwargs)
                values = np.asarray(tracks)
                assigned = (set(values[:, -1].astype(int).tolist())
                            if values.ndim == 2 and values.shape[0] else set())
                self._occlusion_blockers = tuple(
                    OcclusionBox(tuple(float(v) for v in row[:4]), float(row[-2]))
                    for index, row in enumerate(rows)
                    if index not in assigned and int(row[-1]) == 0)
                if assigned and source_indices is not None:
                    # Ultralytics indexes its unfiltered detector result using
                    # the source row carried in each ByteTrack output.
                    tracks = values.copy()
                    tracks[:, -1] = source_indices[values[:, -1].astype(int)]
                return tracks

            tracker.update = update
            tracker._spd_occlusion_capture = True

    def update_latest(self, reader, expected_frame, *, clock, max_age):
        """Pick pixels after the GPU queue, then return their matching metadata."""
        queued_at = clock()
        with GPU_EXECUTION_LOCK:
            admitted_at = clock()
            frame = reader()
            if (frame is None or frame.connection_id != expected_frame.connection_id
                    or getattr(frame, "generation", None) != getattr(expected_frame, "generation", None)
                    or frame.sequence < expected_frame.sequence
                    or not 0 <= clock() - frame.captured_at <= max_age):
                return None
            started_at = clock()
            detections = self.update(np.array(frame.image, copy=True))
            self.last_update_timings = {
                "queue_seconds": max(0.0, admitted_at - queued_at),
                "model_seconds": max(0.0, clock() - started_at),
            }
            return frame, detections

    def update(self, image: np.ndarray) -> list[Any]:
        from ultralytics.trackers.basetrack import BaseTrack
        from src.models.yolo import Detection

        with gpu_execution(self.device), _ULTRALYTICS_TRACKER_LOCK:
            self._occlusion_blockers = ()
            previous_counter = BaseTrack._count
            BaseTrack._count = self._counter
            try:
                result = self.model.track(
                    image, persist=True, imgsz=self.imgsz, conf=self.conf,
                    classes=[0], tracker=self.tracker_path, device=self.device,
                    verbose=False,
                )[0]
            finally:
                self._counter = int(BaseTrack._count)
                BaseTrack._count = previous_counter
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                return TrackingDetections(occlusion_blockers=self._occlusion_blockers)
            # Tracked Boxes rows are xyxy, track_id, confidence, class. Move
            # the complete result once; separate field .tolist() calls would
            # each transfer/synchronize GPU views. Keep transfer under the
            # shared GPU lock along with inference and result completion.
            values = boxes.data
            if hasattr(values, "detach"):
                values = values.detach()
            if hasattr(values, "cpu"):
                values = values.cpu()
            return TrackingDetections(
                (Detection(int(row[-3]), "person", tuple(row[:4]), float(row[-2]))
                 for row in _person_sized(values.tolist(), self.min_side)),
                occlusion_blockers=self._occlusion_blockers)


def _default_tracker_factory(camera_id: str) -> Tracker:
    return _LocalYoloTracker(camera_id)


TRACK_ID_STATES = frozenset({"TRACK_ASSIGNED", "TRACK_RECOVERED"})
_NUMBERED_STATES = TRACK_ID_STATES | {"CONFIRMED", "MATCHED", "NEW"}


def published_global_id(decision):
    return decision.get("global_id") if decision.get("state") in _NUMBERED_STATES else None


def observed_rows(detections, labels):
    """Join current-frame person boxes to the numbers assigned by the active policy."""
    output = []
    for det in detections:
        if det.cls != "person":
            continue
        box = tuple(map(float, det.box))
        if len(box) != 4 or not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
            continue
        raw = int(det.track_id)
        decision = (labels or {}).get(raw, {})
        state = decision.get("state", "IDENTIFYING")
        gid = published_global_id(decision)
        row = {"track_id": raw, "global_id": gid, "bbox": box,
                       "confidence": float(det.conf), "segment": decision.get("segment", str(raw)),
                       "state": state, "recovery_only": bool(decision.get("recovery_only"))}
        if decision.get("progress"):
            row["progress"] = decision["progress"]
        if gid and decision.get("recovery_basis") in {"differ", "tracker", "position", "shared_view"}:
            row["recovery_basis"] = decision["recovery_basis"]
            if decision.get("recovery_scope") in {"same_camera", "cross_camera"}:
                row["recovery_scope"] = decision["recovery_scope"]
        output.append(row)
    return tuple(output)


def _compact_label(identity, gid):
    if gid is not None:
        return str(gid)
    state = identity.get("state", "IDENTIFYING")
    if state == "RECOVERING":
        return f"T{identity['track_id']} Recovering"
    if state != "OCCLUDED" and identity.get("recovery_only") is True:
        return "Recovering"
    return {"OCCLUDED": "Occluded", "UNRESOLVED_RECOVERY": "Recovering",
            "LOW_CONFIDENCE": "Low confidence", "IDENTIFYING": "Identifying"}.get(state, "Verifying")


def _label_position(box, size, image_size, occupied):
    """Keep short labels in-frame and avoid other labels where space permits."""
    x1, y1, x2, y2 = box
    label_width, label_height = size
    width, height = image_size
    label_width, label_height = min(width, label_width), min(height, label_height)
    positions = [(x1, y1 - label_height), (x1, y1 + 2), (x1, y2 + 2),
                 (x2 - label_width, y1 - label_height)]
    positions += [(x1, y1 + offset * (label_height + 2)) for offset in (-2, 2, -3, 3)]
    best, best_overlap = None, float("inf")
    for x, y in positions:
        x, y = max(0, min(x, width - label_width)), max(0, min(y, height - label_height))
        candidate = (x, y, x + label_width, y + label_height)
        overlap = sum(max(0, min(candidate[2], old[2]) - max(candidate[0], old[0])) *
                      max(0, min(candidate[3], old[3]) - max(candidate[1], old[1])) for old in occupied)
        if overlap < best_overlap:
            best, best_overlap = candidate, overlap
            if not overlap:
                break
    return best


def _annotate(image: np.ndarray, detections: list[Any], camera_id: str,
              identities: dict[int, dict] | None = None) -> tuple[np.ndarray, int]:
    """Draw current detections with confirmed global or unnumbered pending labels."""
    out = image.copy()
    height, width = out.shape[:2]
    people = 0
    labels_to_draw = []
    for detection in detections:
        if detection.cls != "person":
            continue
        coords = tuple(float(v) for v in detection.box)
        if len(coords) != 4 or not all(math.isfinite(v) for v in coords):
            continue
        x1, y1, x2, y2 = coords
        x1, x2 = max(0, min(width - 1, int(x1))), max(0, min(width - 1, int(x2)))
        y1, y2 = max(0, min(height - 1, int(y1))), max(0, min(height - 1, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue
        people += 1
        identity = identities.get(int(detection.track_id), {}) if identities is not None else None
        gid = published_global_id(identity) if identity is not None else None
        color = (90, 205, 120) if identity is None or gid is not None else (80, 185, 230)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = (_compact_label(dict(identity, track_id=int(detection.track_id)), gid)
                 if identity is not None else f"{camera_id} / T{int(detection.track_id)}")
        labels_to_draw.append((label, color, (x1, y1, x2, y2)))
    occupied = []
    for label, color, box in labels_to_draw:
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        left, top, right, bottom = _label_position(box, (text_width + 4, text_height + 6),
                                                  (width, height), occupied)
        occupied.append((left, top, right, bottom))
        cv2.rectangle(out, (left, top), (right - 1, bottom - 1), color, -1)
        cv2.putText(out, label, (left + 2, bottom - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    out.setflags(write=False)
    return out, people


class LiveTrackingWorker:
    """Fair, single-thread model scheduling over latest-only capture readers.

    A reader is a quick non-consuming snapshot operation. Each camera receives at
    most one inference per round. Reconnection, or disabling then re-enabling AI,
    creates fresh per-camera tracker state. In-flight work cannot publish across
    an enable epoch. Error messages are fixed text: exceptions can contain RTSP
    credentials and must never reach the UI or logs.
    """

    def __init__(
        self,
        readers: dict[str, Callable[[], CapturedFrame | None]],
        tracker_factory: Callable[[str], Tracker] | None = None,
        *,
        max_frame_age_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        poll_interval_s: float = 0.02,
        identity_factory: Callable | None = None,
        annotate: bool = True,
        pose_factory: Callable | None = None,
        fall_settings: dict | None = None,
        fall_factory: Callable | None = None,
    ) -> None:
        if max_frame_age_s <= 0 or poll_interval_s <= 0:
            raise ValueError("Live tracking intervals must be positive.")
        self._readers = dict(readers)
        self._annotate_frames = annotate
        self._factory = tracker_factory or _default_tracker_factory
        # Tests/custom trackers opt in explicitly; normal live cameras use the shared service.
        self._identity_factory = identity_factory
        if tracker_factory is None and identity_factory is None:
            self._identity_factory = self._default_identity_factory
        self._identity = None
        self._identity_error = False
        self._identity_revision = self._applied_identity_revision = 0
        self._compute_options = {}
        self._active_compute_options = {}
        self._initial_identity_settings = None
        self._pose_factory = pose_factory
        self._pose_model = None
        self._pose_requested = {camera: False for camera in readers}
        self._pose_revisions = {camera: 0 for camera in readers}
        self._pose_reports = {}
        self._pose_retry_at = {}
        self._fall_detector = None
        self._fall_reports = {}
        self._fall_error = False
        self._fall_max_age_s = max_frame_age_s
        try:
            if fall_settings is None:
                from src import config
                fall_settings = config.load("thresholds").get("fall", {"enabled": False})
            if not isinstance(fall_settings, dict) or not isinstance(fall_settings.get("enabled", True), bool):
                raise ValueError("Invalid fall settings.")
            self._fall_enabled = fall_settings.get("enabled", True)
            if self._fall_enabled:
                self._fall_max_age_s = min(max_frame_age_s, float(fall_settings.get("max_frame_age_seconds", .75)))
                if not math.isfinite(self._fall_max_age_s) or self._fall_max_age_s <= 0:
                    raise ValueError("Invalid fall frame age.")
                if fall_factory is None:
                    from .fall_detection import FallDetector
                    fall_factory = FallDetector
                self._fall_detector = fall_factory(fall_settings, clock=clock)
        except Exception:
            # A safety feature failure cannot disable ordinary tracking or IDs.
            self._fall_enabled, self._fall_error = True, True
        self._max_frame_age_s = max_frame_age_s
        self._clock = clock
        self._poll_interval_s = poll_interval_s
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._enabled = False
        self._epoch = 0
        self._results: dict[str, TrackingResult] = {}
        self._errors: dict[str, str] = {}
        self._thread = threading.Thread(target=self._run, name="spd-live-tracking", daemon=True)
        self._thread.start()

    def _default_identity_factory(self):
        from src import config
        from src.live.identity_service import GlobalIdentityService
        if self._initial_identity_settings is None:
            self._initial_identity_settings = config.load("live_identity")
        settings = {**self._initial_identity_settings, **self._active_compute_options}
        if settings.get("assignment_policy") == "track_first":
            from .track_service import TrackIdentityService, live_catalogue
            return TrackIdentityService(live_catalogue(settings), self._readers, settings=settings)
        return GlobalIdentityService(list(self._readers), settings=settings)

    def request_identity_settings(self, options):
        """The tracking thread owns disposal and replacement of its identity service."""
        with self._lock:
            if self._stop.is_set():
                return
            self._compute_options = dict(options) if options is not None else None
            self._identity_revision += 1
            self._results.clear()
        self._wake.set()

    def identity_health(self):
        with self._lock:
            identity, enabled, failed = self._identity, self._enabled, self._identity_error
            reloading = self._identity_revision != self._applied_identity_revision
        if not enabled:
            return "paused", "Person tracking is paused."
        if reloading:
            return "loading", "Applying identity compute settings."
        if failed:
            return "unavailable", "Global ID verification is unavailable. Check the camera connection and local models."
        if identity is None:
            return "loading", "Preparing Global ID verification."
        return identity.health()

    def identity_snapshot(self, selected_gid=None) -> dict:
        with self._lock:
            identity, enabled = self._identity, self._enabled
            if self._identity_revision != self._applied_identity_revision:
                return {"state": "loading", "message": "Applying identity compute settings.",
                        "people": [], "tracks": [], "history": {}}
        if identity is not None:
            snapshot = identity.snapshot(selected_gid)
            if not enabled:
                snapshot.update(state="paused", message="Person tracking and identity verification are paused.")
            return snapshot
        return {"state": "unavailable" if self._identity_error else "loading" if enabled else "paused",
                "message": "Global identity verification is preparing." if enabled else "Enable person tracking to verify Global IDs.",
                "people": [], "tracks": [], "history": {}}

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def set_enabled(self, enabled: bool) -> None:
        changed = False
        with self._lock:
            if self._stop.is_set():
                return
            if self._enabled != bool(enabled):
                self._enabled = bool(enabled)
                self._epoch += 1
                self._results.clear()
                self._errors.clear()
                self._pose_reports.clear()
                self._pose_retry_at.clear()
                self._fall_reports.clear()
                changed = True
            identity = self._identity
        if changed and identity is not None:
            identity.reset()
        self._wake.set()

    def result(self, camera_id: str) -> TrackingResult | None:
        with self._lock:
            return self._results.get(camera_id)

    def set_pose(self, camera_id: str, enabled: bool) -> bool:
        """Request optional display evidence without resetting tracking or identity."""
        with self._lock:
            if camera_id not in self._readers or self._stop.is_set():
                return False
            enabled = bool(enabled)
            if self._pose_requested[camera_id] != enabled:
                self._pose_requested[camera_id] = enabled
                self._pose_revisions[camera_id] += 1
                self._pose_reports.pop(camera_id, None)
                self._pose_retry_at.pop(camera_id, None)
                if camera_id in self._results:
                    result = self._results[camera_id]
                    self._results[camera_id] = replace(result, rows=tuple(
                        {key: value for key, value in row.items() if key != "keypoints"} for row in result.rows))
        self._wake.set()
        return True

    def pose_health(self, camera_id: str):
        with self._lock:
            if not self._pose_requested.get(camera_id) or not self._enabled:
                return "off", "Pose display is off."
            return self._pose_reports.get(camera_id, ("loading", "Waiting for fresh pose evidence."))

    def fall_health(self, camera_id: str):
        with self._lock:
            if not self._fall_enabled or not self._enabled:
                return "off", "Fall monitoring is off."
            if self._fall_error:
                return "unavailable", "Fall monitoring is unavailable. Check its settings and local pose model."
            return self._fall_reports.get(camera_id, ("loading", "Waiting for fresh fall-monitoring evidence."))

    def error(self, camera_id: str) -> str | None:
        with self._lock:
            return self._errors.get(camera_id)

    def stop(self, timeout: float = 3.0) -> bool:
        started = time.monotonic()
        self._stop.set()
        with self._lock:
            self._enabled = False
            self._epoch += 1
            self._results.clear()
            self._errors.clear()
        self._wake.set()
        if threading.current_thread() is not self._thread:
            self._thread.join(max(0.0, timeout))
        with self._lock:
            identity = self._identity
        identity_stopped = identity.stop(max(0.0, timeout - (time.monotonic() - started))) if identity is not None else True
        return not self._thread.is_alive() and identity_stopped

    def _current(self, epoch: int) -> bool:
        with self._lock:
            return self._enabled and self._epoch == epoch and not self._stop.is_set()

    def _error(self, camera_id: str, epoch: int, message: str) -> None:
        with self._lock:
            if self._enabled and self._epoch == epoch and not self._stop.is_set():
                self._errors[camera_id] = message
                self._results.pop(camera_id, None)

    def _run(self) -> None:
        states: dict[str, _CameraState] = {}
        observed_epoch = -1
        cameras = list(self._readers)
        while not self._stop.is_set():
            with self._lock:
                enabled, epoch = self._enabled, self._epoch
                revision = self._identity_revision
            if revision != self._applied_identity_revision:
                # stop() only succeeds after the encoder, owner and catalogue lease have closed.
                # Raw decoder threads remain available while a slow model call finishes.
                if self._identity is not None and not self._identity.stop(timeout=0.1):
                    continue
                with self._lock:
                    self._identity = None
                    if revision != self._identity_revision or self._stop.is_set():
                        continue
                    self._active_compute_options = self._compute_options
                    self._identity_error = self._compute_options is None
                    self._applied_identity_revision = revision
                    self._results.clear()
                if self._fall_detector is not None:
                    self._fall_detector.reset()
            if epoch != observed_epoch:
                states.clear()
                if self._fall_detector is not None:
                    self._fall_detector.reset()
                observed_epoch = epoch
            if not enabled:
                self._wake.wait(self._poll_interval_s)
                self._wake.clear()
                continue
            if self._identity_factory is not None and self._identity is None and not self._identity_error:
                try:
                    identity = self._identity_factory()
                    with self._lock:
                        self._identity = identity
                except Exception:
                    self._identity_error = True
            progressed = False
            for camera_id in cameras:
                if not self._current(epoch):
                    break
                try:
                    frame = self._readers[camera_id]()
                    if frame is None:
                        continue
                    captured_at = float(frame.captured_at)
                    if not math.isfinite(captured_at) or not 0 <= self._clock() - captured_at <= self._max_frame_age_s:
                        continue
                    generation = getattr(frame, "generation", None)
                    connection_key = (frame.connection_id, generation)
                    state = states.get(camera_id)
                    if state is None or state.connection_key != connection_key:
                        state = states[camera_id] = _CameraState(connection_key)
                        with self._lock:
                            self._results.pop(camera_id, None)
                            self._pose_reports.pop(camera_id, None)
                            self._pose_retry_at.pop(camera_id, None)
                            self._fall_reports.pop(camera_id, None)
                        if self._fall_detector is not None:
                            self._fall_detector.reset(camera_id)
                    if state.sequence == frame.sequence or self._clock() < state.retry_at:
                        continue
                    if state.tracker is None:
                        state.tracker = self._factory(camera_id)
                        state.tracker_epoch += 1
                        # Loading a model can take seconds. Wait for the next round's
                        # newest capture rather than analysing the old loading frame.
                        if not self._current(epoch) or self._clock() - captured_at > self._max_frame_age_s:
                            continue
                    image = np.asarray(frame.image)
                    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
                        raise ValueError("Invalid camera image.")
                    # Capture views are immutable. Only the model's input needs
                    # a private writable copy; annotation makes its own copy of
                    # these untouched pixels after inference.
                    tracking_started_at = self._clock()
                    with self._lock:
                        pose_revision = self._pose_revisions[camera_id]
                        pose_requested = ((self._pose_requested[camera_id] or self._fall_detector is not None)
                                          and tracking_started_at >= self._pose_retry_at.get(camera_id, 0.))
                    poses, pose_seconds, pose_queue = {}, 0., 0.
                    # Keep enabled pose on the detector's exact admitted pixels.
                    # The shared reentrant slot avoids another GPU queue between models.
                    with GPU_EXECUTION_LOCK if pose_requested else nullcontext():
                        if pose_requested:
                            pose_queue = max(0., self._clock() - tracking_started_at)
                        fresh_update = getattr(state.tracker, "update_latest", None)
                        if callable(fresh_update):
                            update = fresh_update(self._readers[camera_id], frame, clock=self._clock,
                                                  max_age=self._max_frame_age_s)
                            if update is None:
                                continue
                            frame, detections = update
                            captured_at, image = frame.captured_at, np.asarray(frame.image)
                        else:
                            detections = state.tracker.update(image.copy())
                        tracking_finished_at = self._clock()
                        with self._lock:
                            pose_current = (pose_requested and (self._fall_detector is not None or
                                            (self._pose_requested[camera_id]
                                             and pose_revision == self._pose_revisions[camera_id])))
                        pose_ok = not any(d.cls == "person" for d in detections)
                        if pose_current and self._current(epoch) and any(d.cls == "person" for d in detections):
                            started_pose = self._clock()
                            try:
                                if self._pose_model is None:
                                    from .visible_pose import VisiblePose
                                    self._pose_model = (self._pose_factory or VisiblePose)()
                                poses = self._pose_model.predict(image, detections)
                                pose_ok = True
                                report = ("ready", "Pose estimation is active.")
                                retry_at = 0.
                            except Exception:
                                # Optional skeleton failure must never reset YOLO/ReID or expose URLs.
                                self._pose_model = None
                                report = ("unavailable", "Pose display is unavailable. Check the local pose model.")
                                retry_at = self._clock() + 2.
                            pose_seconds = max(0., self._clock() - started_pose)
                            with self._lock:
                                self._pose_retry_at[camera_id] = retry_at
                                if (self._pose_requested[camera_id]
                                        and pose_revision == self._pose_revisions[camera_id]):
                                    self._pose_reports[camera_id] = report
                                if self._fall_detector is not None:
                                    self._fall_reports[camera_id] = (("ready", "Fall monitoring is active.") if pose_ok
                                        else ("unavailable", "Fall monitoring is unavailable. Check the local pose model."))
                    timings = {"tracker_total_seconds": max(0.0, tracking_finished_at - tracking_started_at)}
                    model_timings = getattr(state.tracker, "last_update_timings", {})
                    for name in ("queue_seconds", "model_seconds"):
                        timings[name] = model_timings.get(name)
                    if pose_requested:
                        timings["queue_seconds"] = pose_queue + (timings["queue_seconds"] or 0.)
                        timings["pose_seconds"] = pose_seconds
                    if not self._current(epoch):
                        continue
                    if self._fall_detector is not None:
                        latest = self._readers[camera_id]()
                        if (latest is None or (latest.connection_id, getattr(latest, "generation", None))
                                != connection_key):
                            self._fall_detector.reset(camera_id)
                            continue
                    labels = None
                    submit_started_at = self._clock()
                    if self._identity_factory is not None:
                        labels = {}
                        if self._identity is not None:
                            try:
                                identity_frame = SimpleNamespace(image=frame.image, sequence=frame.sequence,
                                    captured_at=frame.captured_at, connection_id=frame.connection_id,
                                    generation=(generation, state.tracker_epoch))
                                labels = self._identity.submit(camera_id, identity_frame, detections)
                            except Exception:
                                self._identity_error = True
                    submit_finished_at = self._clock()
                    timings["identity_submit_seconds"] = max(0.0, submit_finished_at - submit_started_at)
                    rows = observed_rows(detections, labels)
                    if poses:
                        rows = tuple(dict(row, keypoints=poses[row["track_id"]])
                                     if row["track_id"] in poses else row for row in rows)
                    if self._fall_detector is not None:
                        try:
                            fall_now = self._clock()
                            if 0 <= fall_now - captured_at <= self._fall_max_age_s:
                                rows = self._fall_detector.update(camera_id,
                                    f"{epoch}:{generation}:{frame.connection_id}:{state.tracker_epoch}",
                                    frame.sequence, captured_at, rows, (image.shape[1], image.shape[0]), now=fall_now)
                            else:
                                self._fall_detector.reset(camera_id)
                                with self._lock:
                                    self._fall_reports[camera_id] = ("loading", "Waiting for fresh fall-monitoring evidence.")
                            if pose_ok and poses and 0 <= fall_now - captured_at <= self._fall_max_age_s:
                                with self._lock:
                                    self._fall_reports[camera_id] = ("ready", "Fall monitoring is active.")
                        except Exception:
                            self._fall_detector.reset(camera_id)
                            with self._lock:
                                self._fall_reports[camera_id] = ("unavailable", "Fall monitoring is unavailable. Check its settings and local pose model.")
                    # The dashboard draws once at the operator's selected size and mode.
                    annotated, people_count = (_annotate(image, detections, camera_id, labels)
                                               if self._annotate_frames else (None, len(rows)))
                    processed_at = self._clock()
                    timings["postprocess_seconds"] = max(0.0, processed_at - submit_finished_at)
                    if state.last_processed_at is not None and processed_at > state.last_processed_at:
                        cadence = 1.0 / (processed_at - state.last_processed_at)
                        state.inference_fps = (cadence if state.inference_fps == 0.0
                                               else 0.8 * state.inference_fps + 0.2 * cadence)
                    state.last_processed_at = processed_at
                    state.sequence = frame.sequence
                    result = TrackingResult(
                        camera_id=camera_id, image=annotated, sequence=frame.sequence,
                        captured_at=captured_at, connection_id=frame.connection_id,
                        people_count=people_count, inference_fps=state.inference_fps,
                        processed_at=processed_at, generation=generation,
                        source_image=image, rows=rows, identity_enabled=labels is not None,
                        identities=tuple(dict(value, local_track=tid) for tid, value in (labels or {}).items()),
                        timings=timings,
                    )
                    if self._fall_detector is not None:
                        latest = self._readers[camera_id]()
                        if (latest is None or (latest.connection_id, getattr(latest, "generation", None)) != connection_key):
                            self._fall_detector.reset(camera_id)
                            continue
                        if not 0 <= self._clock() - captured_at <= self._fall_max_age_s:
                            self._fall_detector.reset(camera_id)
                            result = replace(result, rows=tuple({key: value for key, value in row.items()
                                if key != "fall"} for row in result.rows))
                    with self._lock:
                        if (self._enabled and self._epoch == epoch and revision == self._identity_revision
                                and not self._stop.is_set()):
                            published_at = self._clock()
                            timings["capture_to_publish_seconds"] = max(0.0, published_at - captured_at)
                            timings["publish_interval_seconds"] = (None if state.last_published_at is None
                                else max(0.0, published_at - state.last_published_at))
                            state.last_published_at = published_at
                            if (not self._pose_requested[camera_id]
                                    or pose_revision != self._pose_revisions[camera_id]):
                                result = replace(result, rows=tuple({key: value for key, value in row.items()
                                    if key != "keypoints"} for row in result.rows))
                            self._results[camera_id] = result
                            self._errors.pop(camera_id, None)
                    progressed = True
                except Exception:
                    # Never include exception text: capture readers/model libraries
                    # can embed the authenticated RTSP URL in their exception.
                    self._error(camera_id, epoch, "Live AI is unavailable for this camera. Check its connection and local model.")
                    if camera_id in states:
                        states[camera_id].tracker = None
                        states[camera_id].retry_at = self._clock() + 1.0
            if not progressed:
                self._wake.wait(self._poll_interval_s)
                self._wake.clear()
        states.clear()
        if self._identity is not None:
            self._identity.stop(timeout=0.0)
