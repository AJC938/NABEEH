"""Own live camera resources without touching the prerecorded pipeline/database."""
from __future__ import annotations

import threading
import time
import copy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from .capture import CameraCapture, CameraSpec, Credentials
from .tracking import LiveTrackingWorker, _annotate


@dataclass(frozen=True)
class Preview:
    image: np.ndarray
    captured_at: float
    analyzed: bool
    people_count: int | None


class LiveCameraSystem:
    """One process-local controller shared across dashboard reruns.

    Decoders and inference run independently. Passwords belong only to capture
    objects; this controller never serializes connections or saves credentials.
    """

    def __init__(self, *, capture_factory=CameraCapture, worker_factory=LiveTrackingWorker,
                 clock=time.monotonic):
        self._capture_factory = capture_factory
        self._worker_factory = worker_factory
        self._clock = clock
        self._lock = threading.RLock()
        self._actions = threading.Lock()
        self._captures: dict[str, Any] = {}
        self._specs: tuple[CameraSpec, ...] = ()
        self._worker = None
        self._tracking_requested = True
        self._identity_cache = {"state": "paused", "message": "Connect cameras to start Global ID verification.",
                                "people": [], "tracks": [], "history": {}}

    @property
    def specs(self) -> tuple[CameraSpec, ...]:
        with self._lock:
            return self._specs

    @property
    def running(self) -> bool:
        with self._lock:
            return bool(self._captures)

    @property
    def tracking_enabled(self) -> bool:
        with self._lock:
            return self._tracking_requested

    def connect(self, specs: list[CameraSpec], credentials: dict[str, Credentials],
                *, tracking: bool = True) -> None:
        if not specs or len({s.camera_id for s in specs}) != len(specs):
            raise ValueError("Use a distinct ID for every camera.")
        if any(s.camera_id not in credentials for s in specs):
            raise ValueError("Enter a login for every camera.")
        new_captures = {s.camera_id: self._capture_factory(s, credentials[s.camera_id]) for s in specs}
        new_worker = self._worker_factory({cid: getattr(capture, "peek", capture.snapshot)
                                          for cid, capture in new_captures.items()})
        with self._actions:
            self._stop_current()
            try:
                for capture in new_captures.values():
                    capture.start()
                new_worker.set_enabled(tracking)
            except Exception:
                new_worker.stop()
                for capture in new_captures.values():
                    capture.stop()
                raise RuntimeError("Could not start the live cameras. Check the local FFmpeg installation.") from None
            with self._lock:
                self._specs = tuple(specs)
                self._captures = new_captures
                self._worker = new_worker
                self._tracking_requested = bool(tracking)

    def _stop_current(self) -> None:
        with self._lock:
            captures, worker = self._captures, self._worker
            self._captures, self._specs, self._worker = {}, (), None
        # Stop decoders first so a late inference cannot acquire more frames.
        for capture in captures.values():
            capture.stop()
        if worker is not None:
            worker.stop()
            if hasattr(worker, "identity_snapshot"):
                snapshot = worker.identity_snapshot()
                with self._lock:
                    self._identity_cache = ({"assignment_policy": "track_first"}
                                            if snapshot.get("assignment_policy") == "track_first" else snapshot)

    def identity_health(self):
        with self._lock:
            worker = self._worker
        if worker is None:
            return "paused", "Connect cameras to start Global ID verification."
        return worker.identity_health()

    def identity_snapshot(self, selected_gid=None) -> dict:
        with self._lock:
            worker = self._worker
            cached = copy.deepcopy(self._identity_cache)
        if worker is not None and hasattr(worker, "identity_snapshot"):
            return worker.identity_snapshot(selected_gid)
        if cached.get("assignment_policy") == "track_first":
            from .track_service import disconnected_snapshot
            cached.update(disconnected_snapshot(selected_gid))
        cached.update(state="paused", message="Connect cameras to start Global ID verification.")
        for person in cached.get("people", []):
            person["active_cameras"] = []
            person["status"] = "last_seen"
        return cached

    def stop(self) -> None:
        with self._actions:
            self._stop_current()

    def set_tracking(self, enabled: bool) -> None:
        with self._lock:
            self._tracking_requested = bool(enabled)
            worker = self._worker
        if worker is not None:
            worker.set_enabled(enabled)

    def set_pose(self, camera_id: str, enabled: bool) -> bool:
        """Toggle exact-frame skeleton evidence for a connected camera only."""
        with self._lock:
            worker = self._worker
            if camera_id not in self._captures or worker is None or not hasattr(worker, "set_pose"):
                return False
            return worker.set_pose(camera_id, enabled)

    def request_identity_settings(self, options):
        with self._actions:
            with self._lock:
                worker = self._worker
            if worker is not None:
                worker.request_identity_settings(options)

    def status(self, camera_id: str) -> dict:
        with self._lock:
            capture, worker = self._captures.get(camera_id), self._worker
        if capture is None:
            return {"state": "disconnected", "decode_fps": 0.0, "frame_age": None,
                    "frames": 0, "reconnects": 0, "message": "Connect this camera to begin.",
                    "pose_state": "off", "pose_message": "Pose display is off.",
                    "fall_state": "off", "fall_message": "Connect the camera to monitor possible falls."}
        status = dict(capture.status())
        status["tracking_enabled"] = bool(worker is not None and worker.enabled)
        status["tracking_error"] = worker.error(camera_id) if worker is not None else None
        result = worker.result(camera_id) if worker is not None else None
        age = status.get("frame_age")
        same_connection = (result is not None and status["tracking_enabled"]
                           and result.connection_id == status.get("connection_id", result.connection_id)
                           and getattr(result, "generation", None) == status.get("generation", getattr(result, "generation", None)))
        pose_state, pose_message = (worker.pose_health(camera_id) if worker is not None
                                   and hasattr(worker, "pose_health") else ("off", "Pose display is off."))
        if pose_state == "ready" and not same_connection:
            pose_state, pose_message = "loading", "Waiting for fresh pose evidence."
        status["pose_state"], status["pose_message"] = pose_state, pose_message
        fall_state, fall_message = (worker.fall_health(camera_id) if worker is not None
                                   and hasattr(worker, "fall_health") else ("off", "Fall monitoring is off."))
        if fall_state == "ready" and (not same_connection or self._clock() - result.captured_at > 1.):
            fall_state, fall_message = "loading", "Waiting for fresh fall-monitoring evidence."
        status["fall_state"], status["fall_message"] = fall_state, fall_message
        analysis_age = self._clock() - result.captured_at if same_connection else None
        status["analyzed_frame_age"] = analysis_age
        status["stage_timings"] = dict(getattr(result, "timings", {})) if same_connection else {}
        fresh = (analysis_age is not None and 0 <= analysis_age <= 1.0 and age is not None and age <= 1.0)
        status["inference_fps"] = result.inference_fps if fresh else 0.0
        return status

    def observation(self, camera_id: str, *, video_only: bool = False):
        """Read original pixels plus the result produced from those exact pixels, if fresh."""
        with self._lock:
            capture, worker = self._captures.get(camera_id), self._worker
        if capture is None:
            return None
        frame = capture.peek()
        if frame is None:
            return None
        if video_only:
            return frame.image, frame.captured_at, frame.sequence, frame.connection_id, frame.generation, None
        result = worker.result(camera_id) if worker is not None and worker.enabled else None
        if (result is not None and result.source_image is not None
                and result.connection_id == frame.connection_id and result.generation == frame.generation
                and result.sequence <= frame.sequence and 0 <= self._clock() - result.captured_at <= 0.5):
            return result.source_image, result.captured_at, result.sequence, result.connection_id, result.generation, result.rows
        return frame.image, frame.captured_at, frame.sequence, frame.connection_id, frame.generation, None

    def preview(self, camera_id: str) -> Preview | None:
        with self._lock:
            capture, worker = self._captures.get(camera_id), self._worker
        if capture is None:
            return None
        frame = getattr(capture, "peek", capture.snapshot)()
        if frame is None:
            return None
        result = worker.result(camera_id) if worker is not None and worker.enabled else None
        if (result is not None and result.connection_id == frame.connection_id
                and getattr(result, "generation", None) == getattr(frame, "generation", None)
                and result.sequence <= frame.sequence
                and 0 <= self._clock() - result.captured_at <= 0.5):
            # Return the analyzed frame itself, never paste its boxes onto newer pixels.
            if result.image is not None:
                return Preview(result.image, result.captured_at, True, result.people_count)
            people = [SimpleNamespace(track_id=row["track_id"], box=row["bbox"], cls="person")
                      for row in result.rows]
            labels = {row["track_id"]: row for row in result.rows} if result.identity_enabled else None
            picture, count = _annotate(result.source_image, people, camera_id, labels)
            return Preview(picture, result.captured_at, True, count)
        return Preview(frame.image, frame.captured_at, False, None)
