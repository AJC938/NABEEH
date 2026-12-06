"""Local identity encoders and fresh, conservative person-crop evidence.

Instances belong to the identity worker. Neither imports nor construction load
models; inference must never run on the dashboard or decoder thread. A pose
result always belongs to the exact supplied frame and is never cached/reused.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .model_lock import gpu_execution
from .detection_geometry import person_geometry, overlap_fraction


DIFFER_SHA256 = "1baeb2c7bcc291acbc5eb1d9e2bd20a1510d8f3a337fd746f15329fcc42f9cb5"
OSNET_SHA256 = "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f"
_DIFFER_IMPORT_LOCK = threading.Lock()


class ModelUnavailable(RuntimeError):
    """Fixed, public error text; underlying model exceptions stay private."""


@dataclass(frozen=True)
class CropSample:
    image: np.ndarray
    bbox: tuple[int, int, int, int]
    quality: float
    visible_keypoints: int = 0
    detection_confidence: float = 0.0


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _unit_vectors(values: Any, count: int, dimensions: int) -> np.ndarray:
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.shape != (count, dimensions) or not np.isfinite(vectors).all():
        raise ModelUnavailable("The identity model returned invalid appearance evidence.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ModelUnavailable("The identity model returned invalid appearance evidence.")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


def _box(value: Any) -> tuple[float, float, float, float] | None:
    try:
        coords = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if (len(coords) != 4 or not all(math.isfinite(item) for item in coords)
            or coords[2] <= coords[0] or coords[3] <= coords[1]):
        return None
    return coords


def _intersection(left, right) -> float:
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1]))


def _area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _iou(left, right) -> float:
    intersection = _intersection(left, right)
    return intersection / max(1e-8, _area(left) + _area(right) - intersection)


class LiveReIDModels:
    """Lazy OSNet512, verified DIFFER1024 and independent fresh YOLO pose.

    Paths in ``osnet_weights`` are relative to SPD. ``differ_weights`` and
    ``pose_model`` are relative to ``sentry_root``. Factories are dependency
    injection points for offline tests and receive no credentials/settings.
    """

    embedding_namespace = f"differ:{DIFFER_SHA256}:rgb224-imagenet-feat_bio-l2-v1"

    def __init__(self, settings: dict, *, pose_factory: Callable | None = None,
                 osnet_factory: Callable | None = None,
                 differ_factory: Callable | None = None):
        self.settings = dict(settings)
        self.root = Path(settings.get("project_root", Path(__file__).resolve().parents[2]))
        self.sentry_root = Path(settings.get(
            "sentry_root", Path(__file__).resolve().parents[3] / "ai_vision"))
        self.osnet_path = self._path(settings.get(
            "osnet_weights", "data/weights/osnet_ain_x1_0_msmt17.pth"), self.root)
        self.osnet_model = str(settings.get("osnet_model", "osnet_ain_x1_0"))
        self.differ_path = self._path(settings.get(
            "differ_weights", "weights/differ/eva02_l_bio_best.pth"), self.sentry_root)
        self.pose_path = self._path(settings.get("pose_model", "models/yolo26n-pose.pt"), self.sentry_root)
        self.differ_device = str(settings.get("differ_device", "cpu")).lower()
        if self.differ_device not in {"cpu", "mps", "cuda", "cuda:0", "auto"}:
            raise ValueError("Invalid DIFFER execution device.")
        self.differ_gpu_batch_size = int(settings.get("differ_gpu_batch_size", 1))
        if not 1 <= self.differ_gpu_batch_size <= 5:
            raise ValueError("DIFFER GPU batches must contain one to five crops.")
        quality = settings.get("quality", {})
        self.min_conf = float(quality.get("min_detection_confidence", settings.get("min_person_confidence", 0.50)))
        self.min_height = int(quality.get("min_height", settings.get("min_crop_height", 80)))
        self.min_width = int(quality.get("min_width", settings.get("min_crop_width", 32)))
        self.edge = int(quality.get("border", settings.get("edge_margin", 2)))
        self.max_overlap = float(quality.get("max_overlap", settings.get("max_crop_overlap", 0.25)))
        self.min_blur = float(quality.get("min_blur", settings.get("min_laplacian_variance", 20.0)))
        self.pose_iou = float(settings.get("pose_match_iou", 0.50))
        self.min_keypoints = int(quality.get("min_keypoints", settings.get("min_visible_keypoints", 9)))
        self.keypoint_conf = float(quality.get("keypoint_confidence", settings.get("keypoint_confidence", 0.50)))
        if (not 0 <= self.min_conf <= 1 or self.min_height < 1 or self.min_width < 1
                or self.edge < 0 or not 0 < self.max_overlap <= 1
                or not 0 < self.pose_iou <= 1 or not 1 <= self.min_keypoints <= 17
                or not 0 <= self.keypoint_conf <= 1 or not math.isfinite(self.min_blur)
                or self.min_blur < 0):
            raise ValueError("Invalid live identity evidence settings.")
        self._pose_factory, self._osnet_factory, self._differ_factory = pose_factory, osnet_factory, differ_factory
        self._pose = self._osnet = self._differ = None
        self._pose_device = "cpu"
        # Current-call scalar diagnostics only; never retain frames/crops here.
        # The identity worker reads these after clean_crops() returns.
        self.last_crop_diagnostics: dict[int, dict] = {}

    @staticmethod
    def _path(value, base: Path) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else base / path

    @staticmethod
    def _cpu_budget():
        import torch
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def _selected_differ_device(self):
        if self.differ_device == "cpu":
            return "cpu"
        import torch
        mps = getattr(torch.backends, "mps", None)
        has_mps = mps is not None and mps.is_available()
        has_cuda = torch.cuda.is_available()
        if self.differ_device == "auto":
            return "mps" if has_mps else "cuda" if has_cuda else "cpu"
        if ((self.differ_device == "mps" and not has_mps)
                or (self.differ_device.startswith("cuda") and not has_cuda)):
            raise ModelUnavailable("The selected DIFFER execution device is unavailable.")
        return self.differ_device

    def _load_osnet(self):
        if self._osnet is None:
            try:
                if self._osnet_factory is not None:
                    model = self._osnet_factory()
                else:
                    if not self.osnet_path.is_file() or self.osnet_model != "osnet_ain_x1_0":
                        raise FileNotFoundError
                    if hashlib.sha256(self.osnet_path.read_bytes()).hexdigest() != OSNET_SHA256:
                        raise ValueError("Checkpoint mismatch")
                    self._cpu_budget()
                    from src.models.reid import ReID
                    model = ReID(self.osnet_model, str(self.osnet_path), batch_size=5)
                self._osnet = model
            except Exception:
                raise ModelUnavailable("The local OSNet identity model is unavailable.") from None
        return self._osnet

    def _load_differ(self):
        if self._differ is None:
            try:
                if self._differ_factory is not None:
                    model = self._differ_factory()
                else:
                    source = self.sentry_root / "src/identity/differ_encoder.py"
                    if not source.is_file() or not self.differ_path.is_file():
                        raise FileNotFoundError
                    self._cpu_budget()
                    # SENTRY's validated wrapper temporarily owns top-level
                    # config modules. Restore them even when model load fails;
                    # never import SENTRY as SPD's already bound `src` package.
                    with _DIFFER_IMPORT_LOCK:
                        saved = {name: module for name, module in sys.modules.items()
                                 if name == "config" or name.startswith("config.")}
                        saved_eva = sys.modules.get("ee499_differ_eva_meta_bio")
                        name = "_spd_local_differ_encoder"
                        previous_wrapper = sys.modules.get(name)
                        try:
                            spec = importlib.util.spec_from_file_location(name, source)
                            if spec is None or spec.loader is None:
                                raise ImportError
                            module = importlib.util.module_from_spec(spec)
                            sys.modules[name] = module
                            spec.loader.exec_module(module)
                            model = module.DIFFEREncoder(str(self.differ_path), device="cpu", cam_id=0,
                                                         fp16=False, verify_sha=True)
                            if (model.info.get("sha256") != DIFFER_SHA256
                                    or model.info.get("embedding_dim") != 1024):
                                raise ValueError("Checkpoint mismatch")
                            # Keep the validated float32 preprocessing/weights.
                            # Device transfer shares the same lock as detector
                            # and pose to avoid concurrent Metal encoders.
                            selected = self._selected_differ_device()
                            if selected != "cpu":
                                with gpu_execution(selected):
                                    model.model = model.model.to(selected).eval()
                                    model.device = selected
                                    model.info["device"] = selected
                        finally:
                            for key in tuple(sys.modules):
                                if key == "config" or key.startswith("config."):
                                    del sys.modules[key]
                            sys.modules.update(saved)
                            if saved_eva is not None:
                                sys.modules["ee499_differ_eva_meta_bio"] = saved_eva
                            else:
                                sys.modules.pop("ee499_differ_eva_meta_bio", None)
                            if previous_wrapper is None:
                                sys.modules.pop(name, None)
                            else:
                                sys.modules[name] = previous_wrapper
                self._differ = model
            except Exception:
                raise ModelUnavailable("The verified local DIFFER identity model is unavailable.") from None
        return self._differ

    def _load_pose(self):
        if self._pose is None:
            try:
                if self._pose_factory is not None:
                    model = self._pose_factory()
                else:
                    if not self.pose_path.is_file():
                        raise FileNotFoundError
                    import torch
                    from ultralytics import YOLO
                    self._cpu_budget()
                    mps = getattr(torch.backends, "mps", None)
                    self._pose_device = ("mps" if mps is not None and mps.is_available()
                                         else "cuda:0" if torch.cuda.is_available() else "cpu")
                    model = YOLO(str(self.pose_path))
                    if getattr(model, "task", None) != "pose":
                        raise ValueError("Pose checkpoint required")
                self._pose = model
            except Exception:
                raise ModelUnavailable("The local person-pose model is unavailable.") from None
        return self._pose

    @staticmethod
    def _validate_crops(crops):
        for crop in crops:
            if (not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3
                    or crop.dtype != np.uint8 or min(crop.shape[:2]) < 1):
                raise ValueError("Appearance evidence requires non-empty BGR uint8 crops.")

    def osnet(self, crops) -> np.ndarray:
        crops = list(crops)
        self._validate_crops(crops)
        if not crops:
            return np.empty((0, 512), np.float32)
        try:
            return _unit_vectors(self._load_osnet().embed(crops), len(crops), 512)
        except ModelUnavailable:
            raise
        except Exception:
            raise ModelUnavailable("The local OSNet identity model could not encode this evidence.") from None

    def differ(self, crops) -> np.ndarray:
        crops = list(crops)
        self._validate_crops(crops)
        if not crops:
            return np.empty((0, 1024), np.float32)
        try:
            encoder = self._load_differ()
            device = str(getattr(encoder, "device", "cpu"))
            on_gpu = device.startswith(("mps", "cuda"))
            batch_size = self.differ_gpu_batch_size if on_gpu else 5
            batches = []
            for start in range(0, len(crops), batch_size):
                batch = crops[start:start + batch_size]
                # Release between small GPU batches so live detection/pose
                # can advance. CPU evidence must never hold this GPU lock.
                with gpu_execution(device) if on_gpu else nullcontext():
                    batches.append(_unit_vectors(encoder.embed(batch), len(batch), 1024))
            return np.concatenate(batches, axis=0)
        except ModelUnavailable:
            raise
        except Exception:
            raise ModelUnavailable("The verified DIFFER identity model could not encode this evidence.") from None

    def prepare_differ(self):
        """Load on the owner thread before handing work to the bounded encoder.

        Model loading temporarily binds SENTRY import modules and must finish
        before the dedicated worker starts using the already loaded encoder.
        """
        return self._load_differ()

    @staticmethod
    def prepare_differ_worker():
        """Preserve the owner's existing CPU floating-point environment.

        OSNet enables denormal flushing on the identity owner. That setting is
        thread-local, so the dedicated encoder must explicitly inherit it.
        """
        import torch
        torch.set_flush_denormal(True)

    def prepare_tracking_models(self):
        """Warm the worker's local encoders before tracking, using anonymous buffers."""
        self.osnet([np.zeros((256, 128, 3), np.uint8)])
        # Ultralytics configures its predictor and transfers weights at the
        # first prediction. Use the same GPU slot, size and device as a live
        # crop check, and never submit this warm-up frame to the gallery.
        with gpu_execution(lambda: self._pose_device):
            pose = self._load_pose()
            pose.predict(np.zeros((540, 960, 3), np.uint8), imgsz=768, conf=.25,
                         classes=[0], device=self._pose_device, verbose=False)

    def clean_crops(self, frame: np.ndarray, detections, *, detail_tracks=(), partial_tracks=()) -> dict[int, CropSample]:
        """Fresh one-to-one pose-confirmed crops; no fabricated body evidence.

        Any other plausible person's box can invalidate an overlapping crop,
        even when that person's confidence is too low to enroll an identity.
        """
        self.last_crop_diagnostics = {}

        def quality_status(track_id, reason_code, **details):
            # Diagnostics must not grow with a long-running session or alter
            # which candidates can pass the original evidence checks.
            if track_id in self.last_crop_diagnostics or len(self.last_crop_diagnostics) < 512:
                self.last_crop_diagnostics[track_id] = {"reason_code": reason_code, **details}

        self._validate_crops([frame])
        height, width = frame.shape[:2]
        people = person_geometry(detections, min_detection_confidence=self.min_conf)
        candidates = []
        partial_candidates, edge_candidates = set(), set()
        for person in people:
            track_id, box, confidence = person.track_id, person.box, person.conf
            # Unconfirmed detector boxes can block a mixed-body crop but can
            # never create an identity or be sent to appearance models.
            if track_id is None:
                continue
            x1, y1, x2, y2 = box
            if confidence < self.min_conf:
                quality_status(track_id, "low_confidence")
                continue
            if y2 - y1 < self.min_height or x2 - x1 < self.min_width:
                quality_status(track_id, "too_small")
                continue
            edge = x1 < self.edge or y1 < self.edge or x2 > width - self.edge or y2 > height - self.edge
            # Only the handoff worker requests this fallback. Use the actual
            # visible intersection; never pad pixels beyond a camera boundary.
            clipped = (max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2))
            partial = (track_id in partial_tracks and confidence >= max(.65, self.min_conf)
                       and clipped[2] - clipped[0] >= max(48, self.min_width)
                       and clipped[3] - clipped[1] >= max(96, self.min_height)
                       and _area(clipped) >= .65 * _area(box))
            if edge and not partial:
                quality_status(track_id, "border")
                continue
            if partial:
                partial_candidates.add(track_id)
                if edge:
                    edge_candidates.add(track_id)
            if any(other is not person and overlap_fraction(box, other.box) >= self.max_overlap
                   for other in people):
                quality_status(track_id, "overlap")
                continue
            integer_box = tuple(int(round(value)) for value in clipped)
            ix1, iy1, ix2, iy2 = integer_box
            crop = frame[iy1:iy2, ix1:ix2]
            grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            grey = cv2.resize(grey, (max(1, int(128 * crop.shape[1] / crop.shape[0])), 128),
                              interpolation=cv2.INTER_AREA)
            laplacian = float(cv2.Laplacian(grey, cv2.CV_64F).var())
            luminance = float(grey.mean()) / 255.0
            contrast = float(grey.std()) / 255.0
            if laplacian < self.min_blur:
                quality_status(track_id, "blur")
                continue
            if not 0.08 <= luminance <= 0.92:
                quality_status(track_id, "exposure")
                continue
            if contrast < 0.04:
                quality_status(track_id, "contrast")
                continue
            candidates.append((track_id, integer_box, confidence, laplacian, contrast))
            quality_status(track_id, "pose_not_matched")
        if not candidates:
            return {}
        pose_size = 768
        if (max(height, width) >= 960 and detail_tracks
                and any(candidate[0] in detail_tracks for candidate in candidates)):
            pose_size = 960
        try:
            with gpu_execution(lambda: self._pose_device):
                result = self._load_pose().predict(frame, imgsz=pose_size, conf=0.25, classes=[0],
                                                  device=self._pose_device, verbose=False)[0]
                boxes_object = getattr(result, "boxes", None)
                keypoints_object = getattr(result, "keypoints", None)
                if boxes_object is None or keypoints_object is None or getattr(keypoints_object, "data", None) is None:
                    for track_id, *_ in candidates:
                        quality_status(track_id, "pose_missing")
                    return {}
                pose_boxes = _array(boxes_object.xyxy)
                keypoints = _array(keypoints_object.data)
                if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 3) or len(pose_boxes) != len(keypoints):
                    for track_id, *_ in candidates:
                        quality_status(track_id, "pose_missing")
                    return {}
        except ModelUnavailable:
            raise
        except Exception:
            raise ModelUnavailable("The local person-pose model could not verify this frame.") from None
        edges, alternatives = [], []
        for index, (_, box, *_rest) in enumerate(candidates):
            for pose_index, pose_box in enumerate(pose_boxes):
                pose_box = _box(pose_box)
                if pose_box is not None:
                    overlap = _iou(box, pose_box)
                    if partial_candidates and overlap >= self.pose_iou - .08:
                        alternatives.append((overlap, index, pose_index))
                    if overlap >= self.pose_iou:
                        edges.append((overlap, index, pose_index))
        matched, used_candidates, used_poses = {}, set(), set()
        for score, index, pose_index in sorted(edges, reverse=True):
            if index in used_candidates or pose_index in used_poses:
                continue
            used_candidates.add(index)
            used_poses.add(pose_index)
            track_id, box, confidence, sharpness, contrast = candidates[index]
            points = keypoints[pose_index]
            inside = (np.isfinite(points).all(axis=1) & (points[:, 0] >= box[0]) & (points[:, 0] <= box[2])
                      & (points[:, 1] >= box[1]) & (points[:, 1] <= box[3]))
            visible = int(np.count_nonzero(inside & (points[:, 2] >= self.keypoint_conf)))
            required = self.min_keypoints
            if track_id in edge_candidates or visible < self.min_keypoints:
                ambiguous = any(other >= score - .08 and ((row == index) != (col == pose_index))
                                for other, row, col in alternatives)
                strong = (inside & (points[:, 0] < width) & (points[:, 1] < height)
                          & (points[:, 2] >= max(.60, self.keypoint_conf)))
                if (track_id not in partial_candidates or ambiguous
                        or not self._clear_upper_body(points, strong, box)):
                    quality_status(track_id, "keypoints", visible_keypoints=visible,
                                   required_keypoints=self.min_keypoints)
                    continue
                required = 6
            components = [confidence, min(1.0, (box[3] - box[1]) / 256),
                          min(1.0, sharpness / 150), min(1.0, contrast / 0.15), visible / 17]
            quality = float(np.prod(components) ** (1 / len(components)))
            x1, y1, x2, y2 = box
            image = np.ascontiguousarray(frame[y1:y2, x1:x2]).copy()
            image.setflags(write=False)
            matched[track_id] = CropSample(image, box, quality, visible, confidence)
            quality_status(track_id, "clean", visible_keypoints=visible,
                           required_keypoints=required)
        return matched

    @staticmethod
    def _clear_upper_body(points, strong, box):
        # Both shoulders, a real elbow/hip, and independent body or face
        # support. Several coincident face points cannot establish a torso.
        if (np.count_nonzero(strong[:13]) < 6 or not (strong[5] and strong[6])
                or not any(strong[i] for i in (7, 8, 11, 12))
                or (np.count_nonzero(strong[7:13]) < 2 and np.count_nonzero(strong[:5]) < 3)):
            return False
        shoulders = np.linalg.norm(points[5, :2] - points[6, :2])
        body = points[5:13][strong[5:13]]
        return shoulders >= max(12., .10 * (box[2] - box[0])) and np.ptp(body[:, 1]) >= max(18., .12 * (box[3] - box[1]))
