"""Optional skeletons from the exact displayed tracking frame, independent of ReID."""
from pathlib import Path

import numpy as np

from .model_lock import gpu_execution


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def match_keypoints(detections, pose_boxes, keypoints, image_size):
    """Accept an unambiguous one-to-one body match; never infer person identity."""
    boxes, points = np.asarray(pose_boxes), np.asarray(keypoints)
    if (boxes.ndim != 2 or boxes.shape[1:] != (4,) or points.shape != (len(boxes), 17, 3)):
        return {}
    people = [d for d in detections if d.cls == "person"]
    track_counts = {}
    for person in people:
        track_counts[int(person.track_id)] = track_counts.get(int(person.track_id), 0) + 1
    proposals = {}
    for person in people:
        track = int(person.track_id)
        box = np.asarray(person.box, float)
        if track_counts[track] != 1 or box.shape != (4,) or not np.isfinite(box).all():
            continue
        area = max(0., box[2] - box[0]) * max(0., box[3] - box[1])
        scores = []
        for index, candidate in enumerate(boxes):
            if not np.isfinite(candidate).all() or not np.isfinite(points[index]).all():
                continue
            overlap = np.maximum(0., np.minimum(box[2:], candidate[2:]) - np.maximum(box[:2], candidate[:2]))
            intersection = float(np.prod(overlap))
            other_area = max(0., candidate[2] - candidate[0]) * max(0., candidate[3] - candidate[1])
            union = area + other_area - intersection
            scores.append((intersection / union if union > 0 else 0., index))
        scores.sort(reverse=True)
        if not scores or scores[0][0] < .5 or (len(scores) > 1 and scores[0][0] - scores[1][0] < .05):
            continue
        proposals[track] = scores[0][1]
    result = {}
    width, height = image_size
    for track, index in proposals.items():
        if sum(other == index for other in proposals.values()) != 1:
            continue
        values = points[index].astype(float, copy=True)
        valid = ((values[:, 0] >= 0) & (values[:, 0] < width)
                 & (values[:, 1] >= 0) & (values[:, 1] < height))
        values[:, 2] = np.where(valid, np.clip(values[:, 2], 0., 1.), 0.)
        if np.count_nonzero(values[5:, 2] >= .5) < 2:
            continue
        result[track] = tuple(tuple(float(v) for v in point) for point in values)
    return result


class VisiblePose:
    """One lazy local model, owned exclusively by the tracking worker."""
    def __init__(self, settings=None, *, model_factory=None, device="cpu"):
        if settings is None:
            from src import config
            settings = config.load("live_identity")
        root = Path(settings["sentry_root"]).expanduser()
        path = Path(settings.get("pose_model", "models/yolo26n-pose.pt")).expanduser()
        self.path = path if path.is_absolute() else root / path
        self._factory, self._model = model_factory, None
        self.device = device

    def _load(self):
        if self._model is None:
            if self._factory is not None:
                model = self._factory()
            else:
                if not self.path.is_file():
                    raise FileNotFoundError("The local visible-pose checkpoint is missing.")
                import torch
                from ultralytics import YOLO
                mps = getattr(torch.backends, "mps", None)
                self.device = ("mps" if mps is not None and mps.is_available()
                               else "cuda:0" if torch.cuda.is_available() else "cpu")
                model = YOLO(str(self.path))
            if getattr(model, "task", None) != "pose":
                raise ValueError("A local pose checkpoint is required.")
            self._model = model
        return self._model

    def predict(self, image, detections):
        if not any(d.cls == "person" for d in detections):
            return {}
        with gpu_execution(lambda: self.device):
            result = self._load().predict(np.array(image, copy=True), imgsz=640, conf=.25,
                                          classes=[0], device=self.device, verbose=False)[0]
            boxes, points = getattr(result, "boxes", None), getattr(result, "keypoints", None)
            if boxes is None or points is None or getattr(points, "data", None) is None:
                return {}
            return match_keypoints(detections, _array(boxes.xyxy), _array(points.data),
                                   (image.shape[1], image.shape[0]))
