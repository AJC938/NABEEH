"""YOLO detection + ByteTrack tracking, one frame at a time."""
from dataclasses import dataclass

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    track_id: int
    cls: str                                   # "person" or "bag"
    box: tuple[float, float, float, float]     # x1, y1, x2, y2 in pixels
    conf: float


class PersonDetector:
    """Finds people in a single photo (e.g. a photo a parent gives the operator)."""

    def __init__(self, model: str, imgsz: int, conf: float):
        self.model = YOLO(model)
        self.imgsz = imgsz
        self.conf = conf

    def boxes(self, image: np.ndarray, pad: float = 0.25) -> list[tuple[int, int, int, int]]:
        """Person boxes (x1, y1, x2, y2), largest first.

        The photo gets a grey border first: a photo cropped tightly around one person (body
        touching the edges) is otherwise often missed by the detector.
        """
        h, w = image.shape[:2]
        py, px = int(h * pad), int(w * pad)
        padded = cv2.copyMakeBorder(image, py, py, px, px, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        result = self.model.predict(padded, imgsz=self.imgsz, conf=self.conf, classes=[0], verbose=False)[0]
        boxes = []
        for x1, y1, x2, y2 in result.boxes.xyxy.tolist():
            b = (max(int(x1) - px, 0), max(int(y1) - py, 0), min(int(x2) - px, w), min(int(y2) - py, h))
            if b[2] - b[0] > 1 and b[3] - b[1] > 1:
                boxes.append(b)
        return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


class Tracker:
    """Wraps an Ultralytics model. Create one per camera so track IDs don't mix between videos."""

    def __init__(self, model: str, imgsz: int, conf: float, tracker: str, classes: dict[str, list[int]]):
        self.model = YOLO(model)
        self.imgsz = imgsz
        self.conf = conf
        self.tracker = tracker
        self.coco_to_name = {cid: name for name, ids in classes.items() for cid in ids}

    def update(self, image: np.ndarray) -> list[Detection]:
        """Run detection + tracking on the next frame. Only uses this frame and past state."""
        result = self.model.track(
            image,
            persist=True,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=list(self.coco_to_name),
            tracker=self.tracker,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes.id is None:
            return []
        ids = boxes.id.int().tolist()
        cls = boxes.cls.int().tolist()
        xyxy = boxes.xyxy.tolist()
        conf = boxes.conf.tolist()
        return [
            Detection(i, self.coco_to_name[c], tuple(b), s)
            for i, c, b, s in zip(ids, cls, xyxy, conf)
        ]
