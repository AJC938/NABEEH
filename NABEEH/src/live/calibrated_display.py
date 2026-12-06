"""Filter small detections on a display only in its calibrated camera view."""
import cv2
import numpy as np


def landmark_gradient(image, box):
    x, y, right, bottom = box
    grey = cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
    grid = cv2.resize(grey, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
    edges = np.concatenate((np.diff(grid, axis=0).ravel(), np.diff(grid, axis=1).ravel()))
    norm = np.linalg.norm(edges)
    return edges / max(1., norm)


class CalibratedDisplay:
    def __init__(self, settings):
        self.size = tuple(settings["size"])
        self.box = tuple(settings["display_box"])
        self.max_height = int(settings["max_person_height"])
        width, height = self.size

        def valid_box(box):
            x, y, right, bottom = box
            return 0 <= x < right <= width and 0 <= y < bottom <= height

        if not valid_box(self.box) or not 0 < self.max_height <= height:
            raise ValueError("Invalid calibrated display bounds.")
        self.landmarks = []
        for mark in settings["landmarks"]:
            box = tuple(mark["box"])
            values = np.asarray(mark["gradient"], dtype=np.float32)
            if (not valid_box(box) or values.shape != (60,) or not np.isfinite(values).all()
                    or np.linalg.norm(values) == 0):
                raise ValueError("Invalid camera display landmark.")
            self.landmarks.append((box, values / np.linalg.norm(values)))
        if len(self.landmarks) != 3:
            raise ValueError("Camera display calibration requires three landmarks.")

    def matches(self, image):
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                or (image.shape[1], image.shape[0]) != self.size):
            return False

        def recognized(mark):
            box, reference = mark
            return landmark_gradient(image, box) @ reference >= .945

        # The first landmark confirms the window is uncovered. A second,
        # distant landmark verifies the camera framing on this exact image.
        return recognized(self.landmarks[0]) and any(recognized(mark) for mark in self.landmarks[1:])

    def keep_indices(self, rows, image):
        indices = np.arange(len(rows))
        if not len(indices):
            return indices
        x, y, right, bottom = self.box
        boxes = rows[:, :4]
        inside = ((rows[:, -1] == 0) & (boxes[:, 0] >= x) & (boxes[:, 1] >= y)
                  & (boxes[:, 2] <= right) & (boxes[:, 3] <= bottom)
                  & (boxes[:, 3] - boxes[:, 1] <= self.max_height))
        return indices[~inside] if inside.any() and self.matches(image) else indices
