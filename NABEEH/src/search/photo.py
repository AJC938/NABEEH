"""Photo search: a photo of a person -> the 5 most similar people seen by the cameras.

Matching uses body and clothing appearance only (OSNet ReID), never faces. Results are
suggestions ranked by similarity; the operator confirms or rejects each one.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:   # heavy (torch); only needed for type hints, keeps the dashboard quick to open
    from src.models.reid import ReID


def query_vector(reid: ReID, person_crop: np.ndarray) -> np.ndarray:
    """Appearance vector of the person in the query photo (compare with `reid_vector`)."""
    return reid.embed([person_crop])[0]


def crop_box(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    h, w = image.shape[:2]
    return image[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
