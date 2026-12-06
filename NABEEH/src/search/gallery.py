"""The searchable people and how they are ranked — shared by photo, text and voice search.

One result per person: tracks reconnected into the same ID on a camera count as one person,
and a person's score is their best-matching track.
"""
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.pipeline import db

COLUMNS = ("reid_vector", "clip_vector")   # OSNet appearance (photo search), CLIP (text search)


@dataclass
class Match:
    camera_id: str
    person_id: int        # ID after reconnection (what the check video shows)
    track_id: int         # the track of that person that matched best
    score: float          # cosine similarity, higher = more alike
    t_start: float        # when the person was first / last seen on this camera
    t_end: float
    crop_path: str | None


@dataclass
class Gallery:
    """All searchable people: one row + one vector per person track."""
    rows: list[tuple]     # (camera_id, track_id, person_id, t_start, t_end, crop_path)
    vectors: np.ndarray   # (N, D), normalised

    def subset(self, keep: np.ndarray) -> "Gallery":
        return Gallery([r for r, k in zip(self.rows, keep) if k], self.vectors[keep])


def load_gallery(con: sqlite3.Connection, column: str = "reid_vector", cameras: list[str] | None = None,
                 before_t: float | None = None) -> Gallery:
    """Person tracks that have this vector (optionally only some cameras / seen before a time)."""
    if column not in COLUMNS:
        raise ValueError(column)
    rows, vecs = [], []
    for cam, tid, pid, t0, t1, crop, blob in con.execute(
            f"""SELECT camera_id, track_id, COALESCE(stitched_id, track_id), t_start, t_end,
                       crop_path, {column}
                FROM tracks WHERE class = 'person' AND {column} IS NOT NULL"""):
        if (cameras and cam not in cameras) or (before_t is not None and t0 > before_t):
            continue
        rows.append((cam, tid, pid, t0, t1, crop))
        vecs.append(db.vector_from_blob(blob))
    dim = len(vecs[0]) if vecs else 512
    return Gallery(rows, np.array(vecs, np.float32).reshape(-1, dim))


def rank(gallery: Gallery, query: np.ndarray, k: int = 5) -> list[Match]:
    """Top-k people by cosine similarity (a person's score = their best-matching track)."""
    scores = gallery.vectors @ query
    people: dict[tuple[str, int], Match] = {}
    for i in np.argsort(-scores):
        cam, tid, pid, t0, t1, crop = gallery.rows[i]
        m = people.get((cam, pid))
        if m is None:
            people[(cam, pid)] = Match(cam, pid, tid, float(scores[i]), t0, t1, crop)
        else:   # same person, another track: widen the time range, keep the best score
            m.t_start, m.t_end = min(m.t_start, t0), max(m.t_end, t1)
    return sorted(people.values(), key=lambda m: -m.score)[:k]


def best_crop(crop_path: str | None, root: Path) -> np.ndarray | None:
    """The largest saved crop of a track (for showing a result)."""
    if not crop_path:
        return None
    images = [cv2.imread(str(p)) for p in sorted((root / crop_path).glob("*.jpg"))]
    images = [im for im in images if im is not None]
    return max(images, key=lambda im: im.shape[0] * im.shape[1]) if images else None
