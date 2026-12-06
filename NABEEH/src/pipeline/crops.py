"""Keep the few largest crops of each person, their vectors, and save the crops to disk."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.models.reid import mean_vector


@dataclass
class _Crop:
    area: float
    frame: int
    image: np.ndarray
    vectors: dict[str, np.ndarray] = field(default_factory=dict)   # "reid" / "clip", filled in batches


@dataclass
class _TrackCrops:
    last_considered: int = -10**9
    kept: list[_Crop] = field(default_factory=list)
    dirty: bool = False                 # crops changed since last save


class CropKeeper:
    """Per track: sample a crop every `min_gap` frames and keep the `per_track` largest."""

    def __init__(self, out_dir: Path, per_track: int, min_gap_frames: int,
                 min_height_px: int, edge_margin_px: int):
        self.out_dir = out_dir
        self.per_track = per_track
        self.min_gap = min_gap_frames
        self.min_height = min_height_px
        self.edge = edge_margin_px
        self.tracks: dict[int, _TrackCrops] = {}

    def offer(self, track_id: int, frame_idx: int, image: np.ndarray, box: tuple) -> None:
        """Consider this detection as a crop for the track."""
        st = self.tracks.setdefault(track_id, _TrackCrops())
        if frame_idx - st.last_considered < self.min_gap:
            return
        h_img, w_img = image.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        if y2 - y1 < self.min_height:
            return
        if x1 < self.edge or y1 < self.edge or x2 > w_img - self.edge or y2 > h_img - self.edge:
            return
        st.last_considered = frame_idx
        crop = _Crop(float((x2 - x1) * (y2 - y1)), frame_idx, image[y1:y2, x1:x2].copy())
        if len(st.kept) < self.per_track:
            st.kept.append(crop)
            st.dirty = True
        else:
            smallest = min(range(len(st.kept)), key=lambda i: st.kept[i].area)
            if crop.area > st.kept[smallest].area:
                st.kept[smallest] = crop
                st.dirty = True

    def unembedded(self, kind: str) -> list[_Crop]:
        """Crops (all tracks) that still need a vector of this kind ("reid" or "clip")."""
        return [c for st in self.tracks.values() for c in st.kept if kind not in c.vectors]

    def vector(self, track_id: int, kind: str) -> np.ndarray | None:
        """The track's vector of this kind: average over its crops."""
        st = self.tracks.get(track_id)
        return mean_vector([c.vectors[kind] for c in st.kept if kind in c.vectors]) if st else None

    def folder(self, track_id: int) -> Path:
        return self.out_dir / f"{track_id:06d}"

    def has_crops(self, track_id: int) -> bool:
        st = self.tracks.get(track_id)
        return bool(st and st.kept)

    def save(self, track_id: int) -> None:
        """Write the track's current crops (only if they changed). Files: <frame>.jpg."""
        st = self.tracks.get(track_id)
        if not st or not st.dirty:
            return
        folder = self.folder(track_id)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
        for c in st.kept:
            cv2.imwrite(str(folder / f"{c.frame:06d}.jpg"), c.image)
        st.dirty = False

    def drop(self, track_id: int) -> None:
        """Free memory for a finished track (call after save)."""
        self.tracks.pop(track_id, None)
