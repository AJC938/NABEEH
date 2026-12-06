"""Frame-by-frame video input.

Every source yields frames in time order, one at a time, the same way a live stream would.
Switching to RTSP later only means adding (or reusing) a backend here.
"""
import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Frame:
    idx: int            # 0-based frame number
    t: float            # UTC seconds
    image: np.ndarray   # BGR


class VideoSource:
    """Base class: iterate to get Frames in time order."""

    fps: float
    width: int
    height: int

    def __init__(self, start_time: float = 0.0):
        self.start_time = start_time

    def time_of(self, idx: int) -> float:
        """Timestamp of frame `idx`."""
        return self.start_time + idx / self.fps

    def __iter__(self) -> Iterator[Frame]:
        raise NotImplementedError

    def frame_at(self, idx: int) -> np.ndarray | None:
        """One stored frame by number (for viewing results; processing always iterates)."""
        raise NotImplementedError


class FileSource(VideoSource):
    """A video file (or any URL OpenCV can open, e.g. RTSP later)."""

    def __init__(self, path: str, start_time: float = 0.0):
        super().__init__(start_time)
        self.path = str(path)
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {self.path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(self.path)
        idx = 0
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                yield Frame(idx, self.time_of(idx), image)
                idx += 1
        finally:
            cap.release()

    def frame_at(self, idx: int) -> np.ndarray | None:
        cap = cv2.VideoCapture(self.path)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, image = cap.read()
            return image if ok else None
        finally:
            cap.release()


class ImageFolderSource(VideoSource):
    """A folder of numbered images, e.g. a MOT17 sequence (reads fps from seqinfo.ini)."""

    def __init__(self, folder: str, start_time: float = 0.0):
        super().__init__(start_time)
        folder = Path(folder)
        self.fps = 30.0
        info = folder / "seqinfo.ini"
        if info.exists():
            ini = configparser.ConfigParser()
            ini.read(info)
            seq = ini["Sequence"]
            self.fps = float(seq.get("frameRate", 30))
            folder = folder / seq.get("imDir", "img1")
        self.paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not self.paths:
            raise IOError(f"No images found in {folder}")
        first = cv2.imread(str(self.paths[0]))
        self.height, self.width = first.shape[:2]

    def __iter__(self) -> Iterator[Frame]:
        for idx, path in enumerate(self.paths):
            yield Frame(idx, self.time_of(idx), cv2.imread(str(path)))

    def frame_at(self, idx: int) -> np.ndarray | None:
        return cv2.imread(str(self.paths[idx])) if 0 <= idx < len(self.paths) else None


def open_source(source: str, start_time: float = 0.0) -> VideoSource:
    """Pick the right backend for a path (folder -> images, otherwise video file/URL)."""
    if Path(source).is_dir():
        return ImageFolderSource(source, start_time)
    return FileSource(source, start_time)
