"""What features may read: the stored results as they were known at time `now`.

Features never query the database themselves. Every row a View returns has t <= now, so a feature
cannot use future frames — in replay exactly as later on a live stream.
Two small exceptions, because the `tracks` table holds each track's final state:
- `cls` is the track's majority class over its whole life (live, it is the vote so far),
- `person_id` includes a reconnection from the track's first frame (live, it is decided
  `decide_after_frames` = 10 frames, ~0.3 s, after the track starts).
Appearance vectors and track end times are not offered (they summarise the whole track).
"""
import math
import sqlite3
from dataclasses import dataclass
from typing import NamedTuple


class Box(NamedTuple):
    """One tracked object in one frame (pixels)."""
    camera_id: str
    track_id: int
    person_id: int      # ID after reconnection (what the check video shows)
    cls: str            # person | bag
    frame: int
    t: float
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom centre of the box: where the person stands."""
        return (self.x1 + self.x2) / 2, self.y2

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True)
class CameraClock:
    """Frame timing and image size of a processed camera: frame i was taken at start + i / fps."""
    start: float
    fps: float
    frames: int
    width: int | None = None     # image size in pixels (None: not recorded by an older run)
    height: int | None = None

    @property
    def end(self) -> float:
        """Time of the last frame."""
        return self.time_of(self.frames - 1)

    def time_of(self, idx: int) -> float:
        return self.start + idx / self.fps

    def frame_at(self, now: float) -> int | None:
        """The latest frame taken at or before `now` (None before the first or after the last frame)."""
        idx = self._last_at(now)
        return idx if 0 <= idx < self.frames else None

    def frames_between(self, t_from: float, t_to: float) -> range:
        """Frames taken with t_from < t <= t_to."""
        return range(max(self._last_at(t_from) + 1, 0), min(self._last_at(t_to), self.frames - 1) + 1)

    def _last_at(self, t: float) -> int:
        """Largest frame number (may be < 0 or past the end) taken at or before t."""
        if math.isinf(t):
            return -1 if t < 0 else self.frames
        idx = math.floor((t - self.start) * self.fps + 1e-6)
        return idx - 1 if self.time_of(idx) > t else idx


def load_clocks(con: sqlite3.Connection, cameras: list[str] | None = None) -> dict[str, CameraClock]:
    """Clocks of the fully processed cameras (those with a `runs` row), optionally only some."""
    clocks = {}
    for cam, fps, frames, width, height in con.execute(
            "SELECT camera_id, fps, frames, width, height FROM runs ORDER BY camera_id"):
        if cameras and cam not in cameras:
            continue
        row = con.execute("SELECT t, frame FROM detections WHERE camera_id = ? LIMIT 1", (cam,)).fetchone()
        if row is None:
            continue    # nothing was detected at all: nothing to replay
        t, frame = row
        clocks[cam] = CameraClock(t - frame / fps, fps, frames, width, height)   # t = start + frame / fps
    return clocks


class View:
    """Read-only access to the stored results up to time `now` (features get a new one each step)."""

    def __init__(self, con: sqlite3.Connection, clocks: dict[str, CameraClock], now: float):
        self._con = con
        self._clocks = clocks
        self.now = now

    @property
    def cameras(self) -> list[str]:
        return list(self._clocks)

    def clock(self, camera_id: str) -> CameraClock:
        return self._clocks[camera_id]

    def frame(self, camera_id: str) -> int | None:
        """The camera's latest frame at `now` (None if its video has not started or has ended)."""
        return self._clocks[camera_id].frame_at(self.now)

    def frames(self, camera_id: str, since: float) -> range:
        """The camera's frames with since < t <= now (also those in which nothing was detected)."""
        return self._clocks[camera_id].frames_between(since, self.now)

    def current(self, camera_id: str, cls: str | None = "person") -> list[Box]:
        """Objects in the camera's latest frame (empty if nobody is there or the camera has no frame)."""
        clock = self._clocks[camera_id]
        if hasattr(clock, "current_boxes"):
            return clock.current_boxes(self.now, cls)
        idx = self.frame(camera_id)
        if idx is None:
            return []
        clock = self._clocks[camera_id]
        since = clock.time_of(idx) - 0.5 / clock.fps     # only frame idx lies in (since, now]
        return [b for b in self.boxes(camera_id, since, cls) if b.frame == idx]

    def latest(self, camera_id: str, since: float, cls: str | None = "person") -> dict[int, Box]:
        """Where each person is now: their latest box with since < t <= now, by person_id
        (a window instead of the current frame, so one missed detection doesn't make them vanish)."""
        return {b.person_id: b for b in self.boxes(camera_id, since, cls)}   # time order: latest wins

    def boxes(self, camera_id: str, since: float, cls: str | None = "person") -> list[Box]:
        """Objects seen with since < t <= now, in time order (cls None = people and bags)."""
        clock = self._clocks[camera_id]
        if hasattr(clock, "rows_between"):
            return clock.rows_between(since, self.now, cls)
        sql = """SELECT d.camera_id, d.track_id, COALESCE(k.stitched_id, k.track_id), k.class,
                        d.frame, d.t, d.x1, d.y1, d.x2, d.y2, d.conf
                 FROM detections d
                 JOIN tracks k ON k.camera_id = d.camera_id AND k.track_id = d.track_id
                 WHERE d.camera_id = ? AND d.t > ? AND d.t <= ?"""
        args: list = [camera_id, since, self.now]
        if cls is not None:
            sql += " AND k.class = ?"
            args.append(cls)
        return [Box(*r) for r in self._con.execute(sql + " ORDER BY d.t, d.track_id", args)]
