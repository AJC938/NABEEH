"""Reconnect broken tracks within one camera using appearance (OSNet) — online, past frames only.

When a new person track appears, it is compared with person tracks on the same camera that
disappeared shortly before it started and could have walked to where it appeared. If the best
one looks similar enough, the new track continues that person's ID (its `stitched_id`).

Safety: two tracks visible in the same frame cannot be the same person. If that happens to two
tracks with the same ID, the later track's link is withdrawn, so an ID is never shown twice.
This is tracking within one camera, not identification: nothing here says who a person is.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class _Track:
    first_t: float
    last_t: float
    first_box: tuple
    last_box: tuple
    n_frames: int = 1
    vector: np.ndarray | None = None
    decided: bool = False
    parent: int | None = None       # track this one continues (linked_from)
    score: float | None = None      # similarity of that link
    successor: int | None = None    # track that continues this one


def foot(box: tuple) -> np.ndarray:
    """Bottom-centre point of a box (where the person stands)."""
    x1, _, x2, y2 = box
    return np.array([(x1 + x2) / 2, y2])


def height(box: tuple) -> float:
    return max(box[3] - box[1], 1.0)


class Stitcher:
    """Keeps a small memory of the person tracks on one camera and links new ones to old ones."""

    def __init__(self, cfg: dict):
        self.enabled = cfg["enabled"]
        self.max_gap = cfg["max_gap_s"]
        self.decide_after = cfg["decide_after_frames"]
        self.min_sim = cfg["min_similarity"]
        self.min_margin = cfg["min_margin"]
        self.max_jump = cfg["max_jump_heights"]
        self.max_speed = cfg["max_speed_heights_per_s"]
        self.tracks: dict[int, _Track] = {}
        self.log: list[tuple] = []      # every comparison made: (new, old, t, gap_s, jump, sim, chosen)
        self.withdrawn = 0
        self._written: dict[int, tuple] = {}

    def observe(self, tid: int, t: float, box: tuple) -> None:
        """Record one detection of a person track (every frame, in time order)."""
        tr = self.tracks.get(tid)
        if tr is None:
            self.tracks[tid] = _Track(t, t, box, box)
            return
        tr.last_t, tr.last_box = t, box
        tr.n_frames += 1

    def check_frame(self, tids: list[int]) -> None:
        """Tracks visible together are different people: undo links until their IDs are unique."""
        taken: set[int] = set()
        # Oldest first: a clash always involves a later-started track that was linked into an
        # earlier one's chain, so undoing that track's own link makes its ID unique again.
        for tid in sorted(tids, key=lambda i: self.tracks[i].first_t):
            tr = self.tracks[tid]
            if self.root(tid) in taken and tr.parent is not None:
                self.tracks[tr.parent].successor = None
                tr.parent = tr.score = None
                self.withdrawn += 1
            taken.add(self.root(tid))

    def set_vector(self, tid: int, vector: np.ndarray | None) -> None:
        if tid in self.tracks and vector is not None:
            self.tracks[tid].vector = vector

    def step(self, ended: set[int]) -> None:
        """Decide for new tracks that have been seen long enough (or just ended)."""
        for tid, tr in self.tracks.items():
            if tr.decided:
                continue
            if tid in ended:
                self._decide(tid, tr)
            elif tr.vector is not None and tr.n_frames >= self.decide_after:
                self._decide(tid, tr)

    def _decide(self, tid: int, new: _Track) -> None:
        new.decided = True
        if not self.enabled or new.vector is None:
            return
        best, best_sim, second_sim = None, -1.0, -1.0
        for oid, old in self.tracks.items():
            gap = new.first_t - old.last_t
            if oid == tid or old.successor is not None or old.vector is None or not 0 < gap <= self.max_gap:
                continue
            scale = (height(old.last_box) + height(new.first_box)) / 2
            jump = float(np.linalg.norm(foot(new.first_box) - foot(old.last_box))) / scale
            if jump > self.max_jump + self.max_speed * gap or self._chain_seen_since(oid, new.first_t):
                continue
            sim = float(new.vector @ old.vector)
            self.log.append([tid, oid, new.first_t, gap, jump, sim, 0])
            if sim > best_sim:
                best, best_sim, second_sim = oid, sim, best_sim
            elif sim > second_sim:
                second_sim = sim
        # Link only to a clear winner: when two people look alike, don't guess.
        if best is not None and best_sim >= self.min_sim and best_sim - second_sim >= self.min_margin:
            new.parent, new.score = best, best_sim
            self.tracks[best].successor = tid
            for row in self.log[::-1]:
                if row[0] == tid and row[1] == best:
                    row[6] = 1
                    break

    def _chain_seen_since(self, oid: int, t: float) -> bool:
        """Was any track carrying `oid`'s ID seen at or after time t? Then that ID is in use
        while the new track exists, and linking would show one ID twice in the same frames."""
        r = self.root(oid)
        return any(tr.last_t >= t for i, tr in self.tracks.items() if self.root(i) == r)

    def root(self, tid: int) -> int:
        """The ID shown for a track: the first track of its chain."""
        while tid in self.tracks and self.tracks[tid].parent is not None:
            tid = self.tracks[tid].parent
        return tid

    def changes(self) -> list[tuple[int, int, int | None, float | None]]:
        """(track_id, stitched_id, linked_from, link_score) for tracks whose link info changed."""
        out = []
        for tid, tr in self.tracks.items():
            row = (self.root(tid), tr.parent, tr.score)
            if self._written.get(tid) != row:
                self._written[tid] = row
                out.append((tid, *row))
        return out

    def drain_log(self) -> list[tuple]:
        rows, self.log = [tuple(r) for r in self.log], []
        return rows
