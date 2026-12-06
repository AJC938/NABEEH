"""Append one line per identity decision, so recovery times are measured on real cameras."""
from __future__ import annotations

import json
import os
from pathlib import Path


class IdentityEvents:
    """A bounded JSON-lines file. Logging never interrupts tracking."""

    def __init__(self, path, *, limit=5_000_000):
        self._seen = {}
        self._fast = {}
        self._compared = set()
        self._file = None
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() and path.stat().st_size > limit:
                os.replace(path, path.with_name(path.name + ".1"))
            self._file = open(path, "a", encoding="utf-8", buffering=1)
        except OSError:
            pass

    def note(self, **event):
        if self._file is None:
            return
        try:
            self._file.write(json.dumps(event, separators=(",", ":")) + "\n")
        except (OSError, TypeError, ValueError):
            pass

    def frame(self, camera, stamp, utc, labels):
        """Compare this frame's labels with the previous frame of the same camera."""
        current = {}
        for raw, row in labels.items():
            key = camera, row["segment"]
            first, old, _ = self._seen.get(key, (stamp, None, stamp))
            gid = row["global_id"]
            if gid and gid != old:
                if row.get("recovery_basis") == "differ":
                    basis = "appearance_" + row.get("recovery_scope", "same_camera")
                else:
                    basis = row.get("recovery_basis") or "new"
                self.note(utc=round(utc, 3), camera=camera, event="renumbered" if old else "numbered",
                          id=gid, previous=old, basis=basis, waited=round(stamp - first, 3), track=raw,
                          box=[round(value) for value in row["bbox"]])
            current[key] = first, gid, stamp
        for key, (first, gid, last) in list(self._seen.items()):
            if key[0] == camera and key not in current:
                del self._seen[key]
                self.note(utc=round(utc - (stamp - last), 3), camera=camera, event="left", id=gid,
                          visible=round(last - first, 3))
        self._seen.update(current)

    def fast(self, camera, utc, labels, view):
        """Measure the fast local model: a track's first clean view against each known person's latest.

        Nothing is decided here. The appearance verdict that follows in the
        log says which of these scores belonged to the same person.
        """
        if self._file is None:
            return
        for row in labels.values():
            key = camera, row["segment"]
            seen = view(camera, row["segment"])
            if seen is None:
                continue
            at, vector = seen
            if key not in self._compared:
                self._compared.add(key)
                scores = {gid: [round(float(vector @ other), 3), source, round(at - then, 1)]
                          for gid, (then, source, other) in self._fast.items()
                          if 0 <= at - then <= 60 and other.shape == vector.shape}
                if scores:
                    first = self._seen.get(key, (at,))[0]
                    self.note(utc=round(utc, 3), camera=camera, event="fast", segment=row["segment"],
                              id=row["global_id"], first_clean=round(at - first, 2), scores=scores)
            gid = row["global_id"]
            if gid and at > self._fast.get(gid, (float("-inf"),))[0]:
                self._fast[gid] = at, camera, vector
        current = {(camera, row["segment"]) for row in labels.values()}
        self._compared = {key for key in self._compared if key[0] != camera or key in current}
        if len(self._fast) > 64:
            for gid in sorted(self._fast, key=lambda gid: self._fast[gid][0])[:-64]:
                del self._fast[gid]

    def ended(self, camera, segment, utc, reason):
        """A number was taken off a track that is still on screen."""
        first, gid, last = self._seen.pop((camera, segment), (None, None, None))
        if gid:
            self.note(utc=round(utc, 3), camera=camera, event="removed", id=gid, reason=reason,
                      visible=round(last - first, 3))

    def close(self):
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
