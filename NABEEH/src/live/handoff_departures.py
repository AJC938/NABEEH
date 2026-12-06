"""Short-lived evidence that a numbered track actually disappeared from a running camera."""
from dataclasses import dataclass
import math

from .detection_geometry import _iou


@dataclass
class _NumberedTrack:
    segment: str
    since: float
    last: float
    box: tuple | None
    released: bool = False


class RecentDepartures:
    window = 12.

    def __init__(self):
        self.active = {}
        self.missing = {}
        self.contexts = {}
        self.stamps = {}

    def reset(self, camera=None):
        if camera is None:
            self.__init__()
            return
        self.active.pop(camera, None)
        self.stamps.pop(camera, None)
        self.contexts.pop(camera, None)
        self.missing = {k: v for k, v in self.missing.items() if k[0] != camera}

    def begin_frame(self, camera, stamp, context=None):
        if ((context is not None and camera in self.contexts and self.contexts[camera] != context)
                or stamp - self.stamps.get(camera, stamp) > 1.):
            self.reset(camera)
        if context is not None:
            self.contexts[camera] = context
        self.stamps[camera] = stamp

    def forget(self, gids):
        self.missing = {k: v for k, v in self.missing.items() if k[1] not in gids}
        for owners in self.active.values():
            for gid in gids:
                owners.pop(gid, None)

    def observe(self, camera, stamp, labels, detections):
        self.begin_frame(camera, stamp)
        previous = self.active.get(camera, {})
        boxes = {d.track_id: tuple(d.box) for d in detections or () if d.cls == "person"}
        blockers = [*boxes.values(), *(d.box for d in getattr(detections, "occlusion_blockers", ()))]
        current = {}
        segments = set()
        for raw, row in labels.items():
            segment, gid = row["segment"], row["global_id"]
            segments.add(segment)
            if gid:
                old = previous.get(gid)
                since = old.since if old and old.segment == segment else stamp
                current[gid] = _NumberedTrack(segment, since, stamp, boxes.get(raw))
        self.active[camera] = current
        changed = False
        for key, track in list(self.missing.items()):
            source, gid = key
            if gid in current or stamp - track.last > 2 * self.window:
                del self.missing[key]
            elif source == camera and not track.released:
                if track.segment in segments or (track.box and any(_iou(track.box, b) >= .45 for b in blockers)):
                    del self.missing[key]
                elif stamp - track.last >= .2:
                    track.released = changed = True
        for gid, track in previous.items():
            if (gid not in current and track.segment not in segments and track.last - track.since >= .4
                    and not (track.box and any(_iou(track.box, b) >= .45 for b in blockers))):
                self.missing[camera, gid] = track
        return changed

    def candidate(self, camera, stamp, entry, index, gids, scores, gallery, compare):
        if not self.missing or not 0 <= stamp - entry.first <= self.window:
            return None
        owners = {gid for group in self.active.values() for gid in group}
        recent = {}
        for (cam, gid), track in self.missing.items():
            delta = entry.first - track.last
            if (cam == camera or gid in owners or gid == entry.gid or
                    (gallery.transitions is not None and camera not in gallery.transitions.get(cam, ())) or
                    not (gallery.min_travel if gallery.min_travel > 0 else -1.5) <= delta <= min(self.window, gallery.travel)):
                continue
            source = gallery.entries.get(track.segment)
            if not source or source.gid != gid or source.drift:
                continue
            # Another recent departure with no usable appearance still competes.
            if not source.cohorts or not 0 <= track.last - source.encoded_at <= self.window:
                return None
            score, verified = compare(entry.cohorts, source.cohorts, max(.82, gallery.match), late=True)
            if gid in recent:
                return None
            recent[gid] = (score, verified if track.released else -math.inf, cam)
        if not recent:
            return None
        gid = max(recent, key=lambda k: recent[k][1])
        _, verified, origin = recent[gid]
        if verified < max(.88, gallery.match) or gid not in gids:
            return None
        j = gids.index(gid)
        if not math.isfinite(scores[index, j]):
            return None
        if any(g != gid and s > verified - gallery.margin for g, (s, _, _) in recent.items()):
            return None
        if any(row != index and s > verified - gallery.margin for row, s in enumerate(scores[:, j])):
            return None
        owners_history = [e for e in gallery.entries.values() if e.gid == gid]
        for col, score in enumerate(scores[index]):
            if col == j or not math.isfinite(score):
                continue
            if score >= verified + gallery.margin:
                return None
            if score > verified - gallery.margin and any(
                    e.gid == gids[col] and e.camera == owner.camera and e.first <= owner.last and e.last >= owner.first
                    for e in gallery.entries.values() for owner in owners_history):
                return None
        return gid, origin
