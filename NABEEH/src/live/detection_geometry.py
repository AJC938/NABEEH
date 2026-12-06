"""Current-frame person geometry, including detections without a tracker ID.

Unmatched detector boxes are occlusion evidence only. They never become local
tracks, count as identified people, or supply a crop for identity enrollment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

@dataclass(frozen=True)
class OcclusionBox:
    box: tuple[float, float, float, float]
    conf: float


class TrackingDetections(list):
    """Ordinary tracked detections plus current untracked person geometry."""

    def __init__(self, detections=(), *, occlusion_blockers=()):
        super().__init__(detections)
        self.occlusion_blockers = tuple(occlusion_blockers)


@dataclass(frozen=True)
class PersonGeometry:
    track_id: int | None
    box: tuple[float, float, float, float]
    conf: float


def overlap_fraction(left, right):
    intersection = max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1]))
    smaller = min((left[2] - left[0]) * (left[3] - left[1]),
                  (right[2] - right[0]) * (right[3] - right[1]))
    return intersection / max(smaller, 1e-8)


def _iou(left, right):
    area_a = (left[2] - left[0]) * (left[3] - left[1])
    area_b = (right[2] - right[0]) * (right[3] - right[1])
    intersection = overlap_fraction(left, right) * min(area_a, area_b)
    return intersection / max(area_a + area_b - intersection, 1e-8)


def person_geometry(detections, *, min_detection_confidence=0.5, blocker_min_confidence=0.1):
    """Return plausible people, retaining partial/weak unmatched blockers.

    A weak nearly identical duplicate of a strong box is suppressed, as in the
    previous crop guard. Distinct partial boxes and strong overlapping people
    remain blockers. No raw box is matched to a track by approximate geometry.
    """
    items = []
    sources = [(d, False) for d in detections if getattr(d, "cls", None) == "person"]
    sources.extend((d, True) for d in getattr(detections, "occlusion_blockers", ()))
    for detection, untracked in sources:
        try:
            box = tuple(float(value) for value in detection.box)
            conf = float(detection.conf)
            track_id = None if untracked else int(detection.track_id)
        except (TypeError, ValueError, AttributeError):
            continue
        if (len(box) == 4 and all(math.isfinite(value) for value in box)
                and box[2] > box[0] and box[3] > box[1]
                and math.isfinite(conf) and conf >= blocker_min_confidence):
            items.append(PersonGeometry(track_id, box, conf))
    return [item for item in items if not (
        item.conf < min_detection_confidence and any(
            other is not item and other.conf >= min_detection_confidence
            and _iou(item.box, other.box) >= 0.85 for other in items))]


def occluded_track_ids(detections, *, max_overlap=0.25, min_detection_confidence=0.5,
                       blocker_min_confidence=0.1):
    people = person_geometry(detections, min_detection_confidence=min_detection_confidence,
                             blocker_min_confidence=blocker_min_confidence)
    return {item.track_id for item in people if item.track_id is not None
            and any(other is not item and overlap_fraction(item.box, other.box) >= max_overlap
                    for other in people)}


def overlap_interruptions(detections, *, max_overlap=0.25, min_detection_confidence=0.5,
                          blocker_min_confidence=0.1):
    """Split the occluded tracks by what overlaps them: ``(hard, soft)``.

    Another tracked person, or a confident untracked one, can put somebody
    else in the crop and can make the tracker swap the two: hard. A weak
    untracked box alone is usually a partial or duplicate detection of the
    same person: soft. Together the sets equal ``occluded_track_ids``.
    """
    people = person_geometry(detections, min_detection_confidence=min_detection_confidence,
                             blocker_min_confidence=blocker_min_confidence)
    hard, soft = set(), set()
    for item in people:
        if item.track_id is None:
            continue
        blockers = [other for other in people if other is not item
                    and overlap_fraction(item.box, other.box) >= max_overlap]
        if any(other.track_id is not None or other.conf >= min_detection_confidence for other in blockers):
            hard.add(item.track_id)
        elif blockers:
            soft.add(item.track_id)
    return hard, soft
