"""Where a person seen in one overlapping camera appears in the other.

Two cameras that share a strip of the room show one person twice. Their two
boxes differ by a nearly constant image offset. The offset is learned from
people whose number was verified in both views at the same moment, and is
never assumed.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from collections import deque
from pathlib import Path


class OverlapMap:
    # A box edge this close to the frame border is cut by it: the person continues outside.
    MARGIN = 12.
    # Verified pairs needed before the offset is used, and how far they may scatter.
    MINIMUM = 4
    SPREAD = 30.

    def __init__(self, pairs, path=None, *, tolerance=40., limit=120):
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 5 <= tolerance <= 200:
            raise ValueError("The overlap tolerance must be between 5 and 200 pixels.")
        self._tolerance = float(tolerance)
        self._samples = {}
        for pair in pairs:
            first, second = sorted(pair)
            if first != second:
                self._samples[first, second] = {"dx": deque(maxlen=limit), "dy": deque(maxlen=limit)}
        self._path = Path(path) if path else None
        self._changed = False
        self._saved_at = -math.inf
        self._offsets = {}
        self._load()

    def covers(self, camera, other):
        return tuple(sorted((camera, other))) in self._samples

    def learn(self, camera, box, size, other, other_box, other_size):
        """One verified person seen by both cameras at the same moment."""
        key = tuple(sorted((camera, other)))
        samples = self._samples.get(key)
        if samples is None or camera == other or not size or not other_size:
            return False
        if key[0] != camera:
            box, size, other_box, other_size = other_box, other_size, box, size
        margin = self.MARGIN
        # Only edges that both frames show in full say where the person is.
        left = other_box[0] - box[0] if box[0] > margin and other_box[0] > margin else None
        right = (other_box[2] - box[2] if box[2] < size[0] - margin and other_box[2] < other_size[0] - margin
                 else None)
        if left is not None and right is not None:
            if abs(left - right) > 60:
                return False
            shift = (left + right) / 2
        else:
            shift = left if left is not None else right
        learned = False
        if shift is not None:
            samples["dx"].append(float(shift))
            learned = True
        width, other_width = box[2] - box[0], other_box[2] - other_box[0]
        # A sliver's top is not the person's head. Compare tops of similar views only.
        if (box[1] > margin and other_box[1] > margin
                and min(width, other_width) >= .5 * max(width, other_width)):
            samples["dy"].append(float(other_box[1] - box[1]))
            learned = True
        if learned:
            self._changed = True
            self._offsets.pop(key, None)
        return learned

    def offset(self, source, destination):
        """(dx, dy) that moves a box of ``source`` to where ``destination`` shows the person, or None."""
        key = tuple(sorted((source, destination)))
        samples = self._samples.get(key)
        if samples is None or source == destination:
            return None
        if key not in self._offsets:
            shifts = list(samples["dx"])
            result = None
            if len(shifts) >= self.MINIMUM:
                middle = statistics.median(shifts)
                spread = 1.4826 * statistics.median(abs(value - middle) for value in shifts)
                if spread <= self.SPREAD:
                    rises = list(samples["dy"])
                    result = middle, (statistics.median(rises) if len(rises) >= 2 else 0.)
            self._offsets[key] = result
        result = self._offsets[key]
        if result is None:
            return None
        return result if key[0] == source else (-result[0], -result[1])

    def error(self, source, box, size, destination, other, other_size):
        """Can these two boxes be one person? Returns (error, sides), or None when they cannot be compared.

        An error up to 1 is consistent. ``sides`` counts the left and right
        edges that both cameras show in full and that agree: 0 means the
        person straddles the shared strip and only plausibility was checked.
        """
        shift = self.offset(source, destination)
        if shift is None or not size or not other_size:
            return None
        dx, dy = shift
        top, bottom = max(box[1] + dy, other[1]), min(box[3] + dy, other[3])
        if bottom - top < .5 * min(box[3] - box[1], other[3] - other[1]):
            return None
        margin = self.MARGIN
        # The person's sides in the destination's coordinates. None: cut by that frame.
        left = None if box[0] <= margin else box[0] + dx
        right = None if box[2] >= size[0] - margin else box[2] + dx
        other_left = None if other[0] <= margin else other[0]
        other_right = None if other[2] >= other_size[0] - margin else other[2]
        worst, sides = 0., 0
        if left is not None and other_left is not None:
            worst, sides = max(worst, abs(left - other_left)), sides + 1
        elif other_left is not None:
            # The source frame cuts the left side, so it lies beyond that frame's left border.
            worst = max(worst, other_left - dx)
        elif left is not None:
            worst = max(worst, left)
        if right is not None and other_right is not None:
            worst, sides = max(worst, abs(right - other_right)), sides + 1
        elif other_right is not None:
            worst = max(worst, size[0] + dx - other_right)
        elif right is not None:
            worst = max(worst, other_size[0] - right)
        return worst / self._tolerance, sides

    def describe(self):
        """Learned offsets by camera pair, for the decision log."""
        result = {}
        for (first, second), samples in self._samples.items():
            shift = self.offset(first, second)
            result[f"{first}>{second}"] = {
                "samples": len(samples["dx"]),
                "offset": None if shift is None else [round(shift[0], 1), round(shift[1], 1)]}
        return result

    def _load(self):
        if self._path is None:
            return
        try:
            stored = json.loads(self._path.read_text(encoding="utf-8"))
            for name, row in stored["pairs"].items():
                samples = self._samples.get(tuple(name.split("|")))
                if samples is None:
                    continue
                for axis in ("dx", "dy"):
                    samples[axis].extend(float(value) for value in row.get(axis, ())
                                         if isinstance(value, (int, float)) and math.isfinite(value))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    def save(self, now=None, *, every=60.):
        """Write the learned samples. With ``now``, at most once per ``every`` seconds."""
        if self._path is None or not self._changed or (now is not None and now - self._saved_at < every):
            return
        if now is not None:
            self._saved_at = now
        stored = {"version": 1, "pairs": {
            "|".join(key): {axis: [round(value, 1) for value in samples[axis]] for axis in ("dx", "dy")}
            for key, samples in self._samples.items()}}
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._path.with_name(self._path.name + ".tmp")
            temporary.write_text(json.dumps(stored), encoding="utf-8")
            os.replace(temporary, self._path)
            self._changed = False
        except OSError:
            pass


class SharedStrip:
    """Which boxes of two overlapping cameras cannot be one person, whatever the person's distance.

    Two cameras side by side share one strip of the room. The second shows a
    person further right than the first by a shift that depends on the
    person's distance and lies between two measured limits. Each camera's box
    must cover the part of the other camera's shifted box that lies inside its
    own frame, and the two must touch. When no shift between the limits makes
    that true, the two boxes show two people.
    """

    # Shifts are tried this far apart, in frame widths.
    STEP = 1 / 120

    def __init__(self, shifts, *, tolerance=.0625):
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 < tolerance <= .5:
            raise ValueError("The shared strip tolerance must be a fraction of the frame width up to 0.5.")
        self._tolerance = float(tolerance)
        self._bands = {}
        for (first, second), band in shifts.items():
            if (first == second or not isinstance(band, (list, tuple)) or len(band) != 2
                    or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                           or abs(value) > 3 for value in band) or band[0] >= band[1]):
                raise ValueError("A shared strip needs two cameras and two rising shift limits in frame widths.")
            low, high = float(band[0]), float(band[1])
            self._bands[first, second] = low, high
            self._bands[second, first] = -high, -low

    def covers(self, camera, other):
        return (camera, other) in self._bands

    def apart(self, camera, box, size, other, other_box, other_size):
        """True when the two boxes cannot be one person. None when nothing is known about the pair."""
        band = self._bands.get((camera, other))
        if band is None or not size or not other_size:
            return None
        a0, a1 = box[0] / size[0], box[2] / size[0]
        b0, b1 = other_box[0] / other_size[0], other_box[2] / other_size[0]
        low, high = band
        steps = max(1, math.ceil((high - low) / self.STEP))
        for n in range(steps + 1):
            shift = low + (high - low) * n / steps
            # The other camera's box in this camera's coordinates, and the part inside this frame.
            s0, s1 = b0 - shift, b1 - shift
            i0, i1 = max(s0, 0.), min(s1, 1.)
            missed = max(0., i1 - i0) - max(0., min(i1, a1) - max(i0, a0))
            t0, t1 = max(a0 + shift, 0.), min(a1 + shift, 1.)
            missed_there = max(0., t1 - t0) - max(0., min(t1, b1) - max(t0, b0))
            gap = max(0., max(a0, s0) - min(a1, s1))
            if max(missed, missed_there, gap) <= self._tolerance:
                return False
        return True
