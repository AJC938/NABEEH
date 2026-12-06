"""Keep a P-number on a live local track, with bounded recovery after a loss."""

from collections import deque
from dataclasses import dataclass, field
import math
import uuid

import cv2
import numpy as np

from .detection_geometry import occluded_track_ids


class LocalDifferMatch(str):
    """A number supported by a fresh same-camera DIFFER comparison."""


@dataclass
class _Track:
    segment: str
    box: tuple
    seen: float
    first_seen: float
    gid: str | None = None
    recovered_by: str | None = None
    awaited_appearance: bool = False
    retry_appearance: bool = False
    last_step: int = 0
    velocity: tuple = (0., 0.)
    signature: np.ndarray | None = None
    sampled: float = -math.inf
    deadline: float = math.inf
    clear: bool = False
    require_appearance: bool = False
    # Boxes of the last two seconds. The final frames before a loss are often
    # squeezed by whatever hid the person, so a return is compared with all of them.
    history: deque = field(default_factory=deque)
    # (box, signature, time) just before the box abruptly changed shape.
    origin: tuple | None = None
    # Report once that this number was bound by place and awaits an appearance check.
    verify: bool = False
    # The number was issued for this track, or appearance proved it here.
    trusted: bool = False
    # (number, since, last match) of a person in an overlapping camera who must be this track.
    partner: tuple | None = None
    # Since when the same number has stood somewhere else in an overlapping camera.
    apart_since: float = math.inf
    # The number this track holds and since when this camera has had it on
    # this person, through the tracker's own returns and returns by place.
    held: str | None = None
    given: float = math.inf
    # (since, latest) a camera sharing a strip has shown the same number on somebody else.
    double: tuple | None = None
    # Numbers a camera sharing a strip shows on somebody else: (since, latest)
    # while it is being watched, then the track that proved it for good.
    apart: dict = field(default_factory=dict)
    refused: dict = field(default_factory=dict)


@dataclass
class _WaitingBox:
    raw: int
    box: tuple
    seen: float
    deadline: float
    awaited_appearance: bool
    require_appearance: bool


@dataclass
class _Camera:
    context: object
    timestamp: float = -math.inf
    step: int = 0
    size: tuple | None = None
    present: dict = field(default_factory=dict)
    lost: dict = field(default_factory=dict)
    waiting_boxes: list = field(default_factory=list)
    interrupted_raw: set = field(default_factory=set)

    def fragment_deadlines(self, people, now, local_window):
        """Only an unambiguous local replacement inherits a pending timer."""
        candidates = {}
        for raw, (box, _) in people.items():
            if raw in self.present:
                continue
            for i, old in enumerate(self.waiting_boxes):
                if raw != old.raw and now - old.seen >= local_window:
                    continue
                if _overlap(box, old.box) >= .55:
                    candidates.setdefault(raw, []).append(i)
        # Two nearby people may both disappear briefly. Their returning
        # ByteTrack numbers disambiguate their separate unassigned timers.
        matched = {}
        for raw, slots in candidates.items():
            exact = [i for i in slots if self.waiting_boxes[i].raw == raw]
            if len(exact) == 1:
                matched[raw] = exact[0]
        reserved = set(matched.values())
        alternatives = {raw: [i for i in slots if i not in reserved]
                        for raw, slots in candidates.items() if raw not in matched}
        claims = {}
        for slots in alternatives.values():
            for i in slots:
                claims[i] = claims.get(i, 0) + 1
        matched.update({raw: slots[0] for raw, slots in alternatives.items()
                        if len(slots) == 1 and claims[slots[0]] == 1})
        deadlines = {raw: self.waiting_boxes[i] for raw, i in matched.items()}
        consumed = set(matched.values())
        self.waiting_boxes = [old for i, old in enumerate(self.waiting_boxes) if i not in consumed]
        return deadlines


def _people(detections):
    people, duplicates = {}, set()
    for person in detections:
        if getattr(person, "cls", None) != "person":
            continue
        try:
            raw_id = int(person.track_id)
            box = tuple(float(x) for x in person.box)
            confidence = float(person.conf)
        except (TypeError, ValueError, OverflowError, AttributeError):
            continue
        if (len(box) != 4 or not all(map(math.isfinite, box)) or box[0] >= box[2]
                or box[1] >= box[3] or not math.isfinite(confidence)):
            continue
        if raw_id in people:
            duplicates.add(raw_id)
        people[raw_id] = (box, confidence)
    for raw_id in duplicates:
        del people[raw_id]
    return people


def _overlap(left, right):
    intersection = (max(0., min(left[2], right[2]) - max(left[0], right[0]))
                    * max(0., min(left[3], right[3]) - max(left[1], right[1])))
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / max(left_area + right_area - intersection, 1.e-8)


def _predicted_overlap(track, box, gap):
    # Project only a short distance. An old velocity must not bridge the room.
    x1, y1, x2, y2 = track.box
    dt = min(gap, .4)
    dx = max(-.5 * (x2-x1), min(.5 * (x2-x1), track.velocity[0] * dt))
    dy = max(-.5 * (y2-y1), min(.5 * (y2-y1), track.velocity[1] * dt))
    return max(_overlap(box, track.box), _overlap(box, (x1+dx, y1+dy, x2+dx, y2+dy)))


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _place_affinity(old, box, gap):
    """How well a new box sits where a lost track recently was."""
    best = _predicted_overlap(old, box, gap)
    for _, earlier in old.history:
        best = max(best, _overlap(box, earlier))
    return best


def _colors_differ(track, signature, now):
    return (track.clear and track.sampled == now and track.signature is not None and signature is not None
            and float(np.abs(track.signature - signature).mean()) > 42.)


def _clear_winners(pairs, open_left, open_right, margin=.15):
    """Yield (score, left, right) pairs that beat every competing pair by a margin.

    A tie between two candidates is left unresolved instead of guessed.
    """
    for score, left, right in sorted(pairs, key=lambda pair: -pair[0]):
        if not open_left(left) or not open_right(right):
            continue
        rivals = [other for other, a, b in pairs
                  if (a == left) != (b == right) and open_left(a) and open_right(b)]
        if not rivals or score - max(rivals) >= margin:
            yield score, left, right


def _has_color_structure(signature):
    return float(np.ptp(signature, axis=(0, 1)).max()) >= 24.


def _signature(image, box):
    """Body-region colors to compare alongside geometry within a single camera."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        return None
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    x1, x2 = max(0, int(x + .25*w)), min(image.shape[1], int(x + .75*w))
    y1, y2 = max(0, int(y + .25*h)), min(image.shape[0], int(y + .75*h))
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    return cv2.resize(image[y1:y2, x1:x2], (2, 3), interpolation=cv2.INTER_AREA).astype(np.float32)


class TrackFirstPolicy:
    """Owned by the tracker; only update with observations on the capture clock.

    The allocator commits a fresh number before returning it. Appearance and
    geometry are only comparable within one camera's uninterrupted coordinate
    system. A fallback number can be reconciled once by the verified appearance matcher.
    """

    # An abrupt change of box shape is remembered this long as a possible
    # tracker hand-over to another person.
    ORIGIN_SECONDS = 5.
    # A number shared with an overlapping camera is given up when that camera
    # shows the same number somewhere else for this long.
    APART_SECONDS = 1.
    # A timeout number gives way to an overlapping camera's verified number
    # only this soon after it was issued. A long-held number never does.
    YIELD_SECONDS = 15.
    # Two tracks that cannot be one person hold one number this long, seen
    # together at least every half second, before the one that got it later
    # gives it up.
    DOUBLE_SECONDS = 1.
    # A number taken by place waits this long for its appearance check
    # before it gives way to the same number proven on somebody else.
    PROVISIONAL_SECONDS = 3.
    # A track seen this long without a break beside a number that another
    # camera shows on somebody else is never that person, also when the other
    # one is hidden later.
    REFUSE_SECONDS = .5

    def __init__(self, recovery_seconds=0.5, *, raw_return_frames=None, raw_return_seconds=None,
                 wait_for_deadline=False, late_merge=False, position_seconds=0., blind_seconds=None,
                 overlap=None, strip=None):
        # Where two cameras share a strip of the room, one number cannot
        # stand at two places that no single person can occupy.
        self.strip = strip
        self._vetoes = []
        self._vetoed = set()
        self._exclusions = []
        # Learned image offsets between overlapping cameras. With it, a track
        # at the place where a numbered person of the other camera must appear
        # shares that number, pending an appearance check.
        self.overlap = overlap
        self._learned = {}
        if not math.isfinite(recovery_seconds) or recovery_seconds <= 0:
            raise ValueError("The recovery interval must be positive and finite.")
        if not isinstance(late_merge, bool):
            raise ValueError("Late merging must be enabled with a boolean.")
        if (isinstance(position_seconds, bool) or not isinstance(position_seconds, (int, float))
                or not math.isfinite(position_seconds) or position_seconds < 0):
            raise ValueError("The place re-binding window must be zero or a positive number of seconds.")
        # A new local track at the place where a number was lost up to this
        # long ago takes that number at once, pending an appearance check.
        # Zero keeps the rule that only appearance moves a number to a new local track.
        self.position_seconds = float(position_seconds)
        self._breaks = []
        self.recovery_seconds = recovery_seconds
        self.wait_for_deadline = wait_for_deadline
        # A number issued at the deadline may be reconciled once with an
        # earlier free number when verified appearance evidence arrives late.
        self.late_merge = late_merge
        self.raw_return_seconds = recovery_seconds if raw_return_seconds is None else float(raw_return_seconds)
        if not math.isfinite(self.raw_return_seconds) or self.raw_return_seconds <= 0:
            raise ValueError("The raw track retention window must be positive and finite.")
        # Geometry and brief motion predict local fragments. Increasing the
        # appearance deadline must not extend a spatial guess to a minute.
        self.local_window = min(2., recovery_seconds, self.raw_return_seconds)
        # Frames missing for this long end every binding in the camera. It is
        # separate from the recovery limit so a short limit does not make a
        # brief video stall renumber everybody.
        self.blind_seconds = (min(recovery_seconds, self.raw_return_seconds) if blind_seconds is None
                              else float(blind_seconds))
        if not math.isfinite(self.blind_seconds) or self.blind_seconds <= 0:
            raise ValueError("The blind interval must be positive and finite.")
        if raw_return_frames is not None and (type(raw_return_frames) is not int or raw_return_frames < 1):
            raise ValueError("The raw track frame limit must be a positive integer.")
        self.raw_return_frames = raw_return_frames
        self._cameras = {}
        self._session = uuid.uuid4().hex
        self._counter = 0

    def reset(self, camera=None):
        if camera is None:
            self._cameras.clear()
        else:
            self._cameras.pop(camera, None)

    def forget(self, global_ids):
        expired = set(global_ids)
        if expired:
            for state in self._cameras.values():
                state.present = {raw: t for raw, t in state.present.items() if t.gid not in expired}
                state.lost = {gid: t for gid, t in state.lost.items() if gid not in expired}

    def discontinue(self, camera, segment):
        """A clean OSNet contradiction breaks this logical track, even if its raw ID persists."""
        state = self._cameras.get(camera)
        if state is None:
            return
        for raw, track in tuple(state.present.items()):
            if track.segment == segment:
                del state.present[raw]
                state.interrupted_raw.add(raw)
                state.waiting_boxes = [box for box in state.waiting_boxes if box.raw != raw]
        state.lost = {gid: item for gid, item in state.lost.items() if item[1].segment != segment}
        self._disproved(segment)

    def _disproved(self, segment):
        """The number on this track was wrong. It no longer proves who somebody else is not."""
        for state in self._cameras.values():
            for track in (*state.present.values(), *(item[1] for item in state.lost.values())):
                for gid in [gid for gid, proof in track.refused.items() if proof == segment]:
                    del track.refused[gid]

    def drain_breaks(self):
        """(camera, segment, reason) for numbers the policy took off a track that is still visible."""
        breaks, self._breaks = self._breaks, []
        return breaks

    def drain_vetoes(self):
        """Numbers that appearance or place offered a track and that were refused.

        Each is (camera, segment, number, box, other camera, other box): another
        camera shows the number on somebody else. The other camera and box are
        None when that was established earlier and the other track is hidden.
        """
        vetoes, self._vetoes = self._vetoes, []
        return vetoes

    def drain_exclusions(self):
        """(camera, segment, number) for tracks proven not to be the person with that number."""
        exclusions, self._exclusions = self._exclusions, []
        return exclusions

    def _veto(self, camera, track, gid, shown=()):
        if (track.segment, gid) not in self._vetoed:
            if len(self._vetoed) > 512:
                self._vetoed.clear()
            self._vetoed.add((track.segment, gid))
            other = next(((name, source.box) for name, _, source in shown if source.gid == gid), (None, None))
            self._vetoes.append((camera, track.segment, gid, track.box, *other))

    def _shown_elsewhere(self, camera, state, now):
        """Numbered tracks that cameras sharing a strip with this one showed a moment ago.

        A number that a track took by place and that appearance has not
        checked may sit on the wrong person. It can lose a double, but it
        never refuses the number to somebody else: see ``_proven``.
        """
        if self.strip is None or state.size is None:
            return
        for other_camera, other in self._cameras.items():
            if (other_camera == camera or other.size is None or abs(now - other.timestamp) > .4
                    or not self.strip.covers(camera, other_camera)):
                continue
            for source in other.present.values():
                if source.gid is not None:
                    yield other_camera, other.size, source

    @staticmethod
    def _proven(shown):
        return [item for item in shown if item[2].trusted]

    def _ruled_out(self, camera, state, box, shown):
        """Numbers that another camera shows where the person in this box cannot be, and on which track."""
        return {source.gid: source.segment for other, size, source in shown
                if self.strip.apart(camera, box, state.size, other, source.box, size)}

    def _end_doubles(self, camera, state, now, shown):
        """One number cannot stand in two places. One of the two tracks gives it up.

        A number that appearance proved stays. One taken by place and not yet
        checked gives way to it, after a few seconds in which its own check
        can still confirm it. Between equals the track that got it later gives
        it up.
        """
        def claim(name, track):
            return not track.trusted, track.given if track.held == track.gid else now, name

        for raw, track in tuple(state.present.items()):
            if track.gid is None:
                continue
            same = [(other, size, source) for other, size, source in shown if source.gid == track.gid]
            if not same:
                # The other track is hidden for the moment. That says nothing.
                continue
            if not all(self.strip.apart(camera, track.box, state.size, other, source.box, size)
                       for other, size, source in same):
                track.double = None
                continue
            since, latest = track.double or (now, now)
            if now - latest > .5:
                since = now
            track.double = since, now
            if any(claim(other, source) < claim(camera, track) and now - since >= (
                    self.PROVISIONAL_SECONDS if source.trusted and not track.trusted else self.DOUBLE_SECONDS)
                   for other, _, source in same):
                self._breaks.append((camera, track.segment, "another camera shows this number on somebody else"))
                self._disproved(track.segment)
                self._counter += 1
                state.present[raw] = _Track(
                    f"{self._session}:{self._counter}", track.box, now, now, last_step=state.step,
                    velocity=track.velocity, clear=track.clear, deadline=now + self.recovery_seconds)

    def trust(self, camera, segment):
        """Appearance confirmed the number this track holds, for example one it took by place."""
        state = self._cameras.get(camera)
        if state is None:
            return
        for track in (*state.present.values(), *(item[1] for item in state.lost.values())):
            if track.segment == segment and track.gid is not None:
                track.trusted = True

    def settle(self, camera, segment):
        """Verified evidence enrolled this timeout number as a new person. Stop reconciling it."""
        state = self._cameras.get(camera)
        if state is None:
            return
        for track in (*state.present.values(), *(item[1] for item in state.lost.values())):
            if track.segment == segment:
                track.retry_appearance = False

    def confirm_appearance(self, camera, segment, expected_gid, candidate, *, any_order=False):
        """Replace a timeout allocation once, only while its exact segment owns it.

        ``any_order`` also accepts a verified number that was issued later than
        the timeout allocation it replaces.
        """
        state = self._cameras.get(camera)
        if (state is None or not isinstance(candidate, str) or not candidate.startswith("P")
                or not candidate[1:].isascii() or not candidate[1:].isdigit()
                or not isinstance(expected_gid, str) or not expected_gid.startswith("P")
                or not expected_gid[1:].isascii() or not expected_gid[1:].isdigit()
                or int(candidate[1:]) == int(expected_gid[1:])
                or (not any_order and int(candidate[1:]) > int(expected_gid[1:]))):
            return False
        if any(t.gid == candidate for t in state.present.values()):
            return False
        for track in state.present.values():
            if track.segment == segment and track.gid == expected_gid and track.retry_appearance:
                shown = self._proven(self._shown_elsewhere(camera, state, state.timestamp))
                if str(candidate) in track.refused or (
                        shown and str(candidate) in self._ruled_out(camera, state, track.box, shown)):
                    self._veto(camera, track, str(candidate), shown)
                    return False
                track.gid = str(candidate)
                track.recovered_by = "local_differ" if isinstance(candidate, LocalDifferMatch) else "cross_differ"
                track.retry_appearance = False
                track.trusted = True
                state.lost.pop(candidate, None)
                return True
        return False

    def _neighbors(self, camera, now):
        """Numbered tracks that overlapping cameras showed a moment ago."""
        for other_camera, other in self._cameras.items():
            if (other_camera == camera or other.size is None or abs(now - other.timestamp) > .4
                    or not self.overlap.covers(other_camera, camera)):
                continue
            for source in other.present.values():
                if source.gid is not None and source.seen == other.timestamp:
                    yield other_camera, other.size, source

    def _share_numbers(self, camera, state, now, before_deadline):
        """One person in two overlapping views carries one number."""
        # Without a learned offset nothing is known: no number is shared and none is taken back.
        neighbors = [item for item in self._neighbors(camera, now)
                     if self.overlap.offset(item[0], camera) is not None]
        for raw, track in tuple(state.present.items()):
            if track.recovered_by != "shared_view":
                continue
            checks = [self.overlap.error(other, source.box, size, camera, track.box, state.size)
                      for other, size, source in neighbors if source.gid == track.gid]
            if checks and all(check is None or check[0] > 2. for check in checks):
                # The other camera shows this number far from where this
                # track would have to be. The two are different people.
                track.apart_since = min(track.apart_since, now)
                if now - track.apart_since >= self.APART_SECONDS:
                    self._breaks.append((camera, track.segment, "the same number stands elsewhere in the other camera"))
                    self._disproved(track.segment)
                    self._counter += 1
                    state.present[raw] = _Track(
                        f"{self._session}:{self._counter}", track.box, now, now, last_step=state.step,
                        velocity=track.velocity, clear=track.clear, deadline=now + self.recovery_seconds)
            else:
                track.apart_since = math.inf
        taken = {track.gid for track in state.present.values() if track.gid}
        links = {}
        for raw, track in state.present.items():
            if track.gid is None:
                if track.require_appearance or not before_deadline(track):
                    continue
            elif (not track.retry_appearance or track.recovered_by is not None
                  or now - (track.given if track.held == track.gid else now) > self.YIELD_SECONDS):
                # Only a fresh timeout number that appearance has not settled gives way.
                continue
            for other, size, source in neighbors:
                gid = source.gid
                if gid in taken or source.retry_appearance:
                    # Only a number that appearance has settled is shared:
                    # DIFFER can then check it on this track as well.
                    continue
                check = self.overlap.error(other, source.box, size, camera, track.box, state.size)
                if check is None or check[0] > 1.:
                    continue
                score = 1. - .5 * check[0] + (1. if check[1] else 0.)
                if score > links.get((raw, gid), (0.,))[0]:
                    links[raw, gid] = score, bool(check[1])
        matched, claimed = set(), set()
        for _, raw, gid in _clear_winners([(score, raw, gid) for (raw, gid), (score, _) in links.items()],
                                          lambda raw: raw not in matched,
                                          lambda gid: gid not in taken and gid not in claimed):
            matched.add(raw)
            claimed.add(gid)
            track = state.present[raw]
            edges_agree = links[raw, gid][1]
            watched = track.partner is not None and track.partner[0] == gid and now - track.partner[2] <= .5
            since = track.partner[1] if watched else now
            track.partner = gid, since, now
            # One frame can coincide. A straddling person, whose sides the two
            # frames cut, and a number that gives way need longer.
            if now - since < (1. if track.gid is not None else .3 if edges_agree else .6):
                continue
            track.gid, track.recovered_by, track.verify, track.trusted = gid, "shared_view", True, False
            track.retry_appearance = False
            track.partner, track.apart_since = None, math.inf
            state.lost.pop(gid, None)
            taken.add(gid)
        for raw, track in state.present.items():
            if raw not in matched:
                # The fit must hold in every frame: a passer-by fits for a moment only.
                track.partner = None

    def _learn_overlap(self, camera, state, now):
        """A trusted number visible in two overlapping cameras at once teaches the offset between them."""
        if len(self._learned) > 256:
            self._learned.clear()
        for other, size, source in self._neighbors(camera, now):
            if not source.trusted or abs(now - source.seen) > .15:
                continue
            for track in state.present.values():
                key = min(camera, other), max(camera, other), track.gid
                if (track.gid == source.gid and track.trusted and track.seen == now
                        and now - self._learned.get(key, -math.inf) >= .5):
                    self._learned[key] = now
                    self.overlap.learn(other, source.box, size, camera, track.box, state.size)

    def update(self, camera, context, frame_timestamp, detections, *, allocate, image=None, handoff=None,
               decision_clock=None, visible_elsewhere=frozenset(), frame_size=None):
        """An optional nonblocking handoff lookup is scoped to the new segment.

        handoff(camera, segment, arrival, timestamp, unavailable_gids) returns a
        compatible GID, False for pending evidence, or None for no candidate.
        The lookup owns catalogue validity and evidence-to-segment binding.
        ``visible_elsewhere`` holds numbers currently shown by another camera.
        ``frame_size`` is (width, height) of this camera's frame. Numbers are
        shared with overlapping cameras only where it is known.
        """
        now = frame_timestamp
        def before_deadline(track):
            return (decision_clock() if decision_clock is not None else now) < track.deadline

        state = self._cameras.get(camera)
        if not math.isfinite(now) or (state is not None and now < state.timestamp):
            return {}
        pending_before_gap = {}
        blind_window = self.blind_seconds
        if state is not None and state.context == context and now >= state.timestamp + blind_window:
            # Abandon geometric evidence across a blind interval. A pending
            # raw track returning at the same position keeps only its deadline.
            pending_before_gap = {raw: track for raw, track in state.present.items() if track.gid is None}
            state = None
        if state is None or state.context != context:
            state = self._cameras[camera] = _Camera(context)
        if now != state.timestamp:
            state.step += 1
        state.timestamp = now
        if frame_size is not None:
            state.size = float(frame_size[0]), float(frame_size[1])
        people = _people(detections)
        state.interrupted_raw.intersection_update(people)
        blocked = occluded_track_ids(detections)
        for raw in set(state.present) - people.keys():
            track = state.present.pop(raw)
            if track.gid is not None:
                state.lost[track.gid] = (raw, track)
            else:
                state.waiting_boxes.append(_WaitingBox(raw, track.box, track.seen, track.deadline,
                                                       track.awaited_appearance, track.require_appearance))
        state.lost = {gid: item for gid, item in state.lost.items()
                      if now < item[1].seen + self.position_seconds or (
                          now < item[1].seen + self.raw_return_seconds and
                          (self.raw_return_frames is None or state.step - item[1].last_step <= self.raw_return_frames))}
        state.waiting_boxes = [old for old in state.waiting_boxes
                               if now < old.seen + min(self.raw_return_seconds, self.recovery_seconds)]
        deadlines = state.fragment_deadlines(people, now, self.local_window)

        for raw, (box, confidence) in people.items():
            track = state.present.get(raw)
            if track is None:
                self._counter += 1
                old_wait = deadlines.get(raw)
                interrupted = raw in state.interrupted_raw
                if interrupted:
                    state.interrupted_raw.discard(raw)
                    old_wait = None
                deadline = old_wait.deadline if old_wait else now + self.recovery_seconds
                source = pending_before_gap.get(raw)
                if source is not None and _overlap(box, source.box) >= .55:
                    deadline = source.deadline
                    old_wait = source
                track = state.present[raw] = _Track(
                    f"{self._session}:{self._counter}", box, now, now, deadline=deadline,
                    require_appearance=interrupted or bool(old_wait and old_wait.require_appearance),
                    awaited_appearance=bool(old_wait and old_wait.awaited_appearance))
            if self.position_seconds:
                if track.gid is not None and (track.origin is None or now - track.origin[2] > self.ORIGIN_SECONDS):
                    # A person does not double or halve in size within a second
                    # while also leaving most of the old box. The tracker has
                    # probably moved this track onto somebody else.
                    before = next((old for at, old in track.history if .4 <= now - at <= 1.2), None)
                    if (before is not None and _overlap(box, before) < .4
                            and not .5 < _area(box) / _area(before) < 2.):
                        track.origin = (before, track.signature, now)
                if not track.history or now - track.history[-1][0] >= .2:
                    track.history.append((now, box))
                while now - track.history[0][0] > 2.:
                    track.history.popleft()
            elapsed = now - track.seen
            if 0 < elapsed <= .5:
                vx = (box[0] + box[2] - track.box[0] - track.box[2]) / (2 * elapsed)
                vy = (box[1] + box[3] - track.box[1] - track.box[3]) / (2 * elapsed)
                track.velocity = (.5 * track.velocity[0] + .5 * vx, .5 * track.velocity[1] + .5 * vy)
            track.box, track.seen, track.last_step = box, now, state.step
            track.clear = raw not in blocked and confidence >= .5
            if track.clear and (track.gid is None or now - track.sampled >= .25):
                signature = _signature(image, box)
                if signature is not None:
                    track.signature = signature
                    track.sampled = now

        doubles = list(self._shown_elsewhere(camera, state, now))
        shown = self._proven(doubles)
        barred = {}
        for raw, track in state.present.items():
            # Only a track that may still take a number is compared.
            if track.gid is not None and not track.retry_appearance:
                continue
            apart = self._ruled_out(camera, state, track.box, shown) if shown else {}
            barred[raw] = {**track.refused, **apart}
            for _, _, source in shown:
                if source.gid not in apart:
                    # The two boxes fit one person at this moment: the watch starts over.
                    track.apart.pop(source.gid, None)
            for gid, proof in apart.items():
                if gid == track.gid or gid in track.refused:
                    continue
                since, latest = track.apart.get(gid, (now, now))
                if now - latest > .5:
                    since = now
                track.apart[gid] = since, now
                if now - since >= self.REFUSE_SECONDS:
                    del track.apart[gid]
                    track.refused[gid] = proof
                    self._exclusions.append((camera, track.segment, gid))

        def ruled_out(raw):
            """Numbers that another camera shows on somebody who cannot be this track's person."""
            return barred.get(raw, {})

        # A returning upstream tracker number has stronger evidence than a
        # neighboring fragment. Resolve these claims before changed raw IDs.
        exact = {}
        options = {}
        places = []
        for raw, track in state.present.items():
            if track.gid is not None:
                continue
            options[raw] = []
            if not before_deadline(track) or track.require_appearance:
                continue
            for gid, (old_raw, old) in state.lost.items():
                gap = now - old.seen
                same_raw = raw == old_raw
                if (not same_raw and gap < self.position_seconds
                        and (gap < self.local_window or gid not in visible_elsewhere)
                        and not _colors_differ(track, old.signature, now)):
                    # The longer the absence, the closer the return must be.
                    affinity = _place_affinity(old, track.box, gap)
                    if affinity >= (.30 if gap < self.local_window else .45):
                        if gid in ruled_out(raw):
                            self._veto(camera, track, gid, shown)
                        else:
                            places.append((affinity, raw, gid))
                if self.wait_for_deadline and not same_raw:
                    # A different ByteTrack number must establish its own
                    # DIFFER match. Position may carry a timer, never a number.
                    continue
                if not same_raw and gap >= self.local_window:
                    continue
                geometry = _predicted_overlap(old, track.box, gap)
                if geometry < .15:
                    continue
                distance = None
                if (track.clear and track.sampled == now and old.signature is not None
                        and now - old.sampled <= self.raw_return_seconds):
                    distance = float(np.abs(track.signature - old.signature).mean())
                    if distance > 42.:
                        continue
                if same_raw:
                    threshold = .35 if gap < self.local_window else .60
                    if geometry >= threshold:
                        exact.setdefault(raw, []).append(gid)
                # A changed raw ID requires fresh uncontaminated color support
                # as well as unique geometry/motion. Keep the historical
                # geometry-only behavior for older callers without images.
                compatible = (distance is not None and now - old.sampled <= self.local_window
                              and distance <= 18. and _has_color_structure(track.signature)
                              and _has_color_structure(old.signature))
                legacy = self.raw_return_frames is None and image is None and track.clear and old.clear
                options[raw].append((gid, not same_raw and geometry >= .55 and (compatible or legacy)))

        for raw, gids in exact.items():
            if len(gids) == 1:
                track = state.present[raw]
                track.gid, track.recovered_by = gids[0], "local_track"
                old = state.lost.pop(gids[0])[1]
                track.retry_appearance, track.trusted = old.retry_appearance, old.trusted
                track.held, track.given = old.held, old.given
        options = {raw: [(gid, strong) for gid, strong in choices if gid in state.lost]
                   for raw, choices in options.items() if state.present[raw].gid is None}
        claimants = {}
        for raw, choices in options.items():
            for gid, _ in choices:
                claimants.setdefault(gid, set()).add(raw)
        for raw, choices in options.items():
            if len(choices) == 1:
                gid, strong = choices[0]
                if strong and len(claimants[gid]) == 1:
                    track = state.present[raw]
                    track.gid, track.recovered_by = gid, "local_track"
                    old = state.lost.pop(gid)[1]
                    track.retry_appearance, track.trusted = old.retry_appearance, old.trusted
                    track.held, track.given = old.held, old.given

        def unnumbered(raw):
            return state.present[raw].gid is None

        # A person who reappears where a number was just lost keeps that
        # number. The tracker gave them a new local track, usually because
        # somebody walked in front. Appearance checks the binding afterwards.
        for _, raw, gid in _clear_winners(places, unnumbered, state.lost.__contains__):
            track = state.present[raw]
            track.gid, track.recovered_by, track.verify = gid, "position", True
            old = state.lost.pop(gid)[1]
            track.retry_appearance, track.held, track.given = old.retry_appearance, old.held, old.given
        if self.position_seconds:
            contested = {raw for _, raw, _ in places}
            claims = []
            for raw, track in state.present.items():
                if (track.gid is not None or raw in contested or track.require_appearance
                        or not before_deadline(track)):
                    continue
                for owner_raw, owner in state.present.items():
                    if owner.gid is None or owner.origin is None or now - owner.origin[2] > self.ORIGIN_SECONDS:
                        continue
                    box, signature, _ = owner.origin
                    affinity = _overlap(track.box, box)
                    if (affinity >= .5 and _overlap(owner.box, box) < .2 and .5 < _area(track.box) / _area(box) < 2.
                            and not _colors_differ(track, signature, now)):
                        claims.append((affinity, raw, owner_raw))
            # The numbered track changed shape and moved away, and a new track
            # now stands exactly where it was: the tracker carried the number
            # onto a passer-by. It returns to the person who stayed.
            for _, raw, owner_raw in _clear_winners(
                    claims, unnumbered, lambda other: state.present[other].gid is not None):
                track, owner = state.present[raw], state.present[owner_raw]
                track.gid, track.recovered_by, track.verify = owner.gid, "position", True
                track.retry_appearance, track.held, track.given = owner.retry_appearance, owner.held, owner.given
                self._breaks.append((camera, owner.segment, "returned to the person in its place"))
                self._disproved(owner.segment)
                self._counter += 1
                state.present[owner_raw] = _Track(
                    f"{self._session}:{self._counter}", owner.box, now, now, last_step=state.step,
                    velocity=owner.velocity, clear=owner.clear, deadline=now + self.recovery_seconds)

        if self.overlap is not None and state.size is not None:
            self._share_numbers(camera, state, now, before_deadline)
        if doubles:
            self._end_doubles(camera, state, now, doubles)

        occupied = {t.gid for t in state.present.values() if t.gid}
        for raw in sorted(options):
            track = state.present[raw]
            if track.gid is not None:
                continue
            if before_deadline(track):
                choices = options[raw]
                if handoff is not None:
                    protected = {gid for gid, raws in claimants.items() if raws != {raw}}
                    exclusions = frozenset(occupied | protected)
                    match = handoff(camera, track.segment, track.first_seen, now, exclusions)
                    if not before_deadline(track):
                        match = None
                    elif isinstance(match, str) and match not in exclusions and match in ruled_out(raw):
                        # Appearance names a number that another camera shows
                        # on somebody else at this moment.
                        self._veto(camera, track, str(match), shown)
                        track.awaited_appearance = True
                        continue
                    elif match is False or (isinstance(match, str) and match in exclusions):
                        track.awaited_appearance = True
                        continue
                    if isinstance(match, str):
                        track.gid = str(match)
                        track.recovered_by = "local_differ" if isinstance(match, LocalDifferMatch) else "cross_differ"
                        track.trusted = True
                        state.lost.pop(match, None)
                if (choices or self.wait_for_deadline) and track.gid is None and before_deadline(track):
                    continue
            if track.gid is None:
                track.gid = allocate(camera, track.segment, track.box, now)
                if track.gid is not None and track.gid in ruled_out(raw):
                    # The number was shared with a track of the other camera
                    # that cannot be this person. Ask once more for a new one.
                    self._veto(camera, track, track.gid, shown)
                    track.gid = allocate(camera, track.segment, track.box, now)
                track.trusted = track.gid is not None
                # The matcher can exhaust its wall-clock budget while this
                # decoded frame's capture timestamp is still just before the
                # deadline. The pending encounter still merits one verified
                # correction when its delayed appearance evidence arrives.
                track.retry_appearance = self.late_merge or (
                    track.awaited_appearance and not self.wait_for_deadline)
            occupied.add(track.gid)

        if self.overlap is not None and state.size is not None:
            self._learn_overlap(camera, state, now)

        labels = {}
        for raw, track in state.present.items():
            if track.held != track.gid:
                track.held, track.given = track.gid, now
            if track.gid is None:
                status, reason = "RECOVERING", "Checking for a previous tracking number."
            elif track.recovered_by == "cross_differ":
                status, reason = "TRACK_RECOVERED", "Cross-camera DIFFER appearance evidence recovered this number."
            elif track.recovered_by == "local_differ":
                status, reason = "TRACK_RECOVERED", "Same-camera DIFFER appearance evidence recovered this number."
            elif track.recovered_by == "position":
                status, reason = "TRACK_RECOVERED", "Returned to the place where this number was last seen."
            elif track.recovered_by == "shared_view":
                status, reason = "TRACK_RECOVERED", "The overlapping camera shows this person with this number."
            elif track.recovered_by:
                status, reason = "TRACK_RECOVERED", "Recovered a recent track in this camera."
            else:
                status, reason = "TRACK_ASSIGNED", "Number assigned to this visible track."
            labels[raw] = dict(global_id=track.gid, state=status, reason=reason,
                               segment=track.segment, bbox=track.box, confidence=None)
            if track.recovered_by in {"local_differ", "cross_differ"}:
                labels[raw]["recovery_basis"] = "differ"
                labels[raw]["recovery_scope"] = "cross_camera" if track.recovered_by == "cross_differ" else "same_camera"
            elif track.recovered_by == "local_track":
                labels[raw]["recovery_basis"] = "tracker"
                labels[raw]["recovery_scope"] = "same_camera"
            elif track.recovered_by == "position":
                labels[raw]["recovery_basis"] = "position"
                labels[raw]["recovery_scope"] = "same_camera"
            elif track.recovered_by == "shared_view":
                labels[raw]["recovery_basis"] = "shared_view"
                labels[raw]["recovery_scope"] = "cross_camera"
            if track.verify:
                labels[raw]["verify"] = True
                track.verify = False
            if track.retry_appearance:
                labels[raw]["retry_appearance"] = True
        return labels
