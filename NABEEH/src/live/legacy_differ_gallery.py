"""Use the original live DIFFER coordinator for numbered tracker encounters."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import itertools
import math

import numpy as np

from .detection_geometry import occluded_track_ids, overlap_fraction, overlap_interruptions
from .global_identity import Coordinator, Evidence, _vector
from .track_first import LocalDifferMatch


class _Updates:
    """The tracker persists accepted templates and sightings once per submission."""
    def __init__(self):
        self.dirty = set()

    def records(self):
        return {}

    def update_identity(self, gid, templates, last_seen):
        self.dirty.add(gid)

    def record_sighting(self, gid, key, camera_id, timestamp, bbox, confidence):
        # The track catalogue records the actual published label and box.
        pass


class _Coordinator(Coordinator):
    """Separate the original match proposal from publication on the correct track."""

    def _accept(self, evidence, vector, gid, similarity, margin):
        # All pending requests prohibit enrollment. A proposal may still be
        # excluded by a local owner or by the clock before the frame is published.
        assert gid is not None and not evidence.allow_new
        return self._decision(evidence, "MATCHED", "Joint DIFFER assignment passed.", similarity, margin, gid)

    def proposals(self, incoming):
        # Evaluate all fresh arrivals together. A prior successful proposal
        # does not reserve an owner or teach a template until observe() sees
        # the number actually published. Release waits retain the real version.
        probe = copy.copy(self)
        probe._versions = {}
        probe._decisions = {}
        probe._accepted_profiles = self._accepted_profiles.copy()
        probe._recovery_profiles = {}
        return probe.resolve_chronological(incoming)

    def accept_published(self, evidence, gid, vector, decision):
        super()._accept(evidence, vector, gid, decision.similarity, decision.margin)

    def learn_assigned(self, evidence, gid, vector):
        key = evidence.key
        self._owners[key] = gid
        if gid not in self._records:
            latest = dict(camera_id=key[0], timestamp=evidence.timestamp, bbox=evidence.bbox)
            self._records[gid] = dict(anchor=vector.copy(), templates=[vector.copy()], last_seen=latest, restored=False)
            self._touch(gid, key, latest)
            self._remember_profile(gid, evidence, vector)
            return False
        else:
            # Original owner validation screens drift and only learns a new
            # template when the fresh cohort is sufficiently separated.
            decision = self.resolve([evidence]).get(key)
            if not decision or decision.state != "QUARANTINED":
                return False
            # A label stays on its visible owner through a novel pose or
            # inconclusive crop. Only a clear, supported DIFFER contradiction
            # identifies the track as having switched to a known other person.
            rivals = sorted(((self._score(other, vector), other) for other in self._records if other != gid),
                            reverse=True)
            own = self._score(gid, vector)
            if (rivals and own < self.match and rivals[0][0] >= self.match
                    and rivals[0][0] - max(own, rivals[1][0] if len(rivals) > 1 else -1.) >= self.margin
                    and self._individual_support(rivals[0][1], evidence.vectors)):
                return True
            self._quarantined.discard(key)
            return False

    def _blockers(self, gid, key):
        # The visible tracking label remains reserved through the frame in
        # which fresh DIFFER evidence requests a different logical segment.
        blockers = set(super()._blockers(gid, key))
        for owner, value in self._owners.items():
            if (value == gid and owner != key and not self.overlaps(owner[0], key[0])
                    and owner[1] in self._visible[owner[0]]):
                blockers.add(owner)
        return sorted(blockers)

    def forget_key(self, key):
        for mapping in (self._versions, self._decisions, self._owners, self._accepted_profiles,
                        self._recovery_profiles, self._waiting, self._last_seen, self._first_seen):
            mapping.pop(key, None)
        self._quarantined.discard(key)
        self._visible[key[0]].discard(key[1])


@dataclass
class _Track:
    camera: str
    raw: int
    first: float
    last: float
    box: tuple | None
    gid: str | None
    evidence: Evidence | None = None
    first_capture: float = -math.inf
    interrupted_at: float = -math.inf
    version: int = 0
    learned_version: int = 0
    last_packet: float = -math.inf
    # Numbers that shared this camera's view with the track belong to other people.
    companions: dict = field(default_factory=dict)
    excluded: set = field(default_factory=set)
    # A verified earlier number for a timeout allocation, awaiting the track policy.
    proposal: tuple | None = None
    deferred_at: float = math.inf
    soft_at: float = -math.inf
    soft_since: float = -math.inf
    # The local appearance changed abruptly. The next cohort must still look like the owner.
    suspect: bool = False
    # Records that every cohort of this track has matched together, and since when.
    bridge: tuple | None = None


class LegacyDifferGallery:
    """Keep the original shared gallery, with ID allocation owned by the tracking clock."""

    # Two records made from different views of one person can look unlike
    # each other. They are still one person when every clean cohort of one
    # track matches both of them for this long.
    BRIDGE_SECONDS = 6.

    def __init__(self, cameras, settings):
        association = dict(settings.get("association", {}))
        relationships = association.get("camera_relationships", {})
        association["camera_relationships"] = {k: {cam: mode for cam, mode in v.items() if cam in cameras}
                                               for k, v in relationships.items() if k in cameras}
        self._changes = _Updates()
        self._coordinator = _Coordinator(self._changes, list(cameras), association)
        self._ttl = float(settings.get("validation_ttl_seconds", 8.))
        self._window = float(settings["recovery_seconds"])
        self._confidence = float(settings.get("quality", {}).get("min_detection_confidence", .5))
        self._overlap = float(settings.get("quality", {}).get("max_overlap", .25))
        # A number issued at the deadline has no gallery record. With late
        # merging, its first clean cohort either restores a verified earlier
        # number or enrolls a new person. It never enrolls a second record
        # for somebody the gallery already recognises.
        self._late_merge = settings.get("late_merge", False)
        self._late_window = float(settings.get("late_merge_seconds", 6.))
        if not isinstance(self._late_merge, bool) or not (math.isfinite(self._late_window) and self._late_window >= 0):
            raise ValueError("Invalid late merge settings.")
        # A weak frame shorter than this keeps evidence from earlier clean frames.
        self._tolerance = float(settings.get("evidence_interruption_tolerance_seconds", 0.))
        if not 0 <= self._tolerance <= 2:
            raise ValueError("Invalid evidence interruption tolerance.")
        # Two gallery records this alike are one person who was enrolled
        # twice. Every fresh view of that person then matches both, and the
        # matcher can never choose. Such records are joined when a clean
        # cohort shows it, and no record that alike is enrolled again.
        twin = settings.get("duplicate_min_similarity")
        if twin is not None and (isinstance(twin, bool) or not isinstance(twin, (int, float))
                                 or not self._coordinator.match <= twin <= 1):
            raise ValueError("Records are one person only at or above the matching similarity.")
        self._twin = None if twin is None else float(twin)
        # Pairs of numbers that stood in view at the same time: different people.
        self._distinct = set()
        self._joined = []
        self._confirmed = []
        self._observed = {}
        self._settled = set()
        self._checks = []
        self._tracks = {}
        self._live = {cam: set() for cam in cameras}
        self._known = set()
        self._grants = {}
        self._shared_fallback = {}
        self._discontinuities = set()
        self._revision = 0
        self._last_probe = None
        self._last_probe_time = -math.inf
        self._last_prune = -math.inf

    def restore(self, rows, offset):
        """Import previously numbered clean camera cohorts as appearance references."""
        coord = self._coordinator
        for gid, cam, utc, views in sorted(rows, key=lambda r: r[2]):
            if cam not in self._live:
                continue
            coherent = coord._coherent(np.asarray(views, np.float32))
            if coherent is None:
                continue
            mean = _vector(coherent.mean(axis=0), coord.dim)
            latest = dict(camera_id=cam, timestamp=utc-offset, bbox=None)
            if gid in coord._records:
                coord._records[gid]["templates"] = coord._templates(gid, mean)
                coord._records[gid]["last_seen"] = latest
            else:
                coord._records[gid] = dict(anchor=mean, templates=[mean], last_seen=latest, restored=True)
            self._known.add(gid)

    def restore_profiles(self, records, offset):
        """Restore original immutable anchors and up to eight accepted templates."""
        for gid, record in records.items():
            latest = dict(record["last_seen"])
            latest["timestamp"] -= offset
            self._coordinator._records[gid] = dict(anchor=record["anchor"].copy(),
                templates=[t.copy() for t in record["templates"]], last_seen=latest, restored=True)
            self._known.add(gid)

    def discard_segment(self, camera, segment):
        track = self._tracks.get(segment)
        if track is not None and track.camera == camera:
            del self._tracks[segment]
            self._live[camera].discard(segment)
            self._grants.pop(segment, None)
            self._shared_fallback.pop(segment, None)
            self._coordinator.forget_key((camera, segment))
            self._discontinuities.discard((camera,segment))
            self._settled.discard((camera, segment))
            self._revision += 1

    def reset(self, camera=None):
        for selected in (list(self._live) if camera is None else [camera]):
            for key, track in tuple(self._tracks.items()):
                if track.camera == selected:
                    self.discard_segment(selected, key)
            self._coordinator.mark_unavailable(selected)
        self._grants.clear()
        self._shared_fallback.clear()

    def drain_discontinuities(self):
        discontinuities, self._discontinuities = self._discontinuities, set()
        return discontinuities

    def drain_checks(self):
        """Scores behind recent appearance verdicts, for the decision log."""
        checks, self._checks = self._checks, []
        return checks

    def drain_confirmed(self):
        """(camera, segment) of tracks whose number a fresh cohort has just confirmed."""
        confirmed, self._confirmed = self._confirmed, []
        return confirmed

    def drain_joined(self):
        """(number given up, number kept) for records that turned out to be one person."""
        joined, self._joined = self._joined, []
        return joined

    def enrolled(self, gid):
        return gid in self._coordinator._records

    def _told_apart(self, tr):
        """This track's own number and the numbers it was told apart from are different people."""
        if self._twin is not None and tr.gid and not tr.suspect:
            if len(self._distinct) > 20000:
                self._distinct.clear()
            self._distinct.update(frozenset((tr.gid, other)) for other in tr.excluded if other != tr.gid)

    def _alike(self, first, second):
        """How much two records look like one person: each one's first appearance against the other."""
        coord = self._coordinator
        return min(coord._score(first, coord._records[second]["anchor"]),
                   coord._score(second, coord._records[first]["anchor"]))

    def _join_twins(self, tracks, decisions):
        """Join gallery records that are one person. Returns True when any were joined.

        ``tracks`` are (segment, track) whose fresh cohort the matcher left
        ambiguous. The cohort must clearly show one known person, and every
        number competing for it must be a record of that same person: alike
        each other, never in view together, and none of them ruled out for
        this track. Records that are not alike each other need more: every
        cohort of the track has to match all of them for ``BRIDGE_SECONDS``.
        The number a track holds in view is kept, otherwise the earliest.
        """
        if self._twin is None:
            return False
        coord, joined = self._coordinator, False
        for key, tr in tracks:
            ckey = tr.camera, key
            decision = decisions.get(ckey)
            bridge, tr.bridge = tr.bridge, None
            if decision is None or decision.state != "UNRESOLVED_AMBIGUOUS" or tr.evidence is None:
                continue
            mean = _vector(tr.evidence.vectors.mean(axis=0), coord.dim)
            scores = sorted(((coord._score(gid, mean), gid) for gid in coord._records), reverse=True)
            top, best = scores[0]
            if not coord._individual_support(best, tr.evidence.vectors):
                continue
            close = scores[:1] + [item for item in scores[1:] if item[0] >= coord.uncertain and top - item[0] < coord.margin]
            group = [gid for _, gid in close]
            pairs = list(itertools.combinations(group, 2))
            if len(group) < 2 or any(frozenset(pair) in self._distinct for pair in pairs):
                continue
            how = {}
            if any(self._alike(a, b) < self._twin for a, b in pairs):
                if close[-1][0] < self._twin:
                    continue
                members, stamp = frozenset(group), tr.evidence.timestamp
                since = bridge[1] if bridge is not None and bridge[0] == members else stamp
                tr.bridge = members, since
                if stamp - since < self.BRIDGE_SECONDS:
                    continue
                how = dict(cohort=round(close[-1][0], 3), seconds=round(stamp - since, 1))
            # A record of the same person that this track was told apart from,
            # or that stands elsewhere in this view, leaves the question open.
            related = [gid for gid in coord._records
                       if gid in group or any(self._alike(gid, member) >= self._twin for member in group)]
            if any(gid in tr.excluded or coord._blockers(gid, ckey) for gid in related):
                continue
            holders = {}
            for segment, other in self._tracks.items():
                if other.gid in group and segment in self._live[other.camera]:
                    holders.setdefault(other.gid, []).append(other)
            if len(holders) > 1 or any(other.suspect for others in holders.values() for other in others):
                continue
            keep = next(iter(holders), None) or min(group, key=lambda gid: (len(gid), gid))
            for gid in group:
                if gid != keep:
                    self._checks.append(dict(kind="joined", camera=tr.camera, segment=key, id=keep, was=gid,
                                             alike=round(self._alike(gid, keep), 3), **how))
                    self._join(gid, keep)
                    joined = True
        return joined

    def _join(self, gone, keep):
        """Fold one record into another record of the same person."""
        coord = self._coordinator
        old, record = coord._records.pop(gone), coord._records[keep]
        for vector in (old["anchor"], *old["templates"]):
            record["templates"] = coord._templates(keep, vector)
        if old["last_seen"]["timestamp"] > record["last_seen"]["timestamp"]:
            record["last_seen"] = old["last_seen"]
        record["restored"] = bool(record.get("restored") and old.get("restored"))
        self._changes.dirty.discard(gone)
        self._changes.dirty.add(keep)
        self._known.discard(gone)
        for key, track in tuple(self._tracks.items()):
            if track.gid == gone:
                # No track in view holds it. One that just left cannot bring it back.
                self.discard_segment(track.camera, key)
            elif gone in track.excluded:
                track.excluded.discard(gone)
                if track.gid != keep:
                    track.excluded.add(keep)
        self._distinct = {pair if gone not in pair else frozenset((*(pair - {gone}), keep)) for pair in self._distinct}
        self._joined.append((gone, keep))
        self._revision += 1

    def doubt(self, camera, segment):
        """This track took its number by place. Its next clean cohort must resemble the owner."""
        tr = self._tracks.get(segment)
        if tr is not None and tr.camera == camera:
            tr.suspect = True

    def mistaken(self, camera, segment):
        """The number sat on the wrong person here. Forget the segment and what it implied.

        Standing beside a number proves somebody is another person only while
        that number is on its real owner.
        """
        track = self._tracks.get(segment)
        if track is not None and track.camera == camera and track.gid:
            # Tracks of other cameras may have been told apart from it as well.
            for other in self._tracks.values():
                other.excluded.discard(track.gid)
                other.companions.pop(track.gid, None)
            self._distinct = {pair for pair in self._distinct if track.gid not in pair}
        self.discard_segment(camera, segment)

    def exclude(self, camera, segment, gid):
        """Another camera shows this number on somebody who cannot be this track's person."""
        tr = self._tracks.get(segment)
        if tr is None or tr.camera != camera or tr.gid == gid:
            return
        tr.excluded.add(gid)
        tr.companions.pop(gid, None)
        self._told_apart(tr)

    def void_evidence(self, camera, segment, since):
        """The local appearance on this track changed after ``since``.

        The number stays where the tracker holds it. Evidence captured up to
        that moment may show somebody else and can no longer support a match.
        """
        tr = self._tracks.get(segment)
        if tr is None or tr.camera != camera:
            return
        tr.interrupted_at = max(tr.interrupted_at, since)
        tr.suspect = True
        tr.bridge = None
        # The box may now hold one of the people this track stood beside.
        tr.excluded.clear()
        tr.companions.clear()
        if tr.evidence is not None and tr.first_capture <= since:
            tr.evidence = None
            tr.proposal = None
        self._grants.pop(segment, None)
        self._shared_fallback.pop(segment, None)
        self._revision += 1

    def drain_settled(self):
        """Timeout numbers that no longer wait for an earlier number."""
        settled, self._settled = self._settled, set()
        return settled

    def forget(self, gids):
        expired = set(gids)
        if not expired:
            return
        for gid in expired:
            self._coordinator._records.pop(gid, None)
        self._changes.dirty.difference_update(expired)
        self._shared_fallback = {key: grant for key, grant in self._shared_fallback.items() if grant[0] not in expired}
        self._known.difference_update(expired)
        self._distinct = {pair for pair in self._distinct if not pair & expired}
        for key, track in tuple(self._tracks.items()):
            if track.gid in expired:
                self.discard_segment(track.camera, key)
        self._grants.clear()
        self._revision += 1

    def prune(self, now):
        if now - self._last_prune < 1.:
            return
        self._last_prune = now
        for key, track in tuple(self._tracks.items()):
            if key not in self._live[track.camera] and now-track.last > self._ttl:
                self.discard_segment(track.camera, key)

    def _update_visible(self, camera, stamp, boxes):
        visible = set(boxes)
        if visible != self._live[camera]:
            self._revision += 1
        self._live[camera] = visible
        self._coordinator.observe(camera, stamp, boxes)

    def observe(self, camera, stamp, labels, detections=None, unverified=()):
        """``unverified`` are segments that took their number by place in this frame."""
        boxes = {row["segment"]: row.get("bbox") for row in labels.values()}
        self._update_visible(camera, stamp, boxes)
        weak = {d.track_id for d in detections if d.cls == "person" and d.conf < self._confidence} if detections is not None else set()
        if detections is None:
            blocked, brief = set(), set()
        elif self._tolerance > 0:
            # Weak untracked geometry or one dim detection is not a tracking
            # hazard. Only a sustained run of such frames interrupts evidence.
            blocked, brief = overlap_interruptions(detections, max_overlap=self._overlap,
                                                   min_detection_confidence=self._confidence)
            brief = (brief | weak) - blocked
        else:
            blocked = weak | occluded_track_ids(detections, max_overlap=self._overlap,
                                                min_detection_confidence=self._confidence)
            brief = set()
        previous = self._observed.get(camera, -math.inf)
        self._observed[camera] = stamp
        # A number that awaits its appearance check may sit on the wrong
        # person. Standing beside it proves nothing about anybody.
        doubted = set(unverified) | {key for key in boxes if (held := self._tracks.get(key)) is not None and held.suspect}
        numbered = {row["global_id"]: boxes[row["segment"]] for row in labels.values()
                    if row["global_id"] and row["segment"] not in doubted}
        for raw, row in labels.items():
            key, gid = row["segment"], row["global_id"]
            tr = self._tracks.get(key)
            if tr is None:
                tr = self._tracks[key] = _Track(camera, raw, stamp, stamp, boxes[key], None)
            tr.last, tr.box = stamp, boxes[key]
            if self._late_merge and tr.box is not None:
                # Overlapping or momentary boxes can be tracker fragments of
                # one person. Half a second apart in one view is somebody else.
                for other, box in numbered.items():
                    if (other == gid or other in tr.excluded or box is None
                            or overlap_fraction(tr.box, box) >= self._overlap):
                        continue
                    since, latest = tr.companions.get(other, (stamp, stamp))
                    if stamp - latest > 1.:
                        since = stamp
                    tr.companions[other] = since, stamp
                    if stamp - since >= .5:
                        tr.excluded.add(other)
                        del tr.companions[other]
                        if key not in doubted:
                            self._told_apart(tr)
            interrupted = raw in blocked
            if raw in brief:
                if tr.soft_at != previous:
                    tr.soft_since = stamp
                tr.soft_at = stamp
                interrupted = stamp - tr.soft_since >= self._tolerance
            if interrupted:
                tr.interrupted_at = stamp
                tr.evidence = None
                self._grants.pop(key, None)
                self._shared_fallback.pop(key, None)
            if gid != tr.gid:
                self._revision += 1
                tr.gid = gid
                tr.proposal, tr.deferred_at = None, math.inf
                if gid:
                    self._known.add(gid)
                    tr.excluded.discard(gid)
                    tr.companions.pop(gid, None)
                    # Keep every published owner exclusive within its view,
                    # including a timeout allocation that has no clean crop.
                    if gid in self._coordinator._records:
                        self._coordinator._owners[camera, key] = gid
                    if key not in doubted:
                        self._told_apart(tr)
            if gid:
                self._touch_location(gid, camera, stamp, tr.box)

    def _touch_location(self, gid, camera, stamp, box):
        # The old coordinator normally takes its clock from a confirmed crop.
        # A numbered track can stay continuously visible between clean crops.
        # Its published box updates travel timing only, never crop freshness.
        record = self._coordinator._records.get(gid)
        if record and stamp >= record["last_seen"]["timestamp"]:
            record["last_seen"] = dict(camera_id=camera, timestamp=stamp, bbox=box)

    def collect(self, completed):
        updated = set()
        for packet in completed:
            cam, key, stamp, vectors = packet[:4]
            first = packet[4] if len(packet) > 4 else stamp
            tr = self._tracks.get(key)
            if (tr is None or tr.camera != cam or not tr.first <= first <= stamp <= tr.last
                    or first <= tr.interrupted_at or stamp <= tr.last_packet
                    or (tr.interrupted_at > -math.inf and len(packet) < 5)):
                continue
            vectors = np.asarray(vectors, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] != self._coordinator.dim or not 3 <= len(vectors) <= 5:
                continue
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or norms.min() < 1e-8:
                continue
            views = self._coordinator._coherent(vectors / norms)
            tr.last_packet = stamp
            tr.version += 1
            tr.evidence = None if views is None else Evidence((cam,key), stamp, views, tr.version, tr.box, False)
            tr.first_capture = first
            tr.proposal = None
            self._grants.pop(key, None)
            updated.add(key)
        if updated:
            self._revision += 1
        return updated

    def callback(self, camera, stamp, detections, previous, clock):
        coord = self._coordinator
        blocked = occluded_track_ids(detections, max_overlap=self._overlap,
                                     min_detection_confidence=self._confidence)
        rows = []
        for detection in detections:
            if detection.cls != "person":
                continue
            row = previous.get(detection.track_id)
            tr = self._tracks.get(row["segment"]) if row else None
            if tr and tr.camera == camera:
                rows.append((detection, row))
        self._update_visible(camera, stamp, {r["segment"]: d.box for d, r in rows})
        usable = {r["segment"] for d, r in rows if d.track_id not in blocked and d.conf >= self._confidence}
        now = clock()
        candidates = []
        for cam, visible in self._live.items():
            for key in sorted(visible):
                tr = self._tracks.get(key)
                if (tr is None or tr.gid or tr.evidence is None or now >= tr.first + self._window
                        or now - tr.evidence.timestamp >= self._ttl or (cam == camera and key not in usable)):
                    continue
                candidates.append(tr.evidence)
        if candidates and coord._records:
            revision = self._revision, tuple(e.key for e in candidates)
            # Recheck time-dependent original source release and watermark rules.
            if revision != self._last_probe or now - self._last_probe_time >= .5:
                self._last_probe, self._last_probe_time = revision, now
                self._grants.clear()
                results = coord.proposals(candidates)
                if self._join_twins([(e.key[1], self._tracks[e.key[1]]) for e in candidates], results):
                    results = coord.proposals(candidates)
                for (cam, key), result in results.items():
                    tr = self._tracks[key]
                    if not result.global_id:
                        continue
                    waiting = coord._waiting.get((cam,key))
                    if waiting and waiting[0] == result.global_id and tr.first_capture < waiting[2]:
                        continue
                    self._grants[key] = (result, coord._records[result.global_id]["last_seen"]["camera_id"],
                                         tr.version)
        else:
            self._grants.clear()
            self._last_probe = None

        def resolve(cam, segment, first, timestamp, occupied):
            current = clock()
            if current >= first + self._window:
                return None
            grant = self._grants.get(segment)
            if segment in usable and grant:
                result, source, version = grant
                tr = self._tracks[segment]
                gid = result.global_id
                if (version == tr.version and tr.evidence and current - tr.evidence.timestamp < self._ttl
                        and gid not in occupied and not coord._blockers(gid, (cam,segment))):
                    return LocalDifferMatch(gid) if source == camera else gid
            return False if self._known else None
        return resolve

    def fallback(self, camera, segment, stamp, allocate, *, detections=None):
        """Publish one *new* number for a verified simultaneous cold-start group."""
        target = self._tracks.get(segment)
        if target is None or not target.evidence or target.camera != camera:
            return allocate()
        if detections is not None:
            blocked = occluded_track_ids(detections, max_overlap=self._overlap, min_detection_confidence=self._confidence)
            if target.raw in blocked or not any(d.cls == "person" and d.track_id == target.raw and
                                                d.conf >= self._confidence for d in detections):
                return allocate()
        coord = self._coordinator
        reserved = self._shared_fallback.pop(segment, None)
        if reserved:
            gid, version, when = reserved
            if (target.version == version and 0 <= stamp - when <= coord.grace
                    and not coord._blockers(gid, (camera,segment))):
                return gid

        fresh, incoming = [], []
        for cam, visible in self._live.items():
            for key in sorted(visible):
                tr = self._tracks[key]
                ev = tr.evidence
                if ev is None or abs(stamp-tr.last) > coord.grace or abs(stamp-ev.timestamp) >= self._ttl:
                    continue
                item = (ev, _vector(ev.vectors.mean(axis=0), coord.dim))
                fresh.append(item)
                if tr.gid is None:
                    incoming.append(item)
        if not any(ev.key == (camera,segment) for ev, _ in incoming) or len(incoming) < 2:
            return allocate()
        gids = sorted(coord._records)
        scores = np.array([[coord._score(gid, mean) for gid in gids] for _, mean in incoming])
        assignments = coord._assign_existing(scores, incoming)
        for group in coord._new_groups(incoming, assignments, fresh):
            keys = [incoming[i][0].key for i in group]
            if len(keys) < 2 or (camera,segment) not in keys:
                continue
            gid = allocate()
            for _, key in keys:
                if key != segment:
                    self._shared_fallback[key] = (gid, self._tracks[key].version, stamp)
            return gid
        return allocate()

    def _unenrolled(self, tr):
        return bool(tr.gid and tr.evidence and tr.gid not in self._coordinator._records
                    and tr.last - tr.evidence.timestamp < self._ttl)

    def _first_cohorts(self, keys):
        """Classify clean cohorts on numbers that have no gallery record yet.

        Returns the tracks to enroll now as new people. A verified match with
        an earlier free number becomes a proposal for the track policy; other
        plausible resemblance waits briefly for another cohort.
        """
        coord = self._coordinator
        if not coord._records:
            return set(keys)
        # Competing claims are resolved jointly, exactly like fresh arrivals.
        late = {key: tr for key, tr in self._tracks.items()
                if self._unenrolled(tr) and (key in keys or key in self._live[tr.camera])}
        waiting = [tr.evidence for cam in self._live for key in sorted(self._live[cam])
                   if (tr := self._tracks.get(key)) is not None and not tr.gid and tr.evidence
                   and tr.last - tr.evidence.timestamp < self._ttl]
        evidence = [tr.evidence for tr in late.values()] + waiting
        decisions = coord.proposals(evidence)
        if self._join_twins([(key, late[key]) for key in keys], decisions):
            decisions = coord.proposals(evidence)
        enroll = set()
        for key in keys:
            tr = late[key]
            ckey = tr.camera, key
            mean = _vector(tr.evidence.vectors.mean(axis=0), coord.dim)
            scores = {gid: coord._score(gid, mean) for gid in coord._records}
            barred = {gid for gid in scores if gid in tr.excluded or coord._blockers(gid, ckey)}
            rivals = {gid for gid, score in scores.items() if score >= coord.uncertain and gid not in barred}
            decision = decisions.get(ckey)
            matched = decision.global_id if decision is not None and decision.state == "MATCHED" else None
            # A second record this alike a known person would be that person
            # enrolled twice, unless the two were seen side by side.
            twin = max(((score, gid) for gid, score in scores.items() if gid not in tr.excluded), default=(-1., None))
            twin = twin[1] if self._twin is not None and twin[0] >= self._twin else None
            if matched in rivals:
                # The verified number is this person's, whichever was issued
                # first. The timeout number has no record and is given up.
                tr.proposal = decision, tr.version
                verdict = "is " + matched
            else:
                if rivals:
                    tr.deferred_at = min(tr.deferred_at, tr.last)
                # Nobody plausible, or only people seen beside this track,
                # makes a new person at once. Other resemblance waits, and a
                # later cohort that resembles nobody does not end the wait:
                # it may be the least typical view of the person resembled.
                began = tr.deferred_at < math.inf
                waited = not began or tr.last - tr.deferred_at >= self._late_window
                if twin is not None and waited:
                    verdict = "like " + twin
                elif waited:
                    enroll.add(key)
                    verdict = "new after waiting" if began else "new"
                else:
                    verdict = "unclear"
            ranked = sorted(scores.items(), key=lambda item: -item[1])[:3]
            self._checks.append(dict(kind="first_cohort", camera=tr.camera, segment=key, id=tr.gid, verdict=verdict,
                                     best=round(ranked[0][1], 3), state=decision.state if decision is not None else None,
                                     top=[[gid, round(score, 3)] for gid, score in ranked],
                                     barred=sorted(gid for gid, _ in ranked if gid in barred),
                                     **self._timing(tr)))
        return enroll

    @staticmethod
    def _timing(tr):
        """Where the time went: until the first clean view, collecting the cohort, and encoding it."""
        return dict(first_clean=round(tr.first_capture - tr.first, 2),
                    collected=round(tr.evidence.timestamp - tr.first_capture, 2),
                    encoded=round(tr.last - tr.evidence.timestamp, 2))

    def late_candidate(self, camera, segment, occupied):
        """An earlier number verified for this visible timeout allocation, or None."""
        tr = self._tracks.get(segment)
        if tr is None or tr.camera != camera or tr.proposal is None:
            return None
        decision, version = tr.proposal
        gid, coord = decision.global_id, self._coordinator
        if (version != tr.version or not tr.evidence or tr.last - tr.evidence.timestamp >= self._ttl
                or gid not in coord._records or gid in occupied or gid in tr.excluded
                or coord._blockers(gid, (camera, segment))):
            return None
        source = coord._records[gid]["last_seen"]["camera_id"]
        return LocalDifferMatch(gid) if source == camera else gid

    def decline(self, camera, segment):
        """The track policy could not use this proposal. Wait for the next cohort."""
        tr = self._tracks.get(segment)
        if tr is not None and tr.camera == camera:
            tr.proposal = None

    def adopt(self, camera, segment, gid):
        """The track policy published the proposed earlier number on this track."""
        tr = self._tracks.get(segment)
        if tr is None or tr.camera != camera or tr.proposal is None or tr.proposal[0].global_id != gid:
            return
        decision, version = tr.proposal
        tr.proposal, tr.deferred_at = None, math.inf
        tr.gid = gid
        self._told_apart(tr)
        self._known.add(gid)
        self._revision += 1
        coord = self._coordinator
        if version == tr.version and tr.evidence and gid in coord._records:
            coord.accept_published(tr.evidence, gid, _vector(tr.evidence.vectors.mean(axis=0), coord.dim), decision)
            self._touch_location(gid, camera, tr.last, tr.box)

    def save_ready(self, segments, save, offset):
        coord = self._coordinator
        ready = []
        for key in sorted(segments):
            tr = self._tracks.get(key)
            if (tr is None or not tr.gid or not tr.evidence or tr.learned_version == tr.version
                    or tr.last - tr.evidence.timestamp >= self._ttl):
                continue
            tr.learned_version = tr.version
            ready.append((key, tr))
        granted = {key for key, tr in ready if (grant := self._grants.get(key))
                   and grant[0].global_id == tr.gid and grant[2] == tr.version}
        first = {key for key, tr in ready if key not in granted and self._late_merge and self._unenrolled(tr)}
        enroll = self._first_cohorts(first) if first else set()
        for key, tr in ready:
            if self._tracks.get(key) is not tr:
                # Its number was a second record of somebody and is gone.
                continue
            ev, gid = tr.evidence, tr.gid
            mean = _vector(ev.vectors.mean(axis=0), coord.dim)
            grant = self._grants.pop(key, None)
            suspect, tr.suspect = tr.suspect, False
            if key in granted:
                coord.accept_published(ev, gid, mean, grant[0])
            else:
                if key in first:
                    # A track sharing this allocation may have enrolled the
                    # number a moment ago. Otherwise hold a number that waits
                    # for a verified earlier one or for a clearer cohort.
                    if key not in enroll and gid not in coord._records:
                        continue
                    self._settled.add((tr.camera, key))
                    self._confirmed.append((tr.camera, key))
                    suspect = False
                # A doubted number ends when the fresh cohort no longer
                # resembles the owner: after an abrupt local change, or when
                # the number was bound by place and never checked.
                own = coord._score(gid, mean) if suspect and gid in coord._records else None
                ended = coord.learn_assigned(ev, gid, mean) or (own is not None and own < coord.uncertain)
                if own is not None:
                    self._checks.append(dict(kind="doubt", camera=tr.camera, segment=key, id=gid,
                                             score=round(own, 3), kept=not ended, **self._timing(tr)))
                    if not ended:
                        # The number taken by place is this person's.
                        self._confirmed.append((tr.camera, key))
                        self._told_apart(tr)
                if ended:
                    self._discontinuities.add((tr.camera,key))
            self._touch_location(gid, tr.camera, tr.last, tr.box)
            self._revision += 1
        for gid in list(self._changes.dirty):
            record = coord._records[gid]
            location = dict(record["last_seen"])
            location["timestamp"] += offset
            if save(gid, record["anchor"], record["templates"], location) is False:
                self.forget({gid})
            self._changes.dirty.discard(gid)
