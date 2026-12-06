"""Match recent cross-camera DIFFER cohorts without blocking the frame loop on inference."""
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from .crowd_assignment import assign_identities
from .detection_geometry import _iou, occluded_track_ids
from .global_identity import camera_relationships, mutual_crop_support
from .handoff_departures import RecentDepartures


@dataclass
class _Encounter:
    camera: str
    first: float
    last: float
    gid: str | None
    cohorts: tuple = ()
    anchor: np.ndarray | None = None
    encoded_at: float = -math.inf
    interrupted_at: float = -math.inf
    drift: bool = False
    saved_at: float = -math.inf
    late_checked: tuple | None = None
    origin: tuple | None = None


@dataclass
class _RestartLocation:
    last: float
    box: tuple
    first_segment: str | None = None
    contested: bool = False


def _cohorts(vectors, threshold):
    """Consider coherent triples, always including the newest capture."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != 1024 or not 3 <= len(vectors) <= 5:
        return ()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or norms.min() < 1e-8:
        return ()
    vectors = vectors / norms
    cohorts = []
    for a, b in combinations(range(len(vectors) - 1), 2):
        views = vectors[[a, b, -1]]
        if (views @ views.T).min() + 1e-6 < threshold:
            continue
        mean = views.mean(axis=0)
        mean /= np.linalg.norm(mean)
        # Conflicting plausible groups provide no reliable appearance.
        if any(float(mean @ previous) < threshold for _, previous in cohorts):
            return ()
        cohorts.append((views, mean))
    return tuple(cohorts)


def _comparison(left, right, threshold, *, late=False):
    strongest = supported = -math.inf
    for lv, lm in left:
        for rv, rm in right:
            score = float(lm @ rm)
            strongest = max(strongest, score)
            if late:
                strong = max(.88, threshold)
                if score < strong:
                    continue
                # All three views in both directions (including the latest)
                # must support the match. Four must also meet the higher
                # threshold used to reconcile an already displayed number.
                agreement = np.concatenate((lv @ rm, rv @ lm))
                verified = agreement.min() >= max(.82, threshold) and np.count_nonzero(agreement >= strong) >= 4
            else:
                verified = mutual_crop_support(lv, lm, rv, rm, threshold, 3, True, True)
            if verified:
                supported = max(supported, score)
    return strongest, supported


class HandoffGallery:
    def __init__(self, cameras, settings):
        association = settings.get("association", {})
        declared = association.get("camera_relationships", {})
        active_pairs = {source: {dest: mode for dest, mode in links.items() if dest in cameras}
                        for source, links in declared.items() if source in cameras}
        self.relationships = camera_relationships(cameras, active_pairs)
        self.transitions = association.get("transitions")
        self.travel = min(1800., float(association.get("max_transition_seconds", 900.)))
        self.min_travel = float(association.get("min_transition_seconds", 0.))
        self.window = float(settings["recovery_seconds"])
        self.restart_window = max(0., float(settings.get("restart_recovery_seconds", 60.)))
        self.match = float(association.get("match_min_similarity", .82))
        self.uncertain = float(association.get("uncertain_min_similarity", .80))
        self.margin = float(association.get("assignment_margin", .08))
        self.coherence = float(association.get("cohort_min_similarity", .82))
        self.confidence = float(settings.get("quality", {}).get("min_detection_confidence", .5))
        self.max_overlap = float(settings.get("quality", {}).get("max_overlap", .25))
        self.entries = {}
        self.references = {}
        self._restart_locations = {}
        self.visible = {}
        self.departures = RecentDepartures()
        self._pruned = -math.inf
        self.evidence_revision = 0
        self.late_freshness = min(8., float(settings.get("validation_ttl_seconds", 8.)))
        self.reentry = min(1800., float(association.get("same_camera_reentry_seconds", 900.)))

    def restore(self, rows, offset):
        ordered = sorted(rows, key=lambda row: row[2])
        latest = {(gid, camera): utc for gid, camera, utc, _ in ordered}
        for gid, camera, utc, views in ordered:
            if camera not in self.relationships:
                continue
            stamp = utc - offset
            cohorts = _cohorts(views, self.coherence)
            if cohorts:
                previous = self.references.get((gid, camera))
                if previous and previous.encoded_at != stamp:
                    self.references[gid, camera, previous.encoded_at] = previous
                self.references[gid, camera] = _Encounter(
                    camera, stamp, stamp, gid, cohorts=cohorts, anchor=cohorts[0][1],
                    encoded_at=stamp, saved_at=stamp,
                    # The store keeps one bank per original number/camera.
                    # Extra rows in this same restore for a canonical number
                    # are distinct explicitly linked reference owners.
                    origin=(("stored", gid, camera) if utc == latest[gid, camera]
                            else ("linked", gid, camera, utc)))

    def on_restore_locations(self, locations):
        """Attach the old process's last boxes and times in the local clock domain."""
        self._restart_locations = {}
        for (gid, camera), (last, bbox) in locations.items():
            if camera not in self.relationships or bbox is None:
                continue
            try:
                box = tuple(map(float, bbox))
                last = float(last)
            except (TypeError, ValueError):
                continue
            if (len(box) == 4 and all(map(math.isfinite, box)) and math.isfinite(last)
                    and box[2] > box[0] and box[3] > box[1]):
                self._restart_locations[gid, camera] = _RestartLocation(last, box)

    def _observe_locations(self, camera, stamp, labels, detections):
        for key, loc in list(self._restart_locations.items()):
            if stamp - loc.last > self.restart_window:
                del self._restart_locations[key]
            elif key[1] == camera and detections is not None and not loc.contested:
                for det in detections:
                    row = labels.get(det.track_id)
                    if det.cls != "person" or not row or _iou(det.box, loc.box) < .65:
                        continue
                    if loc.first_segment is None:
                        loc.first_segment = row["segment"]
                    elif loc.first_segment != row["segment"]:
                        loc.contested = True
                        break

    def _restart_candidate(self, camera, stamp, key, box, index, gids, scores, late):
        """Break a gallery tie only for one spatially continuous, verified return."""
        p = self.entries[key]
        recent = {gid for (gid, _), loc in self._restart_locations.items()
                  if 0 <= stamp - loc.last <= self.restart_window}
        nearby = [(gid, loc) for (gid, cam), loc in self._restart_locations.items()
                  if cam == camera and 0 <= stamp - loc.last <= self.restart_window and _iou(box, loc.box) >= .65]
        if len(nearby) != 1:
            return None
        gid, loc = nearby[0]
        if (loc.contested or loc.first_segment not in (None, key) or loc.last > p.first or gid not in gids
                or any(e.gid == gid for e in self.entries.values())):
            return None
        j = gids.index(gid)
        reference = self.references.get((gid, camera))
        if (not np.isfinite(scores[index, j]) or reference is None
                or not 0 <= stamp - reference.encoded_at <= self.reentry
                or p.first - reference.last < self.min_travel):
            return None
        _, verified = _comparison(p.cohorts, reference.cohorts, max(.82, self.match), late=late)
        if verified < max(.88, self.match):
            return None
        recent.update(e.gid for e in self.entries.values() if stamp - e.last <= self.restart_window)
        for col, score in enumerate(scores[index]):
            if col != j and (score > verified + .02 or
                             (gids[col] in recent and score > verified - self.margin)):
                return None
        if any(row != index and value > verified - self.margin for row, value in enumerate(scores[:, j])):
            return None
        return gid

    def save_ready(self, segments, save, offset):
        for segment in segments:
            entry = self.entries.get(segment)
            if entry and entry.gid and entry.cohorts and not entry.drift and entry.encoded_at > entry.saved_at:
                previous = self.references.get((entry.gid, entry.camera))
                if previous and previous.encoded_at >= entry.encoded_at:
                    entry.saved_at = entry.encoded_at
                    continue
                if previous and previous.anchor is not None and any(
                        float(mean @ previous.anchor) < self.coherence for _, mean in entry.cohorts):
                    entry.drift = True
                    entry.cohorts = ()
                    continue
                views, _ = max(entry.cohorts, key=lambda cohort: float((cohort[0] @ cohort[0].T).min()))
                save(entry.gid, entry.camera, entry.encoded_at + offset, views)
                entry.saved_at = entry.encoded_at
                self.references[entry.gid, entry.camera] = _Encounter(
                    entry.camera, entry.first, entry.last, entry.gid, cohorts=entry.cohorts,
                    anchor=previous.anchor if previous else entry.anchor,
                    encoded_at=entry.encoded_at, saved_at=entry.encoded_at, origin=entry.origin)

    def _family_candidate(self, row, entry, gids, scores, comparisons, stamp):
        """Require two independent references to support one exact incoming triple."""
        col = int(np.nanargmax(scores[row]))
        threshold = max(.82, self.match)
        margin = max(.08, self.margin)
        sources = [s for s, admissible in comparisons.get((row, col), ()) if admissible and s.origin is not None]
        if len({s.origin for s in sources}) < 2:
            return None
        best, origin_camera = -math.inf, None
        for triple in entry.cohorts:
            supporting_origins = set()
            strict, camera = -math.inf, None
            for source in sources:
                _, normal = _comparison((triple,), source.cohorts, threshold)
                if not math.isfinite(normal):
                    continue
                supporting_origins.add(source.origin)
                _, verified = _comparison((triple,), source.cohorts, threshold, late=True)
                if verified > strict:
                    strict, camera = verified, source.camera
            if len(supporting_origins) >= 2 and strict > best:
                best, origin_camera = strict, camera
        if origin_camera is None:
            return None
        if any(i != row and score >= best - margin for i, score in enumerate(scores[:, col])):
            return None
        for rival_col, score in enumerate(scores[row]):
            if rival_col == col or not np.isfinite(score):
                continue
            if score >= best - .025:
                return None
            if score >= best - margin:
                # Even an unrelated, timing-ineligible alternative stays a
                # competitor if its actual crops support the similar score.
                for other, _ in comparisons.get((row, rival_col), ()):
                    _, normal = _comparison(entry.cohorts, other.cohorts, threshold)
                    if normal >= best - margin:
                        return None
        # Number order and occupancy can rule out an assignment, but an
        # indistinguishable known person still vetoes this ambiguity exception.
        scored = {gid for gid, value in zip(gids, scores[row]) if np.isfinite(value)}
        for other in (*self.entries.values(), *self.references.values()):
            if not other.gid or other.gid in scored or other.gid == entry.gid or other.drift or not other.cohorts:
                continue
            horizon = self.reentry if other.camera == entry.camera else self.travel
            if stamp - other.encoded_at > horizon or stamp - other.last > horizon:
                continue
            score, normal = _comparison(entry.cohorts, other.cohorts, threshold)
            if score >= best - .025 or normal >= best - margin:
                return None
        return gids[col], origin_camera

    def forget(self, gids):
        if gids:
            self.departures.forget(gids)
            self.entries = {key: entry for key, entry in self.entries.items() if entry.gid not in gids}
            self.references = {key: entry for key, entry in self.references.items() if entry.gid not in gids}
            self._restart_locations = {k: v for k, v in self._restart_locations.items() if k[0] not in gids}

    def link_reference(self, alias, canonical):
        """Keep already verified views available under the recovered number in this run."""
        for key, reference in list(self.references.items()):
            if reference.gid == alias:
                del self.references[key]
                reference.gid = canonical
                self.references[canonical, reference.camera, reference.encoded_at] = reference
        for encounter in self.entries.values():
            if encounter.gid == alias:
                encounter.gid = canonical
        self.evidence_revision += 1

    def needs_late_check(self, segment):
        entry = self.entries.get(segment)
        if entry and entry.cohorts and entry.late_checked != (entry.encoded_at, self.evidence_revision):
            entry.late_checked = (entry.encoded_at, self.evidence_revision)
            return True
        return False

    def prune(self, now):
        if now - self._pruned < 1.:
            return
        self._pruned = now
        horizon = max(self.travel, self.reentry)
        self.references = {key: entry for key, entry in self.references.items()
                           if now - entry.encoded_at <= horizon}
        self.entries = {key: entry for key, entry in self.entries.items()
                        if now - entry.last <= (horizon if entry.cohorts else self.window + 1.)}

    def observe(self, camera, stamp, labels, detections=None):
        if self.departures.observe(camera, stamp, labels, detections):
            # A pending fallback may already have its fresh cohort before the
            # source's second empty frame confirms the departure.
            self.evidence_revision += 1
        if self._restart_locations:
            self._observe_locations(camera, stamp, labels, detections)
        self.visible[camera] = {row["global_id"] for row in labels.values() if row["global_id"]}, stamp
        clear = None
        for raw, row in labels.items():
            segment = row["segment"]
            encounter = self.entries.get(segment)
            if encounter is None:
                if len(self.entries) >= 1024:
                    oldest = min(self.entries, key=lambda k: (bool(self.entries[k].cohorts), self.entries[k].last))
                    del self.entries[oldest]
                encounter = self.entries[segment] = _Encounter(camera, stamp, stamp, row["global_id"],
                                                              origin=("segment", camera, segment))
            if detections is not None and (encounter.gid is None or row.get("retry_appearance")):
                if clear is None:
                    blocked = occluded_track_ids(detections, max_overlap=self.max_overlap,
                                                 min_detection_confidence=self.confidence)
                    clear = {d.track_id for d in detections
                             if d.cls == "person" and d.conf >= self.confidence} - blocked
                if raw not in clear:
                    # A reused tracker number can emerge from overlap on a different
                    # person. Only a wholly new cohort can identify the pending track.
                    encounter.interrupted_at = stamp
                    encounter.cohorts = ()
                    encounter.anchor = None
            encounter.last = stamp
            encounter.gid = row["global_id"]

    def collect(self, completed):
        updated = set()
        for packet in completed:
            camera, segment, stamp, vectors = packet[:4]
            first_capture = packet[4] if len(packet) == 5 else None
            entry = self.entries.get(segment)
            if (entry is None or entry.camera != camera or entry.drift or
                    not entry.first <= stamp <= entry.last or stamp <= entry.encoded_at):
                continue
            if first_capture is not None and not entry.first <= first_capture <= stamp:
                continue
            if entry.interrupted_at > -math.inf and (first_capture is None or first_capture <= entry.interrupted_at):
                continue
            cohorts = _cohorts(vectors, self.coherence)
            entry.encoded_at = stamp
            entry.cohorts = cohorts
            updated.add(segment)
            if not cohorts:
                continue
            if entry.anchor is None:
                entry.anchor = cohorts[0][1]
            elif any(float(mean @ entry.anchor) < self.coherence for _, mean in cohorts):
                entry.drift = True
                entry.cohorts = ()
        if updated:
            self.evidence_revision += 1
        return updated

    def callback(self, camera, stamp, detections, previous, clock):
        """Score currently visible, unnumbered arrivals jointly in the destination view."""
        blocked = occluded_track_ids(detections, max_overlap=self.max_overlap,
                                     min_detection_confidence=self.confidence)
        clear = {d.track_id: d.box for d in detections if d.cls == "person" and d.conf >= self.confidence}
        pending = []
        boxes = {}
        visible_ids = {previous[d.track_id]["global_id"] for d in detections
                       if d.cls == "person" and d.track_id in previous and previous[d.track_id]["global_id"]}
        retryable = set()
        for raw in sorted(clear.keys() - blocked):
            row = previous.get(raw)
            if row and (not row["global_id"] or row.get("retry_appearance")):
                key = row["segment"]
                entry = self.entries.get(key)
                late = bool(row.get("retry_appearance"))
                if (entry and not entry.drift and entry.cohorts and
                        ((not late and stamp - entry.first < self.window) or
                         (late and 0 <= stamp - entry.encoded_at < self.late_freshness and not any(
                             e.gid == entry.gid and e is not entry and
                             (e.camera != camera or e.last >= entry.first)
                             for e in self.entries.values())))):
                    pending.append(key)
                    boxes[key] = clear[raw]
                    if late:
                        retryable.add(key)

        donors = []
        can_wait = False
        seen = set()
        for e in (*self.entries.values(), *self.references.values()):
            if not e.gid or e.drift or e.gid in visible_ids:
                continue
            same_camera = e.camera == camera
            if not same_camera and self.transitions is not None and camera not in self.transitions.get(e.camera, ()):
                continue
            horizon = self.reentry if same_camera else self.travel
            if stamp - e.last > horizon:
                continue
            if not e.cohorts:
                # A source may still be collecting its first three clean views.
                can_wait |= not same_camera and stamp - e.last <= self.window
                continue
            if stamp - e.encoded_at <= horizon:
                packet_key = (e.gid, e.camera, e.encoded_at)
                if packet_key not in seen:
                    donors.append(e)
                    seen.add(packet_key)
                can_wait = True

        grants = {}
        if pending and donors:
            gids = sorted({e.gid for e in donors})
            columns = {gid:i for i,gid in enumerate(gids)}
            scores = np.full((len(pending), len(gids)), np.nan)
            supported = np.full_like(scores, -np.inf)
            source_cameras = {}
            comparisons = {}
            for i, key in enumerate(pending):
                p = self.entries[key]
                incompatible = {e.gid for e in self.entries.values() if e.camera == camera
                                and e is not p and e.first <= p.last and e.last >= p.first}
                for source in donors:
                    if source.gid in incompatible or source.gid == p.gid:
                        continue
                    # A number issued after the fallback cannot be its original identity.
                    if key in retryable and int(source.gid[1:]) >= int(p.gid[1:]):
                        continue
                    score, verified = _comparison(p.cohorts, source.cohorts, self.match, late=key in retryable)
                    j = columns[source.gid]
                    if not np.isfinite(scores[i, j]) or score > scores[i, j]:
                        scores[i, j] = score
                    overlapping = self.relationships[source.camera].get(camera) == "overlapping"
                    admissible = overlapping or p.first - source.last >= self.min_travel
                    comparisons.setdefault((i, j), []).append((source, admissible))
                    if admissible:
                        if verified > supported[i, j]:
                            supported[i, j] = verified
                            source_cameras[i, j] = source.camera
            decisions = assign_identities(scores, self.match, self.uncertain, self.margin)
            for i, choice in enumerate(decisions):
                j = choice["candidate"]
                if j is None:
                    continue
                # Unsupported but similar views remain competitors. Discount any
                # margin contributed by a view that could not support this edge.
                penalty = choice["similarity"] - supported[i, j]
                if choice["margin"] - penalty + 1e-12 >= self.margin:
                    grants[pending[i]] = (gids[j], source_cameras[i, j])
            if self._restart_locations:
                granted_ids = {gid for gid, _ in grants.values()}
                for i, choice in enumerate(decisions):
                    if choice["status"] != "AMBIGUOUS":
                        continue
                    key = pending[i]
                    gid = self._restart_candidate(camera, stamp, key, boxes[key], i, gids, scores, key in retryable)
                    if gid and gid not in granted_ids:
                        grants[key] = (gid, camera)
                        granted_ids.add(gid)
            granted_ids = {gid for gid, _ in grants.values()}
            for i, choice in enumerate(decisions):
                key = pending[i]
                if choice["status"] != "AMBIGUOUS" or key in grants:
                    continue
                candidate = self.departures.candidate(camera, stamp, self.entries[key], i, gids, scores, self, _comparison)
                if candidate is None:
                    candidate = self._family_candidate(i, self.entries[key], gids, scores, comparisons, stamp)
                if candidate and candidate[0] not in granted_ids:
                    grants[key] = candidate
                    granted_ids.add(candidate[0])

        def resolve(cam, segment, first, now, occupied):
            if not can_wait or (segment not in retryable and clock() >= first + self.window):
                return None
            grant = grants.get(segment)
            if grant is None or grant[0] in occupied:
                return False
            gid, origin = grant
            for other, (ids, last) in self.visible.items():
                if (other != cam and gid in ids and now-last < self.window
                        and self.relationships[other][cam] != "overlapping"):
                    return False
            if origin == cam:
                from .track_first import LocalDifferMatch
                return LocalDifferMatch(gid)
            return gid
        return resolve
