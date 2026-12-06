"""Number visible tracker observations and age the shared catalogue even when cameras disconnect."""
from __future__ import annotations

import atexit
import threading
import time
import weakref
from functools import partial

from src import config
from .identity_store import IdentityStore, retention_seconds
from .reid_models import LiveReIDModels
from .track_first import LocalDifferMatch, TrackFirstPolicy


class TrackCatalogue:
    """One durable writer per server. Fresh allocations commit before a label is returned."""

    def __init__(self, store, existing_policy, purge_search, *, wall_clock=time.time):
        self.store = store
        self.wall_clock = wall_clock
        self.purge_search = purge_search
        self._lock = threading.RLock()
        self._pending = {}
        self._sessions = weakref.WeakSet()
        self._stop = threading.Event()
        self._error = False
        self.store.begin_track_retention(wall_clock(), existing_policy=existing_policy)
        # Remove overdue catalogue entries before serving lookups. Archive cleanup
        # can wait on another SQLite writer and is retried from the durable queue.
        self.store.expire_tracks(wall_clock(), queue_cleanup=True)
        self._thread = threading.Thread(target=self._run, name="nabeeh-id-expiry", daemon=True)
        self._thread.start()

    def observe(self, gid, segment, camera, utc, bbox):
        with self._lock:
            self._pending[gid, segment, camera] = (gid, segment, camera, utc, bbox)

    def register(self, service):
        with self._lock:
            self._sessions.add(service)

    def maintain(self):
        with self._lock:
            # Flush the latest sighting, including a disappearing track's final frame,
            # before computing expiry across all cameras.
            if self._pending:
                self.store.touch_tracks(self._pending.values())
                self._pending.clear()
            expired_ids = self.store.expire_tracks(self.wall_clock(), queue_cleanup=True)
            sessions = tuple(self._sessions)
        for service in sessions:
            service.drop_stale(expired_ids)
        expired = self.store.pending_expirations()
        if expired:
            self.purge_search(expired)
            self.store.ack_expirations(expired)
        self._error = False

    def health(self):
        return (("unavailable", "Identity catalogue maintenance could not finish.")
                if self._error else ("ready", "Live tracking numbers are active."))

    def snapshot(self, tracks, selected_gid=None):
        active = {}
        for track in tracks:
            gid = track.get("global_id")
            if gid:
                active.setdefault(gid, set()).add(track["camera_id"])
        people = self.store.people()
        for person in people:
            person["active_cameras"] = sorted(active.get(person["global_id"], ()))
            person["status"] = "visible" if person["active_cameras"] else "last_seen"
        history = {selected_gid: self.store.history(selected_gid, limit=50)} if selected_gid else {}
        state, message = self.health()
        return dict(state=state, message=message, people=people, tracks=tracks, history=history,
                    assignment_policy="track_first")

    def _run(self):
        while not self._stop.wait(1.0):
            try:
                self.maintain()
            except Exception:
                # Keep pending writes for a retry and surface the maintenance error.
                self._error = True

    def close(self):
        self._stop.set()
        self._thread.join()
        try:
            self.maintain()
        finally:
            self.store.close()


_catalogue_lock = threading.Lock()
_catalogue = None


def live_catalogue(settings):
    global _catalogue
    with _catalogue_lock:
        if _catalogue is None:
            path = config.project_path(settings["store_path"])
            store = IdentityStore(path, LiveReIDModels.embedding_namespace,
                                  retention=retention_seconds(settings))
            try:
                from src.search.live_index import purge_expired_search
                dashboard_path = config.project_path(config.load("thresholds")["pipeline"]["db_path"])
                _catalogue = TrackCatalogue(store, settings["existing_id_retention"],
                                            partial(purge_expired_search, dashboard_path))
            except BaseException:
                store.close()
                raise
            atexit.register(_catalogue.close)
        return _catalogue


def disconnected_snapshot(selected_gid):
    if _catalogue is None:
        return {}
    return _catalogue.snapshot([], selected_gid)


class TrackIdentityService:
    def __init__(self, catalogue, cameras, *, clock=time.monotonic, settings=None, encoder=None):
        self.catalogue = catalogue
        self.cameras = tuple(cameras)
        self.clock = clock
        self._lock = threading.RLock()
        settings = settings or {}
        self._legacy_differ = settings.get("handoff_matcher") == "legacy_differ"
        self._window = float(settings.get("recovery_seconds", .5))
        late_merge = settings.get("late_merge", False)
        if not isinstance(late_merge, bool):
            raise ValueError("Late merging must be enabled with a boolean.")
        # Only the DIFFER gallery can settle or reconcile a deadline number.
        checked = bool(self._legacy_differ and settings.get("handoff_differ") and self.cameras)
        self._late_merge = bool(late_merge and checked)
        # A number bound by place is provisional until the DIFFER gallery has
        # checked it, so place re-binding needs that gallery.
        position = settings.get("position_rebind_seconds", 0.) if checked else 0.
        # Frames missing for this long end every binding in a camera.
        self._blind = float(settings.get("blind_seconds", self._window))
        # One person in two overlapping views carries one number. Like place
        # re-binding, the shared number is provisional until DIFFER checks it.
        self._overlap = None
        shared = settings.get("overlap_handoff", False)
        if not isinstance(shared, bool):
            raise ValueError("Number sharing between overlapping cameras must be enabled with a boolean.")
        if shared and checked:
            relationships = settings.get("association", {}).get("camera_relationships", {})
            pairs = [(camera, other) for camera, row in relationships.items() for other, mode in row.items()
                     if mode == "overlapping" and camera in self.cameras and other in self.cameras]
            if pairs:
                from .overlap_map import OverlapMap
                path = settings.get("overlap_map_path")
                self._overlap = OverlapMap(pairs, config.project_path(path) if path else None)
        # One number cannot be on two people. Where two cameras share a strip
        # of the room, their boxes tell when two tracks cannot be one person.
        self._strip = None
        shifts = settings.get("overlap_shift") or {}
        if not isinstance(shifts, dict) or not all(isinstance(row, dict) for row in shifts.values()):
            raise ValueError("The shift between two overlapping cameras must be given per camera pair.")
        bands = {(first, second): band for first, row in shifts.items() for second, band in row.items()
                 if first in self.cameras and second in self.cameras}
        if bands:
            from .overlap_map import SharedStrip
            self._strip = SharedStrip(bands)
        self._policy = TrackFirstPolicy(recovery_seconds=self._window,
                                       raw_return_frames=settings.get("raw_return_frames"),
                                       raw_return_seconds=settings.get("raw_return_seconds"),
                                       wait_for_deadline=self._legacy_differ, late_merge=self._late_merge,
                                       position_seconds=position, blind_seconds=settings.get("blind_seconds"),
                                       overlap=self._overlap, strip=self._strip)
        self._events = None
        if settings.get("event_log_path"):
            from .identity_events import IdentityEvents
            self._events = IdentityEvents(config.project_path(settings["event_log_path"]))
            self._events.note(utc=round(self.catalogue.wall_clock(), 3), event="started", settings={
                name: settings.get(name) for name in (
                    "recovery_seconds", "blind_seconds", "position_rebind_seconds", "late_merge",
                    "late_merge_seconds", "refresh_seconds", "local_appearance_veto_action",
                    "duplicate_min_similarity")},
                overlap=self._overlap.describe() if self._overlap is not None else None,
                shared_strip={f"{first}>{second}": list(band) for (first, second), band in bands.items()})
        self._gallery = self._encoder = None
        if settings.get("handoff_differ") and self.cameras:
            if self._legacy_differ:
                from .legacy_differ_gallery import LegacyDifferGallery
                self._gallery = LegacyDifferGallery(self.cameras, settings)
            else:
                from .handoff_match import HandoffGallery
                self._gallery = HandoffGallery(self.cameras, settings)
            self._wall_offset = self.catalogue.wall_clock() - self.clock()
            rows = self.catalogue.store.track_appearances(include_linked=not self._legacy_differ)
            self._gallery.restore(rows, self._wall_offset)
            if self._legacy_differ:
                self._gallery.restore_profiles(self.catalogue.store.records(), self._wall_offset)
            else:
                since = self.catalogue.wall_clock() - self._gallery.restart_window
                locations = self.catalogue.store.recent_track_locations(since)
                self._gallery.on_restore_locations({key: (utc - self._wall_offset, bbox)
                                                   for key, (utc, bbox) in locations.items()})
            if encoder is None:
                from .startup_encoder import startup_encoder
                encoder = startup_encoder.acquire(settings)
            self._encoder = encoder
        self._latest = {}
        self._contexts = {}
        self._closed = False
        self.catalogue.register(self)

    def drop_stale(self, expired_ids=()):
        with self._lock:
            now = self.clock()
            self._policy.forget(expired_ids)
            if self._gallery is not None:
                self._gallery.forget(expired_ids)
                self._gallery.prune(now)
            for camera, (stamp, _) in list(self._latest.items()):
                if now - stamp > max(1., self._blind):
                    self._policy.reset(camera)
                    self._contexts.pop(camera, None)
                    if self._legacy_differ and self._gallery is not None:
                        self._gallery.reset(camera)
                    elif self._gallery is not None:
                        self._gallery.departures.reset(camera)
                    del self._latest[camera]

    def submit(self, camera, frame, detections):
        now = self.clock()
        stamp = float(frame.captured_at)
        if camera not in self.cameras or not 0 <= now - stamp <= 1.0:
            return {}
        utc = self.catalogue.wall_clock() - (now - stamp)

        def allocate(cam, segment, bbox, timestamp):
            create = partial(self.catalogue.store.create_track_identity, cam, utc, bbox, segment)
            if self._legacy_differ and self._gallery is not None:
                return self._gallery.fallback(cam, segment, timestamp, create, detections=detections)
            return create()

        with self._lock:
            if self._closed:
                return {}
            previous = self._latest.get(camera)
            if previous is not None and stamp <= previous[0]:
                return {}
            context = (frame.generation, frame.connection_id)
            handoff = None
            if self._encoder is not None:
                if self._legacy_differ:
                    if camera in self._contexts and self._contexts[camera] != context:
                        self._gallery.reset(camera)
                        previous = None
                    self._contexts[camera] = context
                    breaks = set()
                    for source in (self._encoder, self._gallery):
                        interrupted = getattr(source, "drain_discontinuities", None)
                        if interrupted is not None:
                            breaks.update(interrupted())
                    doubts = getattr(self._encoder, "drain_reverifications", None)
                    for cam, segment, since in (doubts() if doubts is not None else ()):
                        self._gallery.void_evidence(cam, segment, since)
                    for cam, segment in breaks:
                        self._policy.discontinue(cam, segment)
                        self._gallery.mistaken(cam, segment)
                        if self._events is not None:
                            self._events.ended(cam, segment, utc, "appearance no longer matched")
                        if cam in self._latest:
                            at, labels = self._latest[cam]
                            self._latest[cam] = at, {r: row for r, row in labels.items() if row["segment"] != segment}
                            if cam == camera and previous is not None:
                                previous = self._latest[cam]
                else:
                    self._gallery.departures.begin_frame(camera, stamp, context)
                updated = self._gallery.collect(self._encoder.drain())
                self._gallery.prune(now)
                if self._encoder_state() != "unavailable":
                    resolve = None

                    def handoff(cam, segment, first, timestamp, occupied):
                        nonlocal resolve
                        if resolve is None:
                            resolve = self._gallery.callback(camera, stamp, detections,
                                                             previous[1] if previous else {}, self.clock)
                        candidate = resolve(cam, segment, first, timestamp, occupied)
                        if isinstance(candidate, str) and not self.catalogue.store.can_recover_track(candidate, self.catalogue.wall_clock()):
                            self._gallery.forget({candidate})
                            return None
                        return candidate
            elsewhere = frozenset(row["global_id"] for cam, (at, rows) in self._latest.items()
                                  if cam != camera and now - at < 1. for row in rows.values() if row["global_id"])
            shape = getattr(frame.image, "shape", None)
            labels = self._policy.update(camera, context, stamp, detections, allocate=allocate,
                                         image=frame.image, handoff=handoff,
                                         decision_clock=self.clock if self._legacy_differ else None,
                                         visible_elsewhere=elsewhere,
                                         frame_size=(shape[1], shape[0]) if shape and len(shape) >= 2 else None)
            self._latest[camera] = (stamp, labels)
            for cam, segment, reason in self._policy.drain_breaks():
                # The number sat on the wrong person: it went back to whoever
                # stayed in its place, or the other camera shows it elsewhere.
                if self._legacy_differ and self._gallery is not None:
                    self._gallery.mistaken(cam, segment)
                if self._events is not None:
                    self._events.ended(cam, segment, utc, reason)
            unchecked = [row["segment"] for row in labels.values() if row.pop("verify", False)]
            if self._overlap is not None:
                self._overlap.save(now)
            if self._late_merge and handoff is not None:
                self._merge_late(camera, labels)
            for cam, segment, gid in self._policy.drain_exclusions():
                if self._legacy_differ and self._gallery is not None:
                    self._gallery.exclude(cam, segment, gid)
            for cam, segment, gid, box, other, other_box in self._policy.drain_vetoes():
                if self._events is not None:
                    self._events.note(utc=round(utc, 3), camera=cam, event="refused", segment=segment, id=gid,
                                      reason="another camera shows this number on somebody else",
                                      box=[round(value) for value in box], other_camera=other,
                                      other_box=None if other_box is None else [round(value) for value in other_box])
            if self._encoder is not None and not self._legacy_differ:
                occupied = {row["global_id"] for row in labels.values() if row["global_id"]}
                for raw, row in labels.items():
                    before = previous[1].get(raw, {}) if previous else {}
                    if (not handoff or not row.get("retry_appearance") or not before.get("retry_appearance")
                            or before.get("segment") != row["segment"]
                            or not self._gallery.needs_late_check(row["segment"])):
                        continue
                    segment = row["segment"]
                    entry = self._gallery.entries[segment]
                    old_gid = row["global_id"]
                    candidate = handoff(camera, segment, entry.first, stamp, occupied)
                    if isinstance(candidate, str) and self._policy.confirm_appearance(camera, segment, old_gid, candidate):
                        occupied.add(candidate)
                        self.catalogue.store.link_track_reference(old_gid, str(candidate))
                        row.update(global_id=str(candidate), state="TRACK_RECOVERED", recovery_basis="differ",
                                   recovery_scope="same_camera" if isinstance(candidate, LocalDifferMatch) else "cross_camera",
                                   reason="Fresh appearance evidence recovered the earlier tracking number.")
                        row.pop("retry_appearance", None)
                        entry.gid = str(candidate)
                        entry.saved_at = -float("inf")
                        self._gallery.link_reference(old_gid, str(candidate))
            if self._encoder is not None:
                if self._legacy_differ:
                    self._gallery.observe(camera, stamp, labels, detections=detections, unverified=unchecked)
                    for segment in unchecked:
                        self._gallery.doubt(camera, segment)
                else:
                    self._gallery.observe(camera, stamp, labels, detections=detections)
                save = (self.catalogue.store.save_assigned_gallery if self._legacy_differ
                        else self.catalogue.store.save_track_appearance)
                self._gallery.save_ready(updated | {row["segment"] for row in labels.values()},
                                         save, self._wall_offset)
                if self._legacy_differ:
                    for cam, segment in self._gallery.drain_confirmed():
                        # Appearance confirmed a number that was taken by place.
                        self._policy.trust(cam, segment)
                    for gone, kept in self._gallery.drain_joined():
                        # Two records were one person. The number given up cannot come back.
                        self._policy.forget({gone})
                        try:
                            self.catalogue.store.link_track_reference(gone, kept)
                        except ValueError:
                            # The link is bookkeeping, and only an earlier number can be linked to.
                            pass
                if self._late_merge:
                    for cam, segment in self._gallery.drain_settled():
                        self._policy.settle(cam, segment)
                        if cam == camera:
                            for row in labels.values():
                                if row["segment"] == segment:
                                    row.pop("retry_appearance", None)
                self._encoder.submit(camera, frame, detections, labels)
                progress = getattr(self._encoder, "progress", None)
                if progress is not None:
                    for label in labels.values():
                        if label["global_id"] is None:
                            label["progress"] = progress(camera, label["segment"])
            for label in labels.values():
                if label.get("global_id"):
                    self.catalogue.observe(label["global_id"], label["segment"], camera, utc, label["bbox"])
            if self._events is not None:
                self._events.frame(camera, stamp, utc, labels)
                checks = getattr(self._gallery, "drain_checks", None)
                for check in (checks() if checks is not None else ()):
                    self._events.note(utc=round(utc, 3), event="check", **check)
                view = getattr(self._encoder, "local_view", None)
                if view is not None:
                    self._events.fast(camera, utc, labels, view)
            return labels

    def _merge_late(self, camera, labels):
        """Restore a verified number on a visible track numbered at its deadline.

        The appearance evidence finished after the deadline. The deadline number
        has no gallery record, so this track keeps one identity instead of two.
        """
        store = self.catalogue.store
        occupied = {row["global_id"] for row in labels.values() if row["global_id"]}
        for row in labels.values():
            old_gid, segment = row["global_id"], row["segment"]
            if not old_gid or not row.get("retry_appearance"):
                continue
            if self._gallery.enrolled(old_gid):
                # Another track sharing this number already enrolled it.
                self._policy.settle(camera, segment)
                row.pop("retry_appearance", None)
                continue
            candidate = self._gallery.late_candidate(camera, segment, occupied - {old_gid})
            if candidate is None:
                continue
            if not store.can_recover_track(candidate, self.catalogue.wall_clock()):
                self._gallery.forget({candidate})
                continue
            if not self._policy.confirm_appearance(camera, segment, old_gid, candidate, any_order=True):
                self._gallery.decline(camera, segment)
                continue
            verified = str(candidate)
            occupied.discard(old_gid)
            occupied.add(verified)
            try:
                store.link_track_reference(old_gid, verified)
            except ValueError:
                # The reference link is bookkeeping. The label is already correct.
                pass
            row.update(global_id=verified, state="TRACK_RECOVERED", recovery_basis="differ",
                       recovery_scope="same_camera" if isinstance(candidate, LocalDifferMatch) else "cross_camera",
                       reason="Late appearance evidence restored this person's verified tracking number.")
            row.pop("retry_appearance", None)
            self._gallery.adopt(camera, segment, verified)

    def _encoder_state(self):
        status = getattr(self._encoder, "status", None)
        return status()["state"] if status is not None else "ready"

    def health(self):
        state, message = self.catalogue.health()
        if state == "ready" and self._encoder is not None:
            encoder_state = self._encoder_state()
            if encoder_state == "unavailable":
                return "unavailable", "Local numbering is active. Cross-camera DIFFER is unavailable."
            if encoder_state == "loading":
                return "loading", "Local numbering is active. The cross-camera appearance model is warming up."
        return state, message

    def reset(self):
        with self._lock:
            self._policy.reset()
            self._latest.clear()
            self._contexts.clear()
            if self._legacy_differ and self._gallery is not None:
                self._gallery.reset()
            elif self._gallery is not None:
                self._gallery.departures.reset()
                self._gallery.entries.clear()
                self._gallery.visible.clear()

    def stop(self, timeout=None):
        with self._lock:
            self._closed = True
            self.reset()
            if self._overlap is not None:
                self._overlap.save()
            if self._events is not None:
                self._events.close()
        return self._encoder.stop(timeout=timeout) if self._encoder is not None else True

    def snapshot(self, selected_gid=None):
        now = self.clock()
        with self._lock:
            tracks = [dict(label, camera_id=cam, local_track=raw)
                      for cam, (stamp, labels) in self._latest.items() if 0 <= now - stamp < .5
                      for raw, label in labels.items()]
        snapshot = self.catalogue.snapshot(tracks, selected_gid)
        snapshot["state"], snapshot["message"] = self.health()
        return snapshot
