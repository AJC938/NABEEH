from types import SimpleNamespace

from src.live.identity_store import IdentityStore
from src.live.track_service import TrackCatalogue, TrackIdentityService
from src.live.tracking import observed_rows


def test_fresh_labels_recovery_and_expiry_after_disconnect(tmp_path):
    now = [1000.]
    clock = lambda: now[0]
    store = IdentityStore(tmp_path / 'ids.sqlite3', 'fixture', vector_dim=2, clock=clock)
    erased = set()
    catalogue = TrackCatalogue(store, 'grace', erased.update, wall_clock=clock)
    try:
        worker = TrackIdentityService(catalogue, ['A', 'B'], clock=clock)

        def submit(cam, raw_ids):
            detections = [SimpleNamespace(cls='person', track_id=n, conf=.9, box=(10, 10, 100, 150))
                          for n in raw_ids]
            frame = SimpleNamespace(captured_at=clock(), image=None, generation='session', connection_id=1)
            return observed_rows(detections, worker.submit(cam, frame, detections))

        a = submit('A', [1])[0]['global_id']
        b = submit('B', [1])[0]['global_id']
        assert a and b and a != b
        now[0] += .1
        assert not submit('A', [])
        now[0] += .15
        recovered = submit('A', [2])[0]
        assert (recovered['global_id'], recovered['state']) == (a, 'TRACK_RECOVERED')
        catalogue.maintain()
        assert worker.snapshot(a)['history'][a][0]['timestamp'] == now[0]
        now[0] += .5
        replacement = submit('A', [2])[0]['global_id']
        assert replacement not in (None, a, b)
        worker.stop()
        now[0] = 1300.
        catalogue.maintain()
        assert erased == {b} and store.lookup(a)
        now[0] += .25
        catalogue.maintain()
        assert erased == {a,b} and not store.history(a) and store.lookup(replacement)
        now[0] += .5
        catalogue.maintain()
        assert erased == {a,b,replacement} and store.people() == []
    finally:
        catalogue.close()


def test_locked_archive_cleanup_retries_after_profile_expiry(tmp_path):
    now = [100.]
    clock = lambda: now[0]
    attempts = []
    def purge(gids):
        attempts.append(list(gids))
        if len(attempts) == 1:
            raise OSError('temporarily inaccessible')
    store = IdentityStore(tmp_path / 'store.sqlite', 'fixture', vector_dim=2, clock=clock)
    catalogue = TrackCatalogue(store, 'immediate', purge, wall_clock=clock)
    try:
        gid = store.create_track_identity('A',100.,None)
        now[0] += 300.
        import pytest
        with pytest.raises(OSError):
            catalogue.maintain()
        assert store.lookup(gid) is None and store.pending_expirations() == [gid]
        catalogue.maintain()
        assert attempts == [[gid],[gid]] and store.pending_expirations() == []
    finally:
        catalogue.close()


def test_late_match_restored_reference_same_camera_return_and_expiry(tmp_path, monkeypatch):
    import numpy as np
    from unittest.mock import Mock

    clock_value = [1000.]
    clock = lambda: clock_value[0]
    store = IdentityStore(tmp_path / 'live.sqlite', 'verified-test', clock=clock)
    locations = Mock(wraps=store.recent_track_locations)
    monkeypatch.setattr(store, "recent_track_locations", locations)
    catalogue = TrackCatalogue(store, 'grace', lambda _: None, wall_clock=clock)
    vectors = np.zeros((3, 1024), np.float32)
    vectors[:, 1] = 1.

    class Encoder:
        def __init__(self):
            self.output = []

        def submit(self, *args):
            pass

        def drain(self):
            result, self.output = self.output, []
            return result

        def stop(self, timeout=None):
            return True

    features = Encoder()
    settings = {'recovery_seconds': 2., 'handoff_differ': True, 'restart_recovery_seconds': 45.,
                'association': {'camera_relationships': {'A': {'B': 'overlapping'}}}}

    def start():
        return TrackIdentityService(catalogue, ['A', 'B'], settings=settings, clock=clock, encoder=features)

    def see(service, camera, stamp, raw=None):
        clock_value[0] = stamp
        detections = [] if raw is None else [SimpleNamespace(
            cls='person', track_id=raw, conf=.9, box=(10, 5, 100, 170))]
        frame = SimpleNamespace(generation='epoch', connection_id=1, captured_at=stamp, image=None)
        return service.submit(camera, frame, detections).get(raw)

    service = start()
    try:
        locations.assert_called_once_with(955.)
        first = see(service, 'A', 1000., 1)
        gid = first['global_id']
        features.output = [('A', first['segment'], 1000., vectors, 1000.)]
        see(service, 'A', 1000.1, 1)
        assert len(store.track_appearances(0)) == 1
        see(service, 'A', 1000.2)
        service.stop()
        service = start()
        initial = see(service, 'B', 1010., 2)
        assert initial['global_id'] is None
        see(service, 'B', 1011., 2)
        fallback = see(service, 'B', 1012., 2)
        assert fallback['retry_appearance'] and fallback['global_id'] != gid
        features.output = [('B', initial['segment'], 1012., vectors, 1011.)]
        recovered = see(service, 'B', 1012.1, 2)
        assert (recovered['global_id'], recovered['recovery_basis']) == (gid, 'differ')
        assert not recovered.get('retry_appearance')
        assert store.lookup(fallback['global_id'])
        assert {row[0] for row in store.track_appearances(0)} == {gid}
        see(service, 'B', 1012.2)
        new = see(service, 'B', 1020., 9)
        assert new['global_id'] is None
        features.output = [('B', new['segment'], 1020., vectors, 1020.)]
        assert see(service, 'B', 1020.1, 9)['global_id'] == gid
        catalogue.maintain()
        clock_value[0] += 1801.
        catalogue.maintain()
        assert store.track_appearances(0) == [] and store.lookup(gid) is None
    finally:
        service.stop()
        catalogue.close()


def test_verified_reference_links_reuse_views_and_expire_without_changing_sightings(tmp_path):
    import numpy as np

    with IdentityStore(tmp_path / 'ids.db', 'fixture', vector_dim=3) as store:
        store.begin_track_retention(100., existing_policy='grace')
        older = store.create_track_identity('A', 101., (1,1,4,8), 'first')
        newer = store.create_track_identity('B', 110., (3,2,8,9), 'second')
        views = np.eye(3, dtype=np.float32)
        store.save_track_appearance(older, 'A', 101., views)
        store.save_track_appearance(newer, 'B', 110., views)
        store.link_track_reference(newer, older)
        store.link_track_reference(newer, older)
        assert {(g,c) for g,c,_,_ in store.track_appearances(100.)} == {(older,'A'),(older,'B')}
        assert [(g,c) for g,c,_,_ in store.track_appearances(include_linked=False)] == [(older,'A')]
        assert store.history(newer)[0]['camera_id'] == 'B'
        assert store.history(older)[0]['camera_id'] == 'A'
        assert store.recent_track_locations(100.)[older, 'B'] == (110., [3.,2.,8.,9.])
        assert store.expire_tracks(402.) == {older}
        assert store.track_appearances(100.) == []
        assert store.lookup(newer)


import pytest


@pytest.mark.parametrize("late_merge", [False, True])
def test_minute_fallback_and_its_differ_gallery_recover_after_restart(tmp_path, late_merge):
    import numpy as np
    from src import config
    now = [1000.]
    clock = lambda: now[0]
    store = IdentityStore(tmp_path / "ids.sqlite", "legacy-service-fixture", clock=clock)
    catalogue = TrackCatalogue(store, "grace", lambda _: None, wall_clock=clock)
    settings = dict(config.load("live_identity"), recovery_seconds=60., handoff_matcher="legacy_differ",
                    late_merge=late_merge, event_log_path=None, blind_seconds=12., overlap_handoff=False)
    views = np.zeros((3, 1024), dtype=np.float32)
    views[:, 0] = 1.

    class Encoder:
        def __init__(self):
            self.mail = []
            self.breaks = []

        def drain(self):
            result, self.mail = self.mail, []
            return result

        def drain_discontinuities(self):
            result, self.breaks = self.breaks, []
            return result

        def submit(self, *args):
            pass

        def stop(self, timeout=None):
            return True

    encoder = Encoder()
    def run():
        return TrackIdentityService(catalogue, ["CAM_A", "CAM_B"], settings=settings, clock=clock, encoder=encoder)

    def see(cam, at, raw=1):
        now[0] = at
        frame = SimpleNamespace(generation="epoch", connection_id=1, captured_at=at, image=None)
        detections = ([SimpleNamespace(cls="person", track_id=raw, conf=.9, box=(10, 10, 70, 150))]
                      if raw is not None else [])
        return service.submit(cam, frame, detections).get(raw)

    service = run()
    try:
        for tick in range(1000, 1060, 5):
            assert see("CAM_A", tick)["global_id"] is None
        pending = see("CAM_A", 1059.9)
        encoder.mail.append(("CAM_A", pending["segment"], 1059.9, views, 1059.))
        fresh = see("CAM_A", 1060.)
        gid = fresh["global_id"]
        assert gid and fresh["state"] == "TRACK_ASSIGNED" and gid in store.records()
        assert "retry_appearance" not in fresh and see("CAM_A", 1060.5)["global_id"] == gid
        catalogue.maintain()
        service.stop()
        service = run()
        arrival = see("CAM_B", 1065., 2)
        assert arrival["global_id"] is None
        encoder.mail.append(("CAM_B", arrival["segment"], 1065., views, 1065.))
        cross = see("CAM_B", 1065.3, 2)
        assert (cross["global_id"], cross["recovery_basis"], cross["recovery_scope"]) == (gid, "differ", "cross_camera")
        # A dubious reused upstream ID is denied the previous person's label
        # even if a delayed feature packet for the retired segment arrives.
        encoder.breaks.append(("CAM_B", cross["segment"]))
        encoder.mail.append(("CAM_B", cross["segment"], 1065.3, views, 1065.))
        split = see("CAM_B", 1065.5, 2)
        assert split["global_id"] is None and split["segment"] != cross["segment"]
        for tick in range(1070, 1126, 5):
            assert see("CAM_B", tick, 2)["global_id"] is None
        allocated = see("CAM_B", 1125.5, 2)
        assert allocated["global_id"] != gid and allocated["state"] == "TRACK_ASSIGNED"
        encoder.mail.append(("CAM_B", allocated["segment"], 1125.5, views, 1125.))
        assert see("CAM_B", 1125.7, 2)["global_id"] == allocated["global_id"]
        settled = see("CAM_B", 1125.8, 2)
        assert len(store.people()) == 2
        if late_merge:
            # The clean cohort finished after the deadline. It restores the
            # earlier number instead of enrolling a second record for one person.
            assert (settled["global_id"], settled["state"], settled["recovery_basis"],
                    settled["recovery_scope"]) == (gid, "TRACK_RECOVERED", "differ", "same_camera")
            assert "retry_appearance" not in settled and set(store.records()) == {gid}
            assert see("CAM_B", 1126., 2)["global_id"] == gid
        else:
            assert settled["global_id"] == allocated["global_id"]
            assert set(store.records()) == {gid, allocated["global_id"]}
    finally:
        service.stop()
        catalogue.close()


class _LegacyEncoder:
    def __init__(self):
        self.mail, self.doubts = [], []

    def drain(self):
        result, self.mail = self.mail, []
        return result

    def drain_reverifications(self):
        result, self.doubts = self.doubts, []
        return result

    def submit(self, *args):
        pass

    def stop(self, timeout=None):
        return True


def _legacy_service(tmp_path, **overrides):
    import numpy as np
    from src import config
    now = [1000.]
    clock = lambda: now[0]
    store = IdentityStore(tmp_path / "ids.sqlite", "legacy-phase-one-fixture", clock=clock)
    catalogue = TrackCatalogue(store, "grace", lambda _: None, wall_clock=clock)
    settings = {**config.load("live_identity"), "handoff_matcher": "legacy_differ", "event_log_path": None,
                "overlap_handoff": False, **overrides}
    encoder = _LegacyEncoder()
    service = TrackIdentityService(catalogue, ["CAM_A", "CAM_B"], settings=settings, clock=clock, encoder=encoder)

    # A test may give the frames a picture (its size is the frame size) and each camera its own box.
    scene = {"image": None, "boxes": {}}

    def see(cam, at, raw):
        now[0] = at
        frame = SimpleNamespace(generation="epoch", connection_id=1, captured_at=at, image=scene["image"])
        box = scene["boxes"].get(cam, (10, 10, 70, 150))
        people = [] if raw is None else [SimpleNamespace(cls="person", track_id=raw, conf=.9, box=box)]
        return service.submit(cam, frame, people).get(raw)

    def views(axis):
        result = np.zeros((3, 1024), dtype=np.float32)
        result[:, axis] = 1.
        return result

    return SimpleNamespace(store=store, catalogue=catalogue, settings=settings, encoder=encoder,
                           service=service, see=see, views=views, scene=scene)


def test_abrupt_local_change_keeps_the_number_unless_differ_also_disagrees(tmp_path):
    live = _legacy_service(tmp_path, recovery_seconds=60., blind_seconds=12.)
    see, encoder = live.see, live.encoder
    try:
        for tick in range(1000, 1060, 5):
            assert see("CAM_A", tick, 1)["global_id"] is None
        segment = see("CAM_A", 1059.9, 1)["segment"]
        encoder.mail.append(("CAM_A", segment, 1059.9, live.views(0), 1059.))
        gid = see("CAM_A", 1060., 1)["global_id"]
        assert gid in live.store.records()
        # OSNet saw an abrupt change. The number stays while DIFFER checks.
        encoder.doubts.append(("CAM_A", segment, 1060.))
        assert see("CAM_A", 1061., 1)["global_id"] == gid
        encoder.mail.append(("CAM_A", segment, 1061., live.views(0), 1060.5))
        assert see("CAM_A", 1061.1, 1)["global_id"] == gid and see("CAM_A", 1061.2, 1)["global_id"] == gid
        encoder.doubts.append(("CAM_A", segment, 1061.2))
        see("CAM_A", 1062., 1)
        encoder.mail.append(("CAM_A", segment, 1062., live.views(5), 1061.5))
        assert see("CAM_A", 1062.1, 1)["global_id"] == gid
        ended = see("CAM_A", 1062.2, 1)
        assert ended["global_id"] is None and ended["segment"] != segment
    finally:
        live.service.stop()
        live.catalogue.close()


def test_cross_camera_arrival_whose_evidence_finishes_late_takes_the_earlier_number(tmp_path):
    live = _legacy_service(tmp_path)
    see, encoder, store = live.see, live.encoder, live.store
    assert live.settings["late_merge"] is True and live.settings["recovery_seconds"] == 2.
    try:
        for step in range(4):
            assert see("CAM_A", 1000. + step * .5, 1)["global_id"] is None
        first = see("CAM_A", 1002., 1)
        gid = first["global_id"]
        assert gid and first["retry_appearance"]
        encoder.mail.append(("CAM_A", first["segment"], 1002., live.views(3), 1001.))
        assert "retry_appearance" not in see("CAM_A", 1002.5, 1) and set(store.records()) == {gid}
        # The same person walks into the other camera while still visible in
        # the first one. No clean cohort is ready before the two-second deadline.
        for step in range(4):
            assert see("CAM_A", 1003. + step * .5, 1)["global_id"] == gid
            assert see("CAM_B", 1003.1 + step * .5, 2)["global_id"] is None
        see("CAM_A", 1005., 1)
        second = see("CAM_B", 1005.1, 2)
        assert second["global_id"] not in (None, gid) and second["retry_appearance"]
        encoder.mail.append(("CAM_B", second["segment"], 1005.1, live.views(3), 1004.5))
        # The late cohort is verified on the next analyzed frame of either
        # camera, and the arrival's next frame carries the earlier number.
        assert see("CAM_A", 1005.5, 1)["global_id"] == gid
        merged = see("CAM_B", 1005.6, 2)
        assert (merged["global_id"], merged["state"], merged["recovery_scope"]) == (gid, "TRACK_RECOVERED", "cross_camera")
        assert "verified" in merged["reason"]
        assert "retry_appearance" not in merged and see("CAM_A", 1006., 1)["global_id"] == gid
        assert set(store.records()) == {gid} and see("CAM_B", 1006.1, 2)["global_id"] == gid
        assert len(store.people()) == 2 and store.lookup(second["global_id"])
    finally:
        live.service.stop()
        live.catalogue.close()


def _numbered_and_enrolled(live, raw=1):
    """One person in CAM_A is numbered at the two-second limit and has a clean record."""
    for step in range(4):
        assert live.see("CAM_A", 1000. + step * .5, raw)["global_id"] is None
    first = live.see("CAM_A", 1002., raw)
    live.encoder.mail.append(("CAM_A", first["segment"], 1002., live.views(3), 1001.))
    assert live.see("CAM_A", 1002.5, raw)["global_id"] == first["global_id"]
    assert set(live.store.records()) == {first["global_id"]}
    return first


@pytest.mark.parametrize("same_person", [True, False])
def test_restarted_local_track_keeps_the_number_until_appearance_disagrees(tmp_path, same_person):
    live = _legacy_service(tmp_path)
    see = live.see
    try:
        first = _numbered_and_enrolled(live)
        gid = first["global_id"]
        # Somebody walks in front for three seconds. The tracker then gives
        # the person a new local track.
        for at in (1003., 1004., 1005.):
            assert see("CAM_A", at, None) is None
        back = see("CAM_A", 1005.5, 7)
        assert (back["global_id"], back["state"], back["recovery_basis"], back["recovery_scope"]) == (
            gid, "TRACK_RECOVERED", "position", "same_camera")
        assert back["segment"] != first["segment"] and "verify" not in back
        row, = observed_rows([SimpleNamespace(cls="person", track_id=7, conf=.9, box=(10, 10, 70, 150))], {7: back})
        assert (row["global_id"], row["recovery_basis"]) == (gid, "position")
        # The first clean cohort on the new local track checks the binding.
        assert see("CAM_A", 1006., 7)["global_id"] == gid
        live.encoder.mail.append(("CAM_A", back["segment"], 1006., live.views(3 if same_person else 5), 1005.6))
        assert see("CAM_A", 1006.1, 7)["global_id"] == gid
        after = see("CAM_A", 1006.2, 7)
        if same_person:
            assert after["global_id"] == gid and after["segment"] == back["segment"]
        else:
            assert after["global_id"] is None and after["segment"] != back["segment"]
            assert see("CAM_A", 1008.2, 7)["global_id"] not in (None, gid)
        assert set(live.store.records()) == {gid}
    finally:
        live.service.stop()
        live.catalogue.close()


def test_place_rebinding_can_be_turned_off_and_needs_the_checking_gallery(tmp_path):
    for overrides in (dict(position_rebind_seconds=0.), dict(handoff_differ=False)):
        folder = tmp_path / str(len(overrides) + ("handoff_differ" in overrides))
        folder.mkdir()
        live = _legacy_service(folder, **overrides)
        try:
            for step in range(4):
                live.see("CAM_A", 1000. + step * .5, 1)
            gid = live.see("CAM_A", 1002., 1)["global_id"]
            assert gid and live.see("CAM_A", 1003., None) is None
            assert live.see("CAM_A", 1003.5, 7)["global_id"] is None
            assert live.see("CAM_A", 1005.5, 7)["global_id"] not in (None, gid)
        finally:
            live.service.stop()
            live.catalogue.close()


def test_decision_log_records_how_each_number_was_given_and_how_long_it_took(tmp_path):
    import json
    log = tmp_path / "decisions" / "events.jsonl"
    live = _legacy_service(tmp_path, event_log_path=str(log))
    see = live.see
    try:
        first = _numbered_and_enrolled(live)
        gid = first["global_id"]
        assert see("CAM_A", 1003., None) is None
        back = see("CAM_A", 1003.5, 7)
        assert back["global_id"] == gid
        see("CAM_A", 1004., 7)
        live.encoder.mail.append(("CAM_A", back["segment"], 1004., live.views(5), 1003.6))
        see("CAM_A", 1004.1, 7)
        assert see("CAM_A", 1004.2, 7)["global_id"] is None
    finally:
        live.service.stop()
        live.catalogue.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert events[0]["event"] == "started" and events[0]["settings"]["recovery_seconds"] == 2.
    assert events[0]["settings"]["position_rebind_seconds"] == 10.
    assert [(e["event"], e.get("id"), e.get("basis"), e.get("waited")) for e in events[1:4]] == [
        ("numbered", gid, "new", 2.), ("left", gid, None, None), ("numbered", gid, "position", 0.)]
    assert events[1]["camera"] == "CAM_A" and events[1]["track"] == 1 and events[1]["box"] == [10, 10, 70, 150]
    assert events[2]["visible"] == 2.5 and events[2]["utc"] == 1002.5
    check = next(e for e in events if e["event"] == "check")
    assert (check["kind"], check["id"], check["kept"], check["score"]) == ("doubt", gid, False, 0.)
    # The first clean view came 0.1 s after the track restarted, the cohort
    # spanned 0.4 s, and its verdict was applied 0.1 s later.
    assert (check["first_clean"], check["collected"], check["encoded"]) == (.1, .4, .1)
    removed = events[-1]
    assert (removed["event"], removed["id"], removed["reason"]) == ("removed", gid, "appearance no longer matched")


def test_decision_log_measures_the_fast_model_on_a_newcomer_without_deciding_anything(tmp_path):
    import json
    import numpy as np
    log = tmp_path / "events.jsonl"
    live = _legacy_service(tmp_path, event_log_path=str(log))
    see = live.see
    views = {}
    live.encoder.local_view = lambda camera, segment: views.get((camera, segment))
    try:
        first = _numbered_and_enrolled(live)
        gid = first["global_id"]
        views["CAM_A", first["segment"]] = (1002.4, np.array([1., 0.], np.float32))
        assert see("CAM_A", 1003., 1)["global_id"] == gid
        arrival = see("CAM_B", 1003.1, 2)
        views["CAM_B", arrival["segment"]] = (1003.4, np.array([.6, .8], np.float32))
        for at in (1003.5, 1003.6):
            assert see("CAM_B", at, 2)["global_id"] is None
    finally:
        live.service.stop()
        live.catalogue.close()
    fast = [event for event in map(json.loads, log.read_text().splitlines()) if event["event"] == "fast"]
    assert fast == [dict(utc=1003.5, camera="CAM_B", event="fast", segment=arrival["segment"], id=None,
                         first_clean=.3, scores={gid: [.6, "CAM_A", 1.]})]


def test_number_shared_by_two_cameras_settles_for_both_tracks(tmp_path):
    live = _legacy_service(tmp_path)
    see, encoder = live.see, live.encoder
    try:
        # One new person enters both overlapping views at almost the same moment.
        for step in range(4):
            a = see("CAM_A", 1000. + step * .5, 1)
            b = see("CAM_B", 1000.05 + step * .5, 2)
            assert a["global_id"] is None and b["global_id"] is None
        encoder.mail += [("CAM_A", a["segment"], 1001.5, live.views(3), 1001.),
                         ("CAM_B", b["segment"], 1001.55, live.views(3), 1001.05)]
        assert see("CAM_A", 1001.9, 1)["global_id"] is None and see("CAM_B", 1001.95, 2)["global_id"] is None
        a, b = see("CAM_A", 1002., 1), see("CAM_B", 1002.05, 2)
        assert a["global_id"] and a["global_id"] == b["global_id"]
        assert set(live.store.records()) == {a["global_id"]}
        a, b = see("CAM_A", 1002.5, 1), see("CAM_B", 1002.55, 2)
        assert a["global_id"] == b["global_id"] and "retry_appearance" not in a and "retry_appearance" not in b
    finally:
        live.service.stop()
        live.catalogue.close()


def _shared_view_service(tmp_path, samples=4, **overrides):
    """CAM_B shows a person 850 pixels right of where CAM_A shows them: a whole body there is a sliver here."""
    import json
    import numpy as np
    path = tmp_path / "overlap.json"
    if samples:
        path.write_text(json.dumps({"version": 1, "pairs": {"CAM_A|CAM_B": {"dx": [850.] * samples, "dy": [0., 0.]}}}))
    live = _legacy_service(tmp_path, **{"overlap_handoff": True, "overlap_map_path": str(path), **overrides})
    live.scene.update(image=np.zeros((540, 960, 3), np.uint8),
                      boxes={"CAM_A": (60, 250, 320, 537), "CAM_B": (912, 300, 960, 538)})
    live.overlap_path = path
    return live


@pytest.mark.parametrize("same_person", [True, False])
def test_overlapping_camera_shares_the_number_by_position_until_appearance_disagrees(tmp_path, same_person):
    import json
    log = tmp_path / "events.jsonl"
    live = _shared_view_service(tmp_path, event_log_path=str(log))
    see = live.see
    try:
        first = _numbered_and_enrolled(live)
        gid = first["global_id"]
        for at in (1003., 1003.2):
            assert see("CAM_A", at, 1)["global_id"] == gid and see("CAM_B", at + .05, 2)["global_id"] is None
        see("CAM_A", 1003.4, 1)
        shared = see("CAM_B", 1003.45, 2)
        assert (shared["global_id"], shared["state"], shared["recovery_basis"], shared["recovery_scope"]) == (
            gid, "TRACK_RECOVERED", "shared_view", "cross_camera")
        assert "verify" not in shared
        row, = observed_rows([SimpleNamespace(cls="person", track_id=2, conf=.9, box=(912, 300, 960, 538))], {2: shared})
        assert (row["global_id"], row["recovery_basis"], row["recovery_scope"]) == (gid, "shared_view", "cross_camera")
        # The first clean cohort in CAM_B checks the shared number.
        see("CAM_A", 1004., 1)
        assert see("CAM_B", 1004.05, 2)["global_id"] == gid
        live.encoder.mail.append(("CAM_B", shared["segment"], 1004.05, live.views(3 if same_person else 5), 1003.6))
        assert see("CAM_A", 1004.1, 1)["global_id"] == gid
        after = see("CAM_B", 1004.15, 2)
        if same_person:
            assert after["global_id"] == gid and after["segment"] == shared["segment"]
        else:
            assert after["global_id"] is None and after["segment"] != shared["segment"]
            # Its place still fits the number, but appearance has ruled the number out here.
            for at in (1004.5, 1004.9, 1005.3, 1005.7, 1006.):
                assert see("CAM_A", at, 1)["global_id"] == gid and see("CAM_B", at + .05, 2)["global_id"] is None
            assert see("CAM_B", 1006.2, 2)["global_id"] not in (None, gid)
        assert set(live.store.records()) == {gid}
    finally:
        live.service.stop()
        live.catalogue.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert events[0]["overlap"] == {"CAM_A>CAM_B": {"samples": 4, "offset": [850., 0.]}}
    given = [(e["camera"], e["id"], e["basis"], e["waited"]) for e in events if e["event"] == "numbered"]
    assert given[:2] == [("CAM_A", gid, "new", 2.), ("CAM_B", gid, "shared_view", .4)]
    check = next(e for e in events if e["event"] == "check")
    assert (check["kind"], check["camera"], check["id"], check["kept"]) == ("doubt", "CAM_B", gid, same_person)
    # Position alone teaches the map nothing: the file holds the four given pairs,
    # and one more only after appearance has confirmed the shared number.
    assert len(json.loads(live.overlap_path.read_text())["pairs"]["CAM_A|CAM_B"]["dx"]) == 4 + same_person


def test_two_cameras_that_numbered_one_person_at_once_settle_on_the_verified_number(tmp_path):
    import json
    log = tmp_path / "events.jsonl"
    live = _shared_view_service(tmp_path, event_log_path=str(log))
    see = live.see
    try:
        for step in range(4):
            assert see("CAM_A", 1000. + step * .5, 1)["global_id"] is None
            assert see("CAM_B", 1000.05 + step * .5, 2)["global_id"] is None
        a, b = see("CAM_A", 1002., 1), see("CAM_B", 1002.05, 2)
        assert a["global_id"] and b["global_id"] and a["global_id"] != b["global_id"]
        # Neither number has a clean view yet: position alone moves neither.
        for at in (1002.4, 1002.8, 1003.2, 1003.6):
            assert see("CAM_A", at, 1)["global_id"] == a["global_id"]
            assert see("CAM_B", at + .05, 2)["global_id"] == b["global_id"]
        # CAM_A's number gets its appearance record. The sliver's number then gives way.
        see("CAM_A", 1004., 1)
        live.encoder.mail.append(("CAM_A", a["segment"], 1004., live.views(3), 1003.5))
        for at in (1004.2, 1004.5, 1004.8, 1005.1):
            assert see("CAM_A", at, 1)["global_id"] == a["global_id"]
            assert see("CAM_B", at + .05, 2)["global_id"] == b["global_id"]
        assert set(live.store.records()) == {a["global_id"]}
        assert see("CAM_A", 1005.4, 1)["global_id"] == a["global_id"]
        merged = see("CAM_B", 1005.45, 2)
        assert (merged["global_id"], merged["segment"], merged["recovery_basis"]) == (
            a["global_id"], b["segment"], "shared_view")
        assert see("CAM_A", 1005.7, 1)["global_id"] == see("CAM_B", 1005.75, 2)["global_id"] == a["global_id"]
    finally:
        live.service.stop()
        live.catalogue.close()
    renumbered, = [e for e in map(json.loads, log.read_text().splitlines()) if e["event"] == "renumbered"]
    assert (renumbered["camera"], renumbered["id"], renumbered["previous"], renumbered["basis"]) == (
        "CAM_B", a["global_id"], b["global_id"], "shared_view")


def test_offset_between_overlapping_cameras_is_learned_from_a_verified_number_and_saved(tmp_path):
    import json
    live = _shared_view_service(tmp_path, samples=0)
    live.scene["boxes"] = {"CAM_A": (20, 100, 100, 400), "CAM_B": (870, 100, 950, 400)}
    see, encoder = live.see, live.encoder
    try:
        assert not live.overlap_path.exists()
        # Appearance gives both views of one new person the same number.
        for step in range(4):
            a, b = see("CAM_A", 1000. + step * .5, 1), see("CAM_B", 1000.05 + step * .5, 2)
        encoder.mail += [("CAM_A", a["segment"], 1001.5, live.views(3), 1001.),
                         ("CAM_B", b["segment"], 1001.55, live.views(3), 1001.05)]
        see("CAM_A", 1001.9, 1), see("CAM_B", 1001.95, 2)
        a, b = see("CAM_A", 1002., 1), see("CAM_B", 1002.05, 2)
        assert a["global_id"] and a["global_id"] == b["global_id"]
        for at in (1002.6, 1003.2, 1003.8):
            see("CAM_A", at, 1), see("CAM_B", at + .05, 2)
    finally:
        live.service.stop()
        live.catalogue.close()
    assert json.loads(live.overlap_path.read_text())["pairs"]["CAM_A|CAM_B"] == {"dx": [850.] * 4, "dy": [0.] * 4}


def test_number_sharing_between_cameras_can_be_turned_off_and_is_checked(tmp_path):
    live = _shared_view_service(tmp_path, overlap_handoff=False)
    try:
        first = _numbered_and_enrolled(live)
        for at in (1003., 1003.2, 1003.4, 1003.6, 1004., 1004.4, 1004.8):
            assert live.see("CAM_A", at, 1)["global_id"] == first["global_id"]
            assert live.see("CAM_B", at + .05, 2)["global_id"] is None
        assert live.see("CAM_B", 1005.1, 2)["global_id"] not in (None, first["global_id"])
    finally:
        live.service.stop()
        live.catalogue.close()
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError):
        _legacy_service(tmp_path / "other", overlap_handoff="yes")


@pytest.mark.parametrize("apart", [True, False])
def test_number_the_other_camera_shows_on_somebody_else_is_refused_and_the_track_is_a_new_person(tmp_path, apart):
    import json
    import numpy as np
    log = tmp_path / "events.jsonl"
    live = _legacy_service(tmp_path, event_log_path=str(log))
    see, encoder, store = live.see, live.encoder, live.store
    assert live.settings["overlap_shift"] == {"CAM_A": {"CAM_B": [.65, 1.]}}
    live.scene["image"] = np.zeros((540, 960, 3), np.uint8)
    # Camera A's right half and camera B's left half are never one person.
    # A box near camera A's left border and a sliver at camera B's right border can be.
    there, here = ((500, 250, 700, 537), (100, 250, 300, 537)) if apart else ((60, 250, 320, 537), (912, 300, 960, 538))
    live.scene["boxes"] = {"CAM_A": there, "CAM_B": here}
    try:
        for step in range(4):
            assert see("CAM_A", 1000. + step * .5, 1)["global_id"] is None
        first = see("CAM_A", 1002., 1)
        gid = first["global_id"]
        encoder.mail.append(("CAM_A", first["segment"], 1002., live.views(3), 1001.))
        assert "retry_appearance" not in see("CAM_A", 1002.5, 1) and set(store.records()) == {gid}
        # The person is hidden in camera A while somebody who looks the same enters camera B.
        assert see("CAM_A", 1003., None) is None
        for step in range(4):
            assert see("CAM_B", 1003.1 + step * .5, 2)["global_id"] is None
        second = see("CAM_B", 1005.1, 2)
        other = second["global_id"]
        assert other not in (None, gid) and second["retry_appearance"]
        encoder.mail.append(("CAM_B", second["segment"], 1005.1, live.views(3), 1004.5))
        # The person in camera A is visible again when the late evidence names their number.
        assert see("CAM_A", 1005.5, 1)["global_id"] == gid
        late = see("CAM_B", 1005.6, 2)
        if not apart:
            assert (late["global_id"], late["recovery_scope"]) == (gid, "cross_camera")
            assert set(store.records()) == {gid}
        else:
            assert late["global_id"] == other and late["retry_appearance"]
            for at in (1006., 1006.5, 1007.):
                assert see("CAM_A", at, 1)["global_id"] == gid
                assert see("CAM_B", at + .1, 2)["global_id"] == other
            # Told apart for good, the track's next cohort enrolls it as a new person.
            encoder.mail.append(("CAM_B", second["segment"], 1007.1, live.views(3), 1006.6))
            see("CAM_A", 1007.5, 1)
            settled = see("CAM_B", 1007.6, 2)
            assert settled["global_id"] == other and "retry_appearance" not in settled
            assert set(store.records()) == {gid, other} and see("CAM_A", 1008., 1)["global_id"] == gid
    finally:
        live.service.stop()
        live.catalogue.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert events[0]["shared_strip"] == {"CAM_A>CAM_B": [.65, 1.]}
    refused = [event for event in events if event["event"] == "refused"]
    verdicts = [event["verdict"] for event in events if event["event"] == "check" and event["camera"] == "CAM_B"]
    if apart:
        assert refused == [dict(utc=1005.6, camera="CAM_B", event="refused", segment=second["segment"], id=gid,
                                reason="another camera shows this number on somebody else",
                                box=[100, 250, 300, 537], other_camera="CAM_A", other_box=[500, 250, 700, 537])]
        assert verdicts == ["is " + gid, "new"]
    else:
        assert refused == [] and verdicts == ["is " + gid]
    assert not [event for event in events if event["event"] == "removed"]


def test_shift_between_cameras_is_checked_and_the_check_can_be_left_out(tmp_path):
    live = _legacy_service(tmp_path, overlap_shift={})
    assert live.service._policy.strip is None
    live.service.stop()
    live.catalogue.close()
    live = _legacy_service(tmp_path / "other", overlap_shift={"CAM_A": {"CAM_B": [.7, .9]}, "CAM_C": {"CAM_A": [.1, .2]}})
    strip = live.service._policy.strip
    assert strip.covers("CAM_B", "CAM_A") and not strip.covers("CAM_A", "CAM_C")
    live.service.stop()
    live.catalogue.close()
    wrong = ({"CAM_A": [.65, 1.]}, [["CAM_A", "CAM_B"]], {"CAM_A": {"CAM_B": [1., .65]}}, {"CAM_A": {"CAM_A": [.65, 1.]}})
    for number, shifts in enumerate(wrong):
        with pytest.raises(ValueError):
            _legacy_service(tmp_path / f"wrong{number}", overlap_shift=shifts)



@pytest.mark.parametrize("same_person", [False, True])
def test_number_taken_by_place_refuses_its_owner_in_the_other_camera_only_once_it_is_checked(tmp_path, same_person):
    import json
    import numpy as np
    log = tmp_path / "events.jsonl"
    live = _legacy_service(tmp_path, event_log_path=str(log))
    see, encoder, store = live.see, live.encoder, live.store
    live.scene["image"] = np.zeros((540, 960, 3), np.uint8)
    # Camera A's right half and camera B's left half are never one person.
    live.scene["boxes"] = {"CAM_A": (500, 250, 700, 537), "CAM_B": (100, 250, 300, 537)}
    unverified, observe = [], live.service._gallery.observe
    live.service._gallery.observe = lambda *args, **options: (
        unverified.extend(options["unverified"]), observe(*args, **options))[1]
    try:
        gid = _numbered_and_enrolled(live)["global_id"]
        # The person is hidden. A new local track then stands in the place and takes the number.
        for at in (1003., 1004., 1005.):
            assert see("CAM_A", at, None) is None
        placed = see("CAM_A", 1005.5, 7)
        assert (placed["global_id"], placed["recovery_basis"]) == (gid, "position")
        assert see("CAM_A", 1006., 7)["global_id"] == gid
        if same_person:
            # Its clean cohort looks like the owner: the number is proven here.
            encoder.mail.append(("CAM_A", placed["segment"], 1006., live.views(3), 1005.6))
            assert see("CAM_A", 1006.1, 7)["global_id"] == gid
        # Somebody who looks like the owner enters camera B before the limit.
        arrived = see("CAM_B", 1006.2, 2)
        assert arrived["global_id"] is None and see("CAM_A", 1006.5, 7)["global_id"] == gid
        assert see("CAM_B", 1006.7, 2)["global_id"] is None
        encoder.mail.append(("CAM_B", arrived["segment"], 1006.7, live.views(3), 1006.3))
        assert see("CAM_A", 1006.9, 7)["global_id"] == gid
        matched = see("CAM_B", 1007., 2)
        if same_person:
            assert matched["global_id"] is None
        else:
            # The number in camera A was never checked. It cannot keep the owner out.
            assert (matched["global_id"], matched["recovery_basis"], matched["recovery_scope"]) == (
                gid, "differ", "cross_camera")
            # The cohort of the track in camera A then shows somebody else, and it gives the number up.
            encoder.mail.append(("CAM_A", placed["segment"], 1006.9, live.views(5), 1006.3))
            assert see("CAM_A", 1007.1, 7)["global_id"] == gid
            assert see("CAM_A", 1007.2, 7)["global_id"] is None
            assert see("CAM_B", 1007.3, 2)["global_id"] == gid
        assert set(store.records()) == {gid}
        # The matcher was told once, in the frame of the binding, that the number was unchecked.
        assert unverified == [placed["segment"]]
    finally:
        live.service.stop()
        live.catalogue.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    refused = [(event["camera"], event["id"], event["other_camera"]) for event in events if event["event"] == "refused"]
    assert refused == ([("CAM_B", gid, "CAM_A")] if same_person else [])
    doubts = [(event["camera"], event["kept"]) for event in events if event["event"] == "check" and event["kind"] == "doubt"]
    assert doubts == [("CAM_A", same_person)]


@pytest.mark.parametrize("steady", [True, False])
def test_person_who_keeps_matching_two_unlike_records_gets_the_earlier_number_after_six_seconds(tmp_path, steady):
    import json
    log = tmp_path / "events.jsonl"
    live = _legacy_service(tmp_path, event_log_path=str(log))
    see, encoder, store, gallery = live.see, live.encoder, live.store, live.service._gallery

    def views(similarity, share=None):
        result = live.views(3)
        result[:, 3], result[:, 4] = similarity, (1 - similarity ** 2) ** .5 if share is None else share
        if share is not None:
            result[:, 5] = (1 - similarity ** 2 - share ** 2) ** .5
        return result

    try:
        gid = _numbered_and_enrolled(live)["global_id"]
        # The same person was enrolled a second time from a very different view: the records are 0.8 alike.
        twin = store.create_track_identity("CAM_C", 999., (1, 1, 4, 8), "seed")
        gallery.restore([(twin, "CAM_A", 1001., views(.8))], 0.)
        assert see("CAM_A", 1003., None) is None
        # The person enters camera B. Every clean cohort matches both records, 0.95 each.
        segment = see("CAM_B", 1003.1, 2)["segment"]

        def cohort(at, *look):
            assert see("CAM_B", at, 2)["segment"] == segment
            encoder.mail.append(("CAM_B", segment, at, views(*look or (.9487,)), at - .4))

        cohort(1003.6)
        for at in (1004.1, 1004.6):
            assert see("CAM_B", at, 2)["global_id"] is None
        # No match before the limit: a new number, as always.
        waiting = see("CAM_B", 1005.2, 2)["global_id"]
        assert waiting not in (None, gid, twin)
        # One cohort in between resembles the second record less, 0.84: the six seconds start again.
        cohort(1006.6, *(() if steady else (.9, .2)))
        for at in (1006.7, 1007.5, 1008.5, 1009.5):
            assert see("CAM_B", at, 2)["global_id"] == waiting
        cohort(1009.7)
        # The cohort is read on one frame, and the next frame carries the earlier number.
        assert see("CAM_B", 1009.8, 2)["global_id"] == waiting and gallery.enrolled(twin) != steady
        assert see("CAM_B", 1009.9, 2)["global_id"] == (gid if steady else waiting)
        if not steady:
            for at in (1010.5, 1011.5, 1012.5, 1013.5, 1014.5, 1015.5):
                assert see("CAM_B", at, 2)["global_id"] == waiting
            cohort(1015.8)
            assert see("CAM_B", 1015.9, 2)["global_id"] == waiting and not gallery.enrolled(twin)
            assert see("CAM_B", 1016., 2)["global_id"] == gid
        assert see("CAM_B", 1016.5 if not steady else 1010.5, 2)["global_id"] == gid
        assert waiting not in store.records()
    finally:
        live.service.stop()
        live.catalogue.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    joined, = [event for event in events if event["event"] == "check" and event["kind"] == "joined"]
    assert (joined["id"], joined["was"], joined["alike"], joined["cohort"], joined["seconds"]) == (
        gid, twin, pytest.approx(.8, abs=1e-3), pytest.approx(.949, abs=1e-3), 6.1)
    assert [(event["id"], event["previous"]) for event in events if event["event"] == "renumbered"] == [(gid, waiting)]


def test_two_records_of_one_person_are_joined_and_the_person_keeps_the_earlier_number(tmp_path):
    import json
    log = tmp_path / "events.jsonl"
    live = _legacy_service(tmp_path, event_log_path=str(log))
    see, encoder, store, gallery = live.see, live.encoder, live.store, live.service._gallery
    assert live.settings["duplicate_min_similarity"] == .85
    forgotten, forget = [], live.service._policy.forget
    live.service._policy.forget = lambda gids: (forgotten.append(set(gids)), forget(gids))[1]

    def views(similarity):
        result = live.views(3)
        result[:, 3], result[:, 4] = similarity, (1 - similarity ** 2) ** .5
        return result

    try:
        gid = _numbered_and_enrolled(live)["global_id"]
        # The same person was enrolled a second time from a slightly different view.
        twin = store.create_track_identity("CAM_C", 999., (1, 1, 4, 8), "seed")
        gallery.restore([(twin, "CAM_A", 1001., views(.9))], 0.)
        assert gallery.enrolled(twin) and see("CAM_A", 1003., None) is None
        # The person enters camera B. The clean cohort matches both records equally.
        arrived = see("CAM_B", 1003.1, 2)
        assert arrived["global_id"] is None and see("CAM_B", 1003.6, 2)["global_id"] is None
        encoder.mail.append(("CAM_B", arrived["segment"], 1003.6, views(.9747), 1003.2))
        matched = see("CAM_B", 1003.7, 2)
        assert (matched["global_id"], matched["recovery_basis"], matched["recovery_scope"]) == (
            gid, "differ", "cross_camera")
        assert gallery.enrolled(gid) and not gallery.enrolled(twin) and forgotten == [{twin}]
        # The catalogue counts the later number's sightings as the earlier person's.
        assert (gid, "CAM_C") in store.recent_track_locations(0.)
        assert see("CAM_B", 1004.2, 2)["global_id"] == gid
    finally:
        live.service.stop()
        live.catalogue.close()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    joined, = [event for event in events if event["event"] == "check" and event["kind"] == "joined"]
    assert (joined["camera"], joined["id"], joined["was"], joined["alike"]) == ("CAM_B", gid, twin, pytest.approx(.9, abs=1e-3))
    assert [event["id"] for event in events if event["event"] == "numbered" and event["camera"] == "CAM_B"] == [gid]
    # With the setting removed the two records stay and the person is not matched before the limit.
    live = _legacy_service(tmp_path / "off", duplicate_min_similarity=None)
    try:
        gid = _numbered_and_enrolled(live)["global_id"]
        twin = live.store.create_track_identity("CAM_C", 999., (1, 1, 4, 8), "seed")
        live.service._gallery.restore([(twin, "CAM_A", 1001., views(.9))], 0.)
        arrived = live.see("CAM_B", 1003.1, 2)
        live.see("CAM_B", 1003.6, 2)
        live.encoder.mail.append(("CAM_B", arrived["segment"], 1003.6, views(.9747), 1003.2))
        assert live.see("CAM_B", 1003.7, 2)["global_id"] is None and live.service._gallery.enrolled(twin)
    finally:
        live.service.stop()
        live.catalogue.close()
