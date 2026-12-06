from types import SimpleNamespace

import numpy as np
import pytest

from src.live.handoff_match import HandoffGallery


def profile(axis, count=3):
    rows = np.zeros((count, 1024), np.float32)
    rows[:, axis] = 1.
    return rows


def labels(*entries):
    return {raw: dict(global_id=gid, segment=segment) for raw, segment, gid in entries}


def propose(g, now, targets):
    detections = [SimpleNamespace(cls="person", conf=.97, track_id=raw,
                                  box=(raw*100, 5, raw*100+50, 140)) for raw in targets]
    return g.callback("B", now, detections, targets, lambda: now)


def gallery(overlap=True, **settings):
    return HandoffGallery(["A","B"], {"recovery_seconds":2, **settings, "association":{
        "camera_relationships":{"A":{"B":"overlapping" if overlap else "non_overlapping"}}}})


def test_ambiguous_donors_or_competing_destination_rows_remain_pending():
    g=gallery()
    a=labels((1,"a","P010"),(2,"b","P011"))
    b=labels((4,"c",None))
    g.observe("A", 10., a)
    g.observe("B", 10.1, b)
    g.collect([("A","a",10.,profile(0)),("A","b",10.,profile(0)),("B","c",10.1,profile(0))])
    assert propose(g,10.2,b)("B","c",10.1,10.2,set()) is False
    g.forget({"P011"})
    b=labels((4,"c",None),(5,"d",None))
    g.observe("B",10.3,b)
    g.collect([("B","d",10.3,profile(0))])
    decisions=propose(g,10.4,b)
    assert all(decisions("B",k,10.1,10.4,set()) is False for k in ("c","d"))


def test_nonoverlap_ownership_deadline_travel_and_stale_packets():
    g=gallery(False)
    b=labels((2,"b",None))
    g.observe("A",10.,labels((1,"a","P123")))
    g.observe("B",10.5,b)
    g.collect([("A","a",10.,profile(0)), ("B","b",10.5,profile(0))])
    assert propose(g,10.7,b)("B","b",10.5,10.7,set()) is False
    g.observe("A",10.8,{})
    accept=propose(g,10.9,b)
    assert accept("B","b",10.5,10.9,set())=="P123"
    assert accept("B","b",10.5,10.9,{"P123"}) is False
    assert propose(g,12.5,b)("B","b",10.5,12.5,set()) is None
    g.prune(920)
    g.collect([("A","a",10.,profile(0))])
    assert not g.entries


def test_retry_requires_three_coherent_supporters_including_newest():
    g=gallery()
    b=labels((2,"b",None))
    g.observe("A",5.,labels((1,"a","P123")))
    g.observe("B",5.1,b)
    mixed=profile(0); mixed[1]=profile(1)[0]
    g.collect([("A","a",5.,profile(0)),("B","b",5.1,mixed)])
    assert propose(g,5.2,b)("B","b",5.1,5.2,set()) is False
    g.observe("B",5.5,b)
    g.collect([("B","b",5.5,np.vstack([mixed,profile(0)[0]]))])
    assert propose(g,5.6,b)("B","b",5.1,5.6,set())=="P123"
    g.observe("B",6.,b)
    g.collect([("B","b",6.,np.vstack([mixed, profile(0)[0],profile(1)[0]]))])
    assert propose(g,6.1,b)("B","b",5.1,6.1,set()) is False


@pytest.mark.parametrize("interruption", ["low_confidence", "overlap"])
def test_pending_match_requires_all_captures_after_interruption(interruption):
    g = gallery()
    dest = labels((2, "b", None))
    g.observe("A", 10., labels((1, "a", "P123")))
    g.observe("B", 10.1, dest)
    g.collect([("A", "a", 10., profile(0)), ("B", "b", 10.1, profile(0))])
    person = SimpleNamespace(cls="person", track_id=2, conf=.95, box=(10, 5, 60, 140))
    detections = [person]
    if interruption == "overlap":
        detections.append(SimpleNamespace(cls="person", track_id=3, conf=.95, box=(15, 5, 65, 140)))
    else:
        person.conf = .1
    g.observe("B", 10.4, dest, detections=detections)
    assert propose(g, 10.5, dest)("B", "b", 10.1, 10.5, set()) is False
    g.observe("B", 11.1, dest)
    # The packet arrives after the interruption. Only its latest view is fresh.
    g.collect([("B", "b", 11.1, profile(0), 10.3)])
    assert propose(g, 11.2, dest)("B", "b", 10.1, 11.2, set()) is False
    # A packet with unverified provenance cannot restore a broken cohort.
    g.collect([("B", "b", 11.1, profile(0))])
    assert propose(g, 11.2, dest)("B", "b", 10.1, 11.2, set()) is False
    g.collect([("B", "b", 11.1, profile(0), 10.5)])
    assert propose(g, 11.2, dest)("B", "b", 10.1, 11.2, set()) == "P123"


def test_concurrent_people_in_same_view_cannot_merge_after_one_leaves():
    g = gallery()
    first = labels((1, "older", "P010"), (2, "younger", None))
    g.observe("B", 20., first)
    g.collect([("B", "older", 20., profile(0)), ("B", "younger", 20., profile(0))])
    next_rows = labels((2, "younger", "P011"))
    next_rows[2]["retry_appearance"] = True
    g.observe("B", 23., next_rows)
    g.collect([("B", "younger", 23., profile(0), 22.)])
    assert propose(g, 23.1, next_rows)("B", "younger", 20., 23.1, {"P011"}) is False


def test_missing_and_ambiguous_evidence_cannot_relabel_a_timeout_number():
    g = gallery()
    g.observe("A", 10., labels((1, "a", "P001"), (2, "b", "P002")))
    g.collect([("A", "a", 10., profile(0)), ("A", "b", 10., profile(0))])
    current = labels((5, "fallback", "P003"))
    current[5]["retry_appearance"] = True
    g.observe("B", 13., current)
    assert not propose(g, 13.1, current)("B", "fallback", 10., 13.1, {"P003"})
    g.collect([("B", "fallback", 13., profile(0))])
    assert not propose(g, 13.1, current)("B", "fallback", 10., 13.1, {"P003"})


def test_late_recovery_with_variable_views_needs_a_strong_centroid_and_six_supported_directions():
    source = profile(0)
    dest = labels((5, "fallback", "P003"))
    dest[5]["retry_appearance"] = True

    def recover(views):
        g = gallery()
        g.observe("A", 10., labels((1, "prior", "P001"), (2, "negative", "P002")))
        g.collect([("A", "prior", 10., source), ("A", "negative", 10., profile(5))])
        g.observe("B", 13., dest)
        g.collect([("B", "fallback", 13., views)])
        return propose(g, 13.1, dest)("B", "fallback", 10., 13.1, {"P003"})

    views = source.copy()
    angles = np.deg2rad([18, 25, 33])
    views[:, 0], views[:, 1] = np.cos(angles), np.sin(angles)
    # All six support .82. Five support .88; the newest view is weaker.
    assert recover(views) == "P001"
    views[-1, :2] = [.81, np.sqrt(1 - .81**2)]
    assert not recover(views)

    # A tightly coherent cohort with a strong centroid can still have only
    # three strong directional votes (all from the source side).
    views[:, 0], views[:, 1] = .875, .43
    radius = np.sqrt(1 - .875**2 - .43**2)
    angles = np.deg2rad([0, 120, 240])
    views[:, 2], views[:, 3] = radius*np.cos(angles), radius*np.sin(angles)
    assert (views @ views.T).min() > .82 and views.mean(axis=0)[0] / np.linalg.norm(views.mean(axis=0)) > .88
    assert not recover(views)


def restart_fixture(*, anchor=.92, lookalike=.925, last=88., prior_box=(400, 5, 450, 140),
                    rival_location=None, late=False, **settings):
    def rotated(score):
        v = profile(0)
        v[:, 0], v[:, 1] = score, np.sqrt(1 - score**2)
        return v

    g = gallery(**settings)
    g.restore([("P010", "B", 60., rotated(anchor)), ("P011", "A", 58., rotated(lookalike))], 0.)
    locations = {("P010", "B"): (last, prior_box)}
    if rival_location:
        locations[("P011", "B")] = rival_location
    g.on_restore_locations(locations)
    row = labels((4, "return", "P020" if late else None))
    if late:
        row[4]["retry_appearance"] = True
    g.observe("B", 100., row)
    g.collect([("B", "return", 100., profile(0))])
    return g, row


@pytest.mark.parametrize("late", [False, True])
def test_restart_position_and_fresh_verified_appearance_resolve_a_stale_gallery_tie(late):
    g, row = restart_fixture(late=late)
    resolve = propose(g, 100.1, row)
    assert resolve("B", "return", 100., 100.1, set()) == "P010"
    assert resolve("B", "return", 100., 100.1, {"P010"}) is False


@pytest.mark.parametrize("options", [
    {"last": 40.}, {"last": 101.}, {"prior_box": (370, 5, 420, 140)},
    {"anchor": .87, "lookalike": .87}, {"lookalike": .95},
    {"rival_location": (90., (400, 5, 450, 140))},
    {"rival_location": (90., (100, 5, 150, 140))},
])
def test_restart_hint_does_not_displace_a_genuinely_competing_person(options):
    g, row = restart_fixture(**options)
    assert propose(g, 100.1, row)("B", "return", 100., 100.1, set()) is False


@pytest.mark.parametrize("window, result", [(30., False), (60., "P010")])
def test_32_second_restart_uses_configured_window(window, result):
    g, row = restart_fixture(last=68.15, restart_recovery_seconds=window)
    assert propose(g, 100.1, row)("B", "return", 100., 100.1, set()) == result


def test_restart_position_previously_occupied_by_a_different_track_blocks_hint():
    g, row = restart_fixture()
    other = labels((9, "stranger", "P088"))
    person = SimpleNamespace(track_id=9, cls="person", conf=.98, box=(400, 5, 450, 140))
    g.observe("B", 98., other, [person])
    assert propose(g, 100.1, row)("B", "return", 100., 100.1, set()) is False


def test_restart_hint_cannot_steal_a_recently_claimed_number_or_win_a_destination_tie():
    g, row = restart_fixture()
    g.observe("A", 98., labels((8, "owner", "P010")))
    assert propose(g, 100.1, row)("B", "return", 100., 100.1, set()) is False
    g, row = restart_fixture()
    row.update(labels((5, "rival", None)))
    g.observe("B", 100.05, row)
    g.collect([("B", "rival", 100.05, profile(0))])
    resolve = propose(g, 100.1, row)
    assert all(resolve("B", seg, 100., 100.1, set()) is False for seg in ("rival", "return"))


def test_late_donor_rechecks_existing_destination_after_initial_number_deadline(tmp_path):
    from src.live.identity_store import IdentityStore
    from src.live.track_service import TrackCatalogue, TrackIdentityService

    now = [1000.1]
    clock = lambda: now[0]
    store = IdentityStore(tmp_path / "delayed.sqlite", "delay-fixture", clock=clock)
    catalogue = TrackCatalogue(store, "grace", lambda _: None, wall_clock=clock)

    class Encoder:
        def __init__(self):
            self.mail = []

        def drain(self):
            result, self.mail = self.mail, []
            return result

        def submit(self, *args):
            pass

        def stop(self, timeout=None):
            return True

    encoder = Encoder()
    app = TrackIdentityService(catalogue, ["A", "B"], clock=clock, encoder=encoder, settings={
        "handoff_differ": True, "recovery_seconds": 2., "validation_ttl_seconds": 8.,
        "association": {"camera_relationships": {"A": {"B": "overlapping"}}},
    })

    def see(cam, tick):
        stamp = 1000. + tick / 10
        now[0] = stamp + .10
        frame = SimpleNamespace(generation="delay", connection_id=1, captured_at=stamp, image=None)
        person = SimpleNamespace(cls="person", track_id=1, conf=.95, box=(20, 10, 70, 140))
        return app.submit(cam, frame, [person])[1]

    try:
        source = see("A", 0)
        dest = see("B", 5)
        assert source["global_id"] and dest["global_id"] is None
        see("A", 7)
        for tick in range(8, 27):
            fallback = see("B", tick)
        assert fallback.get("retry_appearance") and fallback["global_id"] != source["global_id"]
        encoder.mail.append(("B", dest["segment"], 1001.5, profile(0), 1000.8))
        for tick in range(27, 40):
            assert see("B", tick)["global_id"] == fallback["global_id"]
        # The destination packet is unchanged and 2.5s old, but the earlier
        # source finally supplies its verified appearance.
        encoder.mail.append(("A", source["segment"], 1000.7, profile(0), 1000.0))
        recovered = see("B", 40)
        assert (recovered["global_id"], recovered["recovery_scope"]) == (source["global_id"], "cross_camera")
    finally:
        app.stop()
        catalogue.close()


def _angular_views(*degrees):
    rows = profile(0)
    angles = np.deg2rad(degrees)
    rows[:, 0], rows[:, 1] = np.cos(angles), np.sin(angles)
    return rows


def _family_trial(rival, *, restore_refresh=False, competing=False, occupied=(), linked=True):
    g = gallery()
    # Separate raw-owner banks grouped under the same canonical GID in one
    # store restore. Two successive refreshes of one row are not independent.
    first = ("P001", "A", 5., _angular_views(24, 24, 24))
    second = ("P001" if linked else "P004", "A", 6., _angular_views(26, 26, 26))
    other = ("P002", "A", 7., rival)
    if restore_refresh:
        g.restore([first], 0.)
        g.restore([second, other], 0.)
    else:
        g.restore([first, second, other], 0.)
    dest = labels((5, "b1", "P010"))
    if competing:
        dest.update(labels((6, "b2", "P011")))
    for item in dest.values():
        item["retry_appearance"] = True
    g.observe("B", 10., dest)
    g.collect([("B", item["segment"], 10., profile(0)) for item in dest.values()])
    proposals = propose(g, 10.1, dest)
    return [proposals("B", item["segment"], 10., 10.1, set(occupied)) for item in dest.values()]


def test_corroborating_independent_donors_can_distinguish_an_unsupported_appearance_rival():
    rival = _angular_views(20, 32, 42)
    assert _family_trial(rival) == ["P001"]
    assert _family_trial(rival, restore_refresh=True) == [False]
    assert _family_trial(rival, linked=False) == [False]
    assert _family_trial(rival, occupied={"P001"}) == [False]
    assert all(not candidate for candidate in _family_trial(rival, competing=True))


def test_close_centroid_or_ordinary_crop_support_from_another_family_veto_corroboration():
    assert _family_trial(_angular_views(16, 22, 40)) == [False]
    assert _family_trial(_angular_views(30, 30, 30)) == [False]


def test_family_corroboration_requires_two_temporally_admissible_witnesses():
    g = HandoffGallery(["A", "B", "C"], {"recovery_seconds": 2})
    g.restore([("P001", "A", 5., _angular_views(24, 24, 24)),
               ("P001", "C", 10.1, _angular_views(26, 26, 26)),
               ("P002", "A", 7., _angular_views(20, 32, 42))], 0.)
    dest = labels((5, "arriving", "P010"))
    dest[5]["retry_appearance"] = True
    g.observe("B", 10., dest)
    g.collect([("B", "arriving", 10., profile(0))])
    assert not propose(g, 10.2, dest)("B", "arriving", 10., 10.2, set())


def test_corroboration_counts_an_indistinguishable_visible_outsider_as_a_veto():
    g = gallery()
    g.restore([("P001", "A", 5., _angular_views(24, 24, 24)),
               ("P001", "A", 6., _angular_views(26, 26, 26)),
               ("P002", "A", 7., _angular_views(20, 32, 42))], 0.)
    dest = labels((5, "arriving", "P010"), (6, "visible", "P012"))
    dest[5]["retry_appearance"] = True
    g.observe("B", 10., dest)
    g.collect([("B", "arriving", 10., profile(0)), ("B", "visible", 10., _angular_views(16, 22, 40))])
    assert propose(g, 10.1, dest)("B", "arriving", 10., 10.1, set()) is False
