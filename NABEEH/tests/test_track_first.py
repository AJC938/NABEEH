import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.live.overlap_map import OverlapMap, SharedStrip
from src.live.track_first import LocalDifferMatch, TrackFirstPolicy


def person(n, x=10, *, conf=.8):
    return SimpleNamespace(cls="person", track_id=n, conf=conf, box=(x, 10, x+30, 80))


class Feed:
    def __init__(self):
        self.policy = TrackFirstPolicy()
        self.saved = []
        self.size = None
        self.lookup = None

    def allocate(self, camera, segment, box, timestamp):
        gid = f"P{len(self.saved)+1:03}"
        self.saved.append((gid, camera, segment, timestamp))
        return gid

    def show(self, t, *people, camera="A", generation=1, image=None):
        return self.policy.update(camera, generation, t, people, allocate=self.allocate, image=image,
                                  frame_size=self.size, handoff=self.lookup)


def test_every_observed_track_keeps_its_id_with_low_confidence_and_occlusion():
    feed = Feed()
    first = feed.show(1., person(8, conf=.2), person(1, 14))
    assert len(first) == 2
    assert first[1]["global_id"] != first[8]["global_id"]
    assert all(label["state"] == "TRACK_ASSIGNED" for label in first.values())
    again = feed.show(1.2, person(1, 14, conf=.2), person(8))
    assert {r: v["global_id"] for r, v in first.items()} == {r: v["global_id"] for r, v in again.items()}
    assert feed.show(1.3) == {}


def test_fragment_recovers_only_inside_half_second():
    for at, expected in ((10.49, "P001"), (10.5, "P002"), (11., "P002")):
        f = Feed()
        first = f.show(10., person(1))[1]
        assert not f.show(10.1)
        result = f.show(at, person(5, 12))[5]
        assert result["global_id"] == expected
        assert result["segment"] != first["segment"]
        if at < 10.5:
            assert result["state"] == "TRACK_RECOVERED"


def test_ambiguous_or_interrupted_fragments_cannot_extend_deadline():
    f = Feed()
    first = f.show(2., person(1), person(2, 15))
    assert f.show(2.1, person(3, 13))[3]["state"] == "RECOVERING"
    assert f.show(2.3, person(4, 13))[4]["state"] == "RECOVERING"
    gid = f.show(2.5, person(4, 13))[4]["global_id"]
    assert gid == "P003"
    assert all(v["global_id"] != gid for v in first.values())
    assert f.show(2.55, person(4, 13))[4]["global_id"] == gid


def test_split_cannot_give_two_people_one_id_and_order_is_irrelevant():
    for order in ((4, 9), (9, 4)):
        f = Feed()
        f.show(1., person(0))
        people = [person(n, 8 if n == 4 else 13) for n in order]
        assert all(v["state"] == "RECOVERING" for v in f.show(1.2, *people).values())
        labels = f.show(1.51, *people)
        assert labels[4]["global_id"] == "P002"
        assert labels[9]["global_id"] == "P003"


def test_clear_color_contradiction_vetoes_close_geometric_match():
    f = Feed()
    image = np.zeros((90, 70, 3), np.uint8)
    first = f.show(1., person(1), image=image)
    image[:] = 255
    second = f.show(1.2, person(2), image=image)
    assert first[1]["global_id"] != second[2]["global_id"]


def test_camera_context_stale_frames_reset_and_expiry_cannot_reassign_an_id():
    f = Feed()
    original = f.show(1., person(1))[1]
    assert f.show(1., person(1), camera="B")[1]["global_id"] == "P002"
    assert f.show(1.2, person(1), generation=2)[1]["global_id"] == "P003"
    assert f.show(1.1, person(1)) == {}
    assert f.show(1.3, person(1), generation=2)[1]["global_id"] == "P003"
    f.policy.forget(["P003"])
    assert f.show(1.4, person(1), generation=2)[1]["global_id"] == "P004"
    f.show(2., camera="B")
    f.policy.forget(["P002"])
    assert f.show(2.1, person(2), camera="B")[2]["global_id"] == "P005"
    f.policy.reset("A")
    assert f.show(2.2, person(1), generation=2)[1]["global_id"] == "P006"
    assert original["segment"] != f.show(2.3, person(1), generation=2)[1]["segment"]


def test_failed_allocation_can_be_retried_without_changing_existing_numbers():
    f = Feed()
    def fail_second(camera, segment, bbox, stamp):
        if f.saved:
            raise OSError("unavailable")
        return f.allocate(camera, segment, bbox, stamp)
    try:
        f.policy.update("A", 1, .1, [person(1), person(2, 90)], allocate=fail_second)
    except OSError:
        pass
    else:
        raise AssertionError("Allocation error must propagate")
    result = f.show(.1, person(1), person(2, 90))
    assert [result[n]["global_id"] for n in (1, 2)] == ["P001", "P002"]
    assert len(f.saved) == 2


def test_paused_stream_cannot_reclaim_even_the_same_raw_id_after_half_second():
    f = Feed()
    assert f.show(1., person(4))[4]["global_id"] == "P001"
    assert f.show(1.49, person(4))[4]["global_id"] == "P001"
    assert f.show(1.99, person(4))[4]["global_id"] == "P002"
    assert f.show(3602., person(4))[4]["global_id"] == "P003"


def test_forget_removes_previously_visible_id_from_live_recovery_window():
    f = Feed()
    f.show(1., person(1))
    f.show(1.1)
    f.policy.forget(["P001"])
    assert f.show(1.2, person(2))[2]["global_id"] == "P002"


def handoff_frame(f, stamp, *people, lookup, context=1):
    return f.policy.update("B", context, stamp, people, allocate=f.allocate, handoff=lookup)


def test_two_second_handoff_uses_original_arrival_and_never_relabels_an_owner():
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    calls = []
    def match(cam, segment, start, stamp, excluded):
        calls.append((cam, segment, start, stamp, excluded))
        return False if stamp < 2.99 else "P321"
    assert handoff_frame(f, 1., person(6), lookup=match)[6]["state"] == "RECOVERING"
    accepted = handoff_frame(f, 2.99, person(6), lookup=match)[6]
    assert accepted["global_id"] == "P321" and accepted["state"] == "TRACK_RECOVERED"
    assert accepted["recovery_basis"] == "differ"
    held = handoff_frame(f, 3.1, person(6, conf=.2), lookup=match)[6]
    assert held["global_id"] == "P321" and held["recovery_basis"] == "differ"
    assert [(cam, start, stamp, excluded) for cam, _, start, stamp, excluded in calls] == [
        ("B", 1., 1., frozenset()), ("B", 1., 2.99, frozenset())]
    assert calls[0][1] == calls[1][1] == accepted["segment"]


def test_two_second_deadline_ignores_result_exactly_at_cutoff_with_or_without_intermediate_frames():
    for intermediate in (False, True):
        f = Feed()
        f.policy = TrackFirstPolicy(recovery_seconds=2)
        calls = []
        def match(cam, segment, start, stamp, excluded):
            calls.append(stamp)
            return False if stamp < 3 else "P321"
        assert handoff_frame(f, 1., person(5), lookup=match)[5]["state"] == "RECOVERING"
        if intermediate:
            assert handoff_frame(f, 2., person(5), lookup=match)[5]["state"] == "RECOVERING"
        assert handoff_frame(f, 3., person(5), lookup=match)[5]["global_id"] == "P001"
        assert handoff_frame(f, 3.5, person(5), lookup=match)[5]["global_id"] == "P001"
        assert max(calls) < 3


def test_handoff_cannot_steal_a_local_recovery_or_share_a_gid_in_one_camera():
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    first = handoff_frame(f, 1., person(9), lookup=lambda *_: None)[9]
    assert first["global_id"] == "P001"
    seen = []
    def conflicting(cam, segment, start, stamp, excluded):
        seen.append(excluded)
        return "P001"
    # Raw 20 recovers the lost track locally. Raw 2 sorts earlier, but cannot
    # claim its GID from an asynchronous cross-camera result.
    out = handoff_frame(f, 1.2, person(2, 200), person(20, 11), lookup=conflicting)
    assert seen == [frozenset({"P001"})]
    assert out[20]["global_id"] == "P001" and out[2]["state"] == "RECOVERING"
    assert out[20]["recovery_basis"] == "tracker" and out[20]["recovery_scope"] == "same_camera"
    assert "recovery_basis" not in out[2]
    out = handoff_frame(f, 2., person(2, 200), person(20, 11), lookup=lambda *_: "P300")
    assert out[2]["global_id"] == "P300"


def test_second_handoff_claimant_sees_first_grant_from_same_frame():
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    offers = []
    def same_offer(cam, segment, start, stamp, excluded):
        offers.append(excluded)
        return "P300"
    out = handoff_frame(f, 1., person(2, 200), person(1), lookup=same_offer)
    assert offers == [frozenset(), frozenset({"P300"})]
    assert out[1]["global_id"] == "P300" and out[2]["state"] == "RECOVERING"


def test_new_session_cannot_consume_result_for_previous_segment_and_local_wait_never_extends():
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    offers = {}
    def lookup(cam, segment, start, stamp, excluded):
        return offers.get(segment, False)
    old = handoff_frame(f, 1., person(4), lookup=lookup)[4]
    offers[old["segment"]] = "P300"
    new = handoff_frame(f, 1.1, person(4), lookup=lookup, context=2)[4]
    assert new["segment"] != old["segment"] and new["state"] == "RECOVERING"

    f.policy.reset()
    handoff_frame(f, 2., person(1), person(2, 13), lookup=lambda *_: None)
    assert handoff_frame(f, 2.3, person(4, 12), lookup=lookup)[4]["state"] == "RECOVERING"
    assert handoff_frame(f, 3.7, person(5, 12), lookup=lookup)[5]["state"] == "RECOVERING"
    assert handoff_frame(f, 4., person(5, 12), lookup=lookup)[5]["state"] == "RECOVERING"
    assert handoff_frame(f, 4.3, person(5, 12), lookup=lookup)[5]["global_id"] == "P003"


def test_churning_unassigned_fragments_inherit_only_the_original_local_deadline():
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    late_results = {}
    calls = []
    def lookup(cam, segment, start, stamp, excluded):
        calls.append((segment, start, stamp))
        return late_results.get(segment, False)
    first = handoff_frame(f, 1., person(4), lookup=lookup)[4]
    late_results[first["segment"]] = "P300"
    assert not handoff_frame(f, 1.3, lookup=lookup)
    mid = handoff_frame(f, 1.5, person(7, 12), lookup=lookup)[7]
    late_results[mid["segment"]] = "P301"
    near = handoff_frame(f, 2.8, person(8, 14), lookup=lookup)[8]
    assert first["segment"] != mid["segment"] != near["segment"]
    assert mid["state"] == near["state"] == "RECOVERING"
    assert [(start, stamp) for _, start, stamp in calls] == [(1., 1.), (1.5, 1.5), (2.8, 2.8)]
    result = handoff_frame(f, 3., person(10, 13), lookup=lookup)[10]
    assert result["global_id"] == "P001" and result["state"] == "TRACK_ASSIGNED"
    assert len(calls) == 3  # even the last replacement cannot renew the 2-second budget


def test_pending_deadline_cannot_cross_cameras_context_or_distant_boxes():
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    pending = lambda *_: False
    f.policy.update("A", 1, 1., [person(1)], allocate=f.allocate, handoff=pending)
    f.policy.update("A", 1, 1.9, [], allocate=f.allocate, handoff=pending)
    assert handoff_frame(f, 2., person(2), lookup=pending)[2]["state"] == "RECOVERING"
    assert handoff_frame(f, 3.1, person(2), lookup=pending)[2]["state"] == "RECOVERING"
    # An independent, distant arrival on A gets its own window despite the recent loss.
    for at in (2., 3.1):
        result = f.policy.update("A", 1, at, [person(3, 200)], allocate=f.allocate, handoff=pending)
        assert result[3]["state"] == "RECOVERING"
    # A new connection cannot inherit the timer of an older one.
    assert handoff_frame(f, 3.4, person(8), context=2, lookup=pending)[8]["state"] == "RECOVERING"
    assert handoff_frame(f, 4.2, person(8), context=2, lookup=pending)[8]["state"] == "RECOVERING"


def test_recorded_occluded_raw_367_returns_to_its_number_even_with_a_neighbor_claim():
    # CAM_A frames 3817 and 3833: ByteTrack 367, gap .803s, IoU .980,
    # both confidences under .5 with overlapping geometry on both sides.
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_frames=100, raw_return_seconds=12.)
    def det(n, box, conf):
        return SimpleNamespace(cls="person", track_id=n, box=box, conf=conf)
    old = det(367, (178,271,219,327), .272)
    neighbor = det(400, (173,265,215,324), .85)
    comeback = det(367, (178.2,270.9,218.8,326.7), .370)
    gid = f.show(1., old, neighbor)[367]["global_id"]
    f.show(1.15, neighbor)
    new = f.show(1.803, comeback, neighbor, det(555,(178,270,219,326),.5))
    assert new[367]["global_id"] == gid and new[367]["state"] == "TRACK_RECOVERED"
    assert new[555]["global_id"] != gid


def test_raw_track_retention_uses_frames_and_seconds_without_extending_the_decision_timer():
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_frames=5, raw_return_seconds=8.)
    old = f.show(1., person(7, conf=.2))[7]["global_id"]
    for t in (2.,3.,4.,5.):
        f.show(t)
    assert f.show(6., person(7, conf=.3))[7]["global_id"] == old  # 5 tracker steps later
    for t in (6.1,6.2,6.3,6.4,6.5):
        f.show(t)
    assert f.show(6.6, person(7))[7]["global_id"] != old
    f.policy = TrackFirstPolicy(2., raw_return_frames=100, raw_return_seconds=4.)
    new = f.show(10., person(9))[9]["global_id"]
    for t in (11.,12.,13.):
        f.show(t)
    assert f.show(14., person(9))[9]["global_id"] != new


def test_changed_raw_requires_fresh_compatible_appearance_and_unique_motion():
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_frames=100, raw_return_seconds=12.)
    def moving(x, patterned=True):
        arr = np.zeros((90,120,3), np.uint8)
        if patterned:
            arr[25:43, x:x+30] = (50,115,170)
            arr[43:65, x:x+30] = (195,60,35)
        return arr
    source = f.show(1., person(3,15), image=moving(15))[3]
    f.show(1.1, person(3,20), image=moving(20))
    f.show(1.2, person(3,25,conf=.25), image=moving(25,False))
    f.show(1.3)
    # Last box and new box overlap by < .55. Earlier motion and the last
    # clean crop support this replacement despite the weak final detection.
    result = f.show(1.5, person(9,39), image=moving(39))[9]
    assert result["global_id"] == source["global_id"] and result["state"] == "TRACK_RECOVERED"

    f.policy.reset()
    blank=moving(15,False)
    first=f.show(2., person(1,15), image=blank)[1]
    assert f.show(2.1,person(7,15),image=blank)[7]["global_id"] is None
    assert f.show(4.2,person(7,15),image=blank)[7]["global_id"] != first["global_id"]


def test_last_clean_signature_vetoes_wrong_return_after_a_weak_last_detection():
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_frames=100, raw_return_seconds=12.)
    dark=np.zeros((90,120,3), np.uint8)
    light=np.full_like(dark,255)
    gid = f.show(1.,person(7),image=dark)[7]["global_id"]
    f.show(1.1,person(7,conf=.2),image=light)
    f.show(1.2)
    assert f.show(1.4,person(7),image=light)[7]["global_id"] != gid


def test_only_a_timed_out_pending_owner_may_reconcile_once_with_an_older_available_number():
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_frames=100, raw_return_seconds=12.)
    active = handoff_frame(f,1.,person(3,10),lookup=lambda *_:None)[3]
    assert f.show(1.,person(20),camera="A")[20]["global_id"] == "P002"
    for stamp in (1.2,2.,3.2):
        out=handoff_frame(f,stamp,person(3,10),person(8,100),lookup=lambda *_:False)
    fallback=out[8];gid=fallback["global_id"];key=fallback["segment"]
    assert gid == "P003" and fallback["retry_appearance"]
    assert not f.policy.confirm_appearance("B",key,gid,"P001")  # visible owner
    assert not f.policy.confirm_appearance("B",key,gid,"P004")  # newer
    assert not f.policy.confirm_appearance("B",key,"P002","P001")  # stale claim
    assert not f.policy.confirm_appearance("A",key,gid,"P002")
    assert f.policy.confirm_appearance("B",key,gid,LocalDifferMatch("P002"))
    out=handoff_frame(f,3.3,person(3,10),person(8,100),lookup=lambda *_:False)
    assert out[8]["global_id"] == "P002" and out[8]["recovery_basis"] == "differ"
    assert "Same-camera" in out[8]["reason"] and "retry_appearance" not in out[8]
    assert not f.policy.confirm_appearance("B",key,"P002","P001")
    assert "retry_appearance" not in active


def test_same_camera_differ_can_resolve_ambiguous_raw_replacements_before_deadline():
    f=Feed()
    f.policy=TrackFirstPolicy(2.,raw_return_frames=100,raw_return_seconds=12.)
    initial=handoff_frame(f,1.,person(1),person(2,13),lookup=lambda *_:None)
    assert handoff_frame(f,1.5,person(5,12),lookup=lambda *_:False)[5]["state"]=="RECOVERING"
    out=handoff_frame(f,2.9,person(5,12),lookup=lambda *_:LocalDifferMatch(initial[2]["global_id"]))
    assert out[5]["global_id"]==initial[2]["global_id"] and "Same-camera" in out[5]["reason"]


def test_matcher_wall_timeout_before_capture_deadline_preserves_real_late_recovery():
    from src.live.handoff_match import HandoffGallery
    f = Feed()
    f.policy = TrackFirstPolicy(recovery_seconds=2)
    # Allocate the older number to the donor. Only its stored profile remains.
    donor = f.show(2., person(3), camera="A")[3]["global_id"]
    views = np.zeros((3, 1024), np.float32)
    views[:, 0] = 1
    gallery = HandoffGallery(("A", "B"), {"recovery_seconds": 2.})
    gallery.restore([(donor, "A", 2., views)], 0.)
    detections = [person(1)]
    previous = {}
    def show(captured, wall):
        nonlocal previous
        lookup = gallery.callback("B", captured, detections, previous, lambda: wall)
        previous = f.policy.update("B", 1, captured, detections, allocate=f.allocate, handoff=lookup)
        gallery.observe("B", captured, previous, detections)
        return previous[1]
    assert show(10., 10.06)["state"] == "RECOVERING"
    assert show(11.8, 11.88)["state"] == "RECOVERING"
    fallback = show(11.97, 12.04)
    assert fallback["global_id"] == "P002" and fallback["retry_appearance"]
    # Fresh evidence for the very same destination segment arrives later.
    show(12.4, 12.46)
    segment = fallback["segment"]
    gallery.collect([("B", segment, 12.4, views, 11.8)])
    lookup = gallery.callback("B", 12.5, detections, previous, lambda: 12.56)
    candidate = lookup("B", segment, 10., 12.5, {"P002"})
    assert candidate == donor
    assert f.policy.confirm_appearance("B", segment, "P002", candidate)
    assert show(12.6, 12.67)["global_id"] == donor


def test_one_minute_waits_without_donors_and_keeps_its_allocation_after_a_fragment():
    f = Feed()
    f.policy = TrackFirstPolicy(60., raw_return_frames=100, raw_return_seconds=12., wait_for_deadline=True)
    image = np.zeros((90, 120, 3), np.uint8)
    image[42:72] = (30, 115, 210)
    offers = []

    def see(at, raw, candidate=None):
        def lookup(*args):
            offers.append(at)
            return candidate
        return f.policy.update("B", 1, at, [person(raw)], image=image, allocate=f.allocate, handoff=lookup)[raw]

    for t in (1., 11., 21., 31., 41., 51., 59.8):
        assert see(t, 1)["state"] == "RECOVERING"
    assert see(60.9, 2)["global_id"] is None  # local raw change inherits original deadline
    fallback = see(61., 2, "P044")
    assert fallback["global_id"] == "P001" and "retry_appearance" not in fallback
    assert see(61.1, 2, "P044")["global_id"] == "P001"
    assert max(offers) < 61. and len(f.saved) == 1
    # Identical clean colors and position cannot transfer a number to a newly
    # appearing raw ID. A fresh appearance match may recover the new P-number.
    assert see(61.2, 3)["global_id"] is None
    assert see(61.4, 3, LocalDifferMatch("P001"))["global_id"] == "P001"


def test_clear_match_can_finish_early_but_scoring_across_the_deadline_cannot_relabel():
    for finished, expected in [(60.99, "P044"), (61., "P001")]:
        f = Feed()
        f.policy = TrackFirstPolicy(60., raw_return_seconds=12., wait_for_deadline=True)
        wall = [1.]
        def see(t, result=None):
            wall[0] = t
            def resolver(*args):
                if result is not None:
                    wall[0] = finished
                return result
            rows = f.policy.update("A", 1, t, [person(4)], allocate=f.allocate,
                                   handoff=resolver, decision_clock=lambda: wall[0])
            return rows[4]
        for t in range(1, 61, 5):
            assert see(float(t))["global_id"] is None
        assert see(60.9, "P044")["global_id"] == expected
        assert see(62., "P099")["global_id"] == expected


def test_osnet_interruption_severs_only_its_exact_local_owner():
    f = Feed()
    f.policy = TrackFirstPolicy(60., raw_return_seconds=12., wait_for_deadline=True)
    detections = [person(4), person(8, 100)]
    def see(t, lookup):
        return f.policy.update("A", 1, t, detections, allocate=f.allocate, handoff=lookup)
    # Deliver credible existing P-numbers to both segments before the deadline.
    old = see(1., lambda c,s,*_: "P044" if s.endswith(":1") else "P055")
    assert (old[4]["global_id"], old[8]["global_id"]) == ("P044", "P055")
    f.policy.discontinue("A", old[4]["segment"])
    result = see(1.1, lambda *_: False)
    assert result[4]["global_id"] is None and result[4]["segment"] != old[4]["segment"]
    assert result[8]["global_id"] == "P055"
    assert see(1.2, lambda *_: "P073")[4]["global_id"] == "P073"
    f.policy.discontinue("A", old[4]["segment"])  # a delayed message cannot evict the new owner
    assert see(1.3, lambda *_: False)[4]["global_id"] == "P073"


def test_overlapping_unnumbered_trackers_keep_their_individual_minute_deadlines():
    f = Feed()
    f.policy = TrackFirstPolicy(60., raw_return_seconds=12., wait_for_deadline=True)
    def see(at, *raws):
        return f.policy.update("A", 1, at, [person(raw) for raw in raws],
                               allocate=f.allocate, handoff=lambda *_: False)
    see(1., 10)
    for t in range(11, 60, 10):
        see(t, 10, 11)
    see(59., 10, 11)
    see(59.1)
    assert all(row["global_id"] is None for row in see(59.5, 10, 11).values())
    result = see(61., 10, 11)
    assert result[10]["global_id"] == "P001" and result[11]["global_id"] is None
    result = see(71., 10, 11)
    assert result[10]["global_id"] == "P001" and result[11]["global_id"] == "P002"


def test_late_merge_marks_every_deadline_number_until_it_is_settled_or_reconciled():
    with pytest.raises(ValueError):
        TrackFirstPolicy(late_merge=1)
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_seconds=12., wait_for_deadline=True, late_merge=True)
    assert f.show(1., person(1))[1]["global_id"] is None
    first = f.show(3., person(1))[1]
    assert first["global_id"] == "P001" and first["retry_appearance"]
    f.policy.settle("A", first["segment"])
    assert "retry_appearance" not in f.show(3.1, person(1))[1]
    assert not f.policy.confirm_appearance("A", first["segment"], "P001", "P000")
    assert f.show(3.2)  == {}
    f.show(20., person(2))
    second = f.show(22., person(2))[2]
    assert second["global_id"] == "P002" and second["retry_appearance"]
    assert f.policy.confirm_appearance("A", second["segment"], "P002", LocalDifferMatch("P001"))
    merged = f.show(22.1, person(2))[2]
    assert (merged["global_id"], merged["state"], merged["recovery_scope"]) == ("P001", "TRACK_RECOVERED", "same_camera")
    assert "retry_appearance" not in merged


def place_feed(**options):
    """The live arrangement: only appearance or place moves a number to a new local track."""
    feed = Feed()
    feed.policy = TrackFirstPolicy(2., raw_return_seconds=12., raw_return_frames=100, wait_for_deadline=True,
                                   **{"position_seconds": 10., "blind_seconds": 30., **options})
    return feed


def numbered(feed, *people):
    for t in (0., 1., 2.):
        labels = feed.show(t, *people)
    return labels


def boxed(n, box):
    return SimpleNamespace(cls="person", track_id=n, conf=.8, box=box)


def test_new_local_track_at_the_place_a_number_was_lost_takes_it_at_once():
    for seconds, expected in ((10., "P001"), (0., None)):
        f = place_feed(position_seconds=seconds)
        first = numbered(f, person(1))[1]
        assert first["global_id"] == "P001"
        assert f.show(2.2) == {}
        label = f.show(2.6, person(7, 12))[7]
        assert label["global_id"] == expected and label["segment"] != first["segment"]
        if expected:
            assert (label["state"], label["recovery_basis"], label["recovery_scope"]) == (
                "TRACK_RECOVERED", "position", "same_camera")
            # The appearance check is requested once.
            assert label["verify"] is True and "verify" not in f.show(2.7, person(7, 12))[7]
        else:
            assert label["state"] == "RECOVERING"
            assert f.show(4.6, person(7, 12))[7]["global_id"] == "P002"


def test_longer_absence_needs_a_closer_return_and_the_window_ends():
    for gap, x, expected in ((1., 22, "P001"), (5., 22, None), (5., 12, "P001"), (9.9, 10, "P001"), (10.5, 10, None)):
        f = place_feed()
        numbered(f, person(1))
        f.show(2.5)
        assert f.show(2. + gap, person(7, x))[7]["global_id"] == expected


def test_place_is_never_guessed_between_two_numbers_or_two_claimants():
    f = place_feed()
    labels = numbered(f, person(1), person(2, 30))
    assert (labels[1]["global_id"], labels[2]["global_id"]) == ("P001", "P002")
    f.show(2.2)
    # Halfway between the two lost numbers. Then clearly on the first one.
    assert f.show(2.6, person(7, 20))[7]["global_id"] is None
    assert f.show(2.7, person(7, 14))[7]["global_id"] == "P001"

    f = place_feed()
    numbered(f, person(1))
    f.show(2.2)
    assert {row["global_id"] for row in f.show(2.6, person(7, 12), person(8, 8)).values()} == {None}
    labels = f.show(4.6, person(7, 12), person(8, 8))
    assert sorted(row["global_id"] for row in labels.values()) == ["P002", "P003"]


def test_number_visible_in_another_camera_returns_by_place_only_within_two_seconds():
    for gap, expected in ((1.5, "P001"), (3., None)):
        f = place_feed()
        numbered(f, person(1))
        f.show(2.5)
        labels = f.policy.update("A", 1, 2. + gap, [person(7)], allocate=f.allocate, visible_elsewhere={"P001"})
        assert labels[7]["global_id"] == expected


def test_return_is_compared_with_where_the_person_stood_before_being_squeezed():
    f = place_feed()
    for step in range(11):
        f.show(.2 * step, person(1))
    # Somebody walks in front: the last boxes are a sliver of the person.
    for t in (2.2, 2.4):
        assert f.show(t, boxed(1, (10, 10, 16, 80)))[1]["global_id"] == "P001"
    f.show(2.6)
    assert f.show(3., person(7))[7]["global_id"] == "P001"


def test_number_carried_off_by_a_passer_by_returns_to_the_person_who_stayed():
    def scene(shape):
        f = place_feed()
        seated = numbered(f, person(1))[1]
        f.show(2.6, boxed(1, shape(30)))
        f.show(2.8, boxed(1, shape(60)))
        return f, seated, f.show(3., boxed(1, shape(90)), person(9))

    # The local track doubles in size and leaves: it now follows somebody else.
    f, seated, labels = scene(lambda x: (x, 0, x+90, 100))
    assert labels[9]["global_id"] == "P001" and labels[9]["recovery_basis"] == "position" and labels[9]["verify"]
    assert labels[1]["global_id"] is None and labels[1]["segment"] != seated["segment"]
    assert f.policy.drain_breaks() == [("A", seated["segment"], "returned to the person in its place")]
    assert f.policy.drain_breaks() == []
    labels = f.show(5., boxed(1, (90, 0, 180, 100)), person(9))
    assert (labels[1]["global_id"], labels[9]["global_id"]) == ("P002", "P001")

    # A person who simply walks away keeps the number.
    f, seated, labels = scene(lambda x: (x, 10, x+30, 80))
    assert labels[1]["global_id"] == "P001" and labels[1]["segment"] == seated["segment"]
    assert labels[9]["global_id"] is None and f.policy.drain_breaks() == []


def test_blind_interval_is_separate_from_the_recovery_limit_and_settings_are_checked():
    for blind, expected in ((None, None), (30., "P001")):
        f = Feed()
        f.policy = TrackFirstPolicy(2., raw_return_seconds=12., wait_for_deadline=True, blind_seconds=blind)
        numbered(f, person(1))
        # The video stalls for three seconds.
        assert f.show(5., person(1))[1]["global_id"] == expected
    for value in (0., -1., math.inf):
        with pytest.raises(ValueError):
            TrackFirstPolicy(2., blind_seconds=value)
    for value in (-1., True, math.nan, "3"):
        with pytest.raises(ValueError):
            TrackFirstPolicy(2., position_seconds=value)


def test_verified_number_issued_later_replaces_a_deadline_number_only_when_asked():
    f = Feed()
    f.policy = TrackFirstPolicy(2., raw_return_seconds=12., wait_for_deadline=True, late_merge=True)
    f.show(1., person(1))
    first = f.show(3., person(1))[1]
    assert first["global_id"] == "P001" and first["retry_appearance"]
    assert not f.policy.confirm_appearance("A", first["segment"], "P001", "P009")
    assert not f.policy.confirm_appearance("A", first["segment"], "P001", "P001", any_order=True)
    assert f.policy.confirm_appearance("A", first["segment"], "P001", "P009", any_order=True)
    merged = f.show(3.1, person(1))[1]
    assert merged["global_id"] == "P009" and "retry_appearance" not in merged


def test_track_ended_for_its_appearance_cannot_take_a_number_by_place():
    f = place_feed()
    first = numbered(f, person(1), person(2, 200))
    f.show(2.2, person(2, 200))
    f.policy.discontinue("A", first[2]["segment"])
    # Its own local track continues at the place where the first number was lost.
    assert f.show(2.6, person(2))[2]["global_id"] is None
    labels = f.show(2.7, person(2, 200), person(7, 12))
    assert (labels[2]["global_id"], labels[7]["global_id"]) == (None, "P001")


def test_clearly_different_colors_block_a_return_by_place():
    for shade, expected in ((40, "P001"), (255, None)):
        f = place_feed()
        image = np.zeros((90, 70, 3), np.uint8)
        for t in (0., 1., 2.):
            f.show(t, person(1), image=image)
        f.show(2.2, image=image)
        image[:] = shade
        assert f.show(2.6, person(7, 12), image=image)[7]["global_id"] == expected


SIZE = (960, 540)
# One seated person: whole in camera A, and a sliver at the right border of camera B.
SEATED, SLIVER = (60, 250, 320, 537), (912, 300, 960, 538)


def shared_feed(**options):
    """Two cameras side by side: camera B shows a person 850 pixels right of where camera A shows them."""
    overlap = OverlapMap([("A", "B")])
    for x in (20, 30, 40, 50):
        assert overlap.learn("A", (x, 100, x + 80, 400), SIZE, "B", (x + 850, 100, x + 930, 400), SIZE)
    feed = place_feed(overlap=overlap, **options)
    feed.size = SIZE
    return feed


def both(feed, t, a=SEATED, b=SLIVER):
    """A frame of camera A (local track 1), then one of camera B (local track 5) a moment later."""
    return (feed.show(t, *([boxed(1, a)] if a else [])).get(1),
            feed.show(t + .05, *([boxed(5, b)] if b else []), camera="B").get(5))


def numbers(feed, t, a=SEATED, b=SLIVER):
    return [row["global_id"] for row in both(feed, t, a, b)]


def test_track_where_the_other_camera_s_number_must_appear_takes_it_after_a_moment():
    f = shared_feed()
    assert numbered(f, boxed(1, SEATED))[1]["global_id"] == "P001"
    # One coinciding frame is not enough, and a fit that breaks starts over.
    assert numbers(f, 2.1) == ["P001", None]
    assert numbers(f, 2.3, a=(400, 250, 660, 537)) == ["P001", None]
    assert numbers(f, 2.5) == ["P001", None] and numbers(f, 2.7) == ["P001", None]
    seated, sliver = both(f, 2.9)
    assert (sliver["global_id"], sliver["state"], sliver["recovery_basis"], sliver["recovery_scope"]) == (
        "P001", "TRACK_RECOVERED", "shared_view", "cross_camera")
    # The appearance check is requested once.
    assert sliver["verify"] is True
    seated, sliver = both(f, 3.1)
    assert seated["global_id"] == sliver["global_id"] == "P001" and "verify" not in sliver
    # The person leaves camera A: the number stays on the track in camera B.
    for t in (3.5, 4.5, 5.5, 6.5):
        assert both(f, t, a=None)[1]["global_id"] == "P001"
    assert len(f.saved) == 1 and f.policy.drain_breaks() == []
    # Pairs joined by position teach the offset nothing: only the four given pairs remain.
    assert f.policy.overlap.describe()["A>B"]["samples"] == 4


def test_person_cut_by_both_frames_shares_the_number_after_a_longer_look():
    f = shared_feed()
    left, right = (0, 260, 230, 537), (806, 322, 960, 537)
    numbered(f, boxed(1, left))
    assert numbers(f, 2.1, left, right) == ["P001", None]
    assert numbers(f, 2.4, left, right) == ["P001", None]
    assert numbers(f, 2.8, left, right) == ["P001", "P001"]


def test_shared_number_is_never_guessed_never_doubled_and_needs_the_frame_size():
    # Two boxes of camera B fit the same person: neither takes the number.
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    for t in (2.1, 2.5, 2.9, 3.3):
        f.show(t, boxed(1, SEATED))
        labels = f.show(t + .05, boxed(5, SLIVER), boxed(6, (916, 306, 960, 538)), camera="B")
        assert labels[5]["global_id"] is None and labels[6]["global_id"] is None
    f.show(4.2, boxed(1, SEATED))
    labels = f.show(4.25, boxed(5, SLIVER), boxed(6, (916, 306, 960, 538)), camera="B")
    assert {labels[5]["global_id"], labels[6]["global_id"]} == {"P002", "P003"}

    # A clear best fit takes the number. The weaker claimant beside it does not.
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    for t in (2.1, 2.3, 2.5, 2.7):
        f.show(t, boxed(1, SEATED))
        labels = f.show(t + .05, boxed(5, SLIVER), boxed(6, (932, 300, 960, 538)), camera="B")
    assert (labels[5]["global_id"], labels[6]["global_id"]) == ("P001", None)

    # A number already shown in camera B is not put on a second track there.
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    for t in (2.1, 2.3, 2.5):
        both(f, t)
    for t in (2.7, 3.1, 3.5, 3.9, 4.3, 4.7):
        f.show(t, boxed(1, SEATED))
        labels = f.show(t + .05, boxed(5, SLIVER), boxed(6, (914, 302, 960, 538)), camera="B")
        assert labels[5]["global_id"] == "P001" and labels[6]["global_id"] != "P001"
    assert labels[6]["global_id"] == "P002"

    # Camera B's frame size is unknown: its tracks are numbered as before.
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    f.size = None
    for t in (2.1, 2.5, 2.9, 3.3):
        assert numbers(f, t) == ["P001", None]
    assert numbers(f, 4.2) == ["P001", "P002"]


def test_only_a_number_settled_by_appearance_is_shared():
    # With late merging a timeout number stays open until appearance settles it.
    f = shared_feed(late_merge=True)
    seated = numbered(f, boxed(1, SEATED))[1]
    assert seated["global_id"] == "P001" and seated["retry_appearance"] is True
    for t in (2.1, 2.4, 2.7, 3.):
        assert numbers(f, t) == ["P001", None]
    f.policy.settle("A", seated["segment"])
    assert numbers(f, 3.3) == ["P001", None] and numbers(f, 3.5) == ["P001", None]
    seated, sliver = both(f, 3.7)
    assert sliver["global_id"] == "P001" and "retry_appearance" not in sliver


def test_fresh_timeout_number_gives_way_to_the_other_camera_s_settled_number():
    def scene(**options):
        f = shared_feed(**options)
        for t in (0., 1., 2.):
            seated, sliver = both(f, t)
        assert (seated["global_id"], sliver["global_id"]) == ("P001", "P002")
        return f, seated, sliver

    # Both cameras numbered the person at the same moment and neither number is settled: both stay.
    f, seated, sliver = scene(late_merge=True)
    for t in (2.2, 2.6, 3., 3.4, 3.8):
        assert numbers(f, t) == ["P001", "P002"]
    # Appearance settles camera A's number: camera B's gives way after a full second.
    f.policy.settle("A", seated["segment"])
    for t in (4., 4.3, 4.6, 4.9):
        assert numbers(f, t) == ["P001", "P002"]
    seated, shared = both(f, 5.2)
    assert (seated["global_id"], shared["global_id"], shared["segment"]) == ("P001", "P001", sliver["segment"])
    assert shared["verify"] is True and shared["recovery_basis"] == "shared_view"
    assert "retry_appearance" not in shared
    assert "verify" not in both(f, 5.4)[1] and f.policy.drain_breaks() == []

    # Whichever number appearance settles stays, also when it is the later one.
    f, seated, sliver = scene(late_merge=True)
    f.policy.settle("B", sliver["segment"])
    for t in (2.2, 2.5, 2.8, 3.1):
        assert numbers(f, t) == ["P001", "P002"]
    assert numbers(f, 3.4) == ["P002", "P002"]

    # Without late merging a timeout number is final from the start: position alone moves neither.
    f, _, _ = scene()
    for t in (2.2, 2.5, 2.8, 3.1, 3.4, 3.7, 4.):
        assert numbers(f, t) == ["P001", "P002"]

    # A number held for a long time never gives way to position.
    f, seated, sliver = scene(late_merge=True)
    for t in range(3, 19):
        assert numbers(f, float(t)) == ["P001", "P002"]
    f.policy.settle("A", seated["segment"])
    for t in (18.3, 18.6, 18.9, 19.2, 19.5, 19.8, 20.1):
        assert numbers(f, t) == ["P001", "P002"]


def test_shared_number_is_released_when_the_other_camera_shows_it_elsewhere():
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    for t in (2.1, 2.3, 2.5):
        seated, sliver = both(f, t)
    assert sliver["global_id"] == "P001"
    # The person in camera A shifts a little: the fit is poor, but nothing shows somebody else.
    for t in (2.7, 3.1, 3.5, 3.9, 4.3):
        assert numbers(f, t, (120, 250, 380, 537)) == ["P001", "P001"]
    # P001 now sits in the middle of camera A while the sliver in camera B stays.
    moved = (500, 250, 760, 537)
    for t in (4.7, 5., 5.3, 5.6):
        assert numbers(f, t, moved) == ["P001", "P001"]
    seated, released = both(f, 5.9, moved)
    assert seated["global_id"] == "P001"
    assert released["global_id"] is None and released["segment"] != sliver["segment"]
    assert f.policy.drain_breaks() == [
        ("B", sliver["segment"], "the same number stands elsewhere in the other camera")]
    for t in (6.2, 6.6, 7., 7.4, 7.8):
        assert numbers(f, t, moved) == ["P001", None]
    assert numbers(f, 8., moved) == ["P001", "P002"] and f.policy.drain_breaks() == []


def test_offset_that_is_no_longer_known_shares_nothing_and_takes_nothing_back():
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    for t in (2.1, 2.3, 2.5):
        both(f, t)
    # New verified pairs contradict the old ones: the cameras were moved.
    for shift in (300, 400, 500, 600, 700, 800):
        f.policy.overlap.learn("A", (20, 100, 100, 400), SIZE, "B", (20 + shift, 100, 100 + shift, 400), SIZE)
    assert f.policy.overlap.offset("A", "B") is None
    for t in (2.7, 3.1, 3.5, 3.9, 4.3):
        f.show(t, boxed(1, SEATED))
        labels = f.show(t + .05, boxed(5, SLIVER), boxed(6, (700, 300, 760, 538)), camera="B")
        assert (labels[5]["global_id"], labels[6]["global_id"]) == ("P001", None)
    assert f.policy.drain_breaks() == []


def test_track_ended_for_its_appearance_cannot_take_a_shared_number():
    f = shared_feed()
    numbered(f, boxed(1, SEATED))
    for t in (2.1, 2.3, 2.5):
        seated, sliver = both(f, t)
    assert sliver["global_id"] == "P001"
    f.policy.discontinue("B", sliver["segment"])
    for t in (2.7, 3.1, 3.5, 3.9, 4.3, 4.6):
        again = both(f, t)[1]
        assert again["global_id"] is None and again["segment"] != sliver["segment"]
    assert both(f, 4.8)[1]["global_id"] == "P002"


def test_offset_is_learned_only_from_numbers_proven_in_both_views():
    overlap = OverlapMap([("A", "B")])
    f = place_feed(overlap=overlap)
    f.size = SIZE
    here, there = (20, 100, 100, 400), (870, 100, 950, 400)
    numbered(f, boxed(1, here))

    def see(t):
        f.show(t, boxed(1, here))
        return f.policy.update("B", 1, t + .05, [boxed(5, there)], allocate=f.allocate,
                               handoff=lambda *_: "P001", frame_size=SIZE)[5]

    # Appearance joined the two views of P001: the pair is a sample, twice a second at most.
    assert see(2.1)["recovery_basis"] == "differ" and overlap.describe()["A>B"]["samples"] == 1
    see(2.3)
    assert overlap.describe()["A>B"] == {"samples": 1, "offset": None}
    for t in (2.7, 3.3, 3.9):
        see(t)
    assert overlap.describe()["A>B"] == {"samples": 4, "offset": [850., 0.]}


# Camera A's right half and camera B's left half are never one person.
FAR, MIDDLE = (500, 250, 700, 537), (100, 250, 300, 537)
ELSEWHERE = "another camera shows this number on somebody else"


def strip_feed(**options):
    """Two cameras sharing a strip: camera B shows a person 0.65 to 1.0 frame widths further right.

    Appearance says that whoever enters camera B is P001.
    """
    feed = place_feed(strip=SharedStrip({("A", "B"): (.65, 1.)}), **options)
    feed.size = SIZE
    feed.lookup = lambda camera, segment, start, stamp, excluded: "P001" if camera == "B" else None
    return feed


@pytest.mark.parametrize("shared,a,b,taken", [(True, FAR, MIDDLE, False), (True, SEATED, SLIVER, True),
                                              (False, FAR, MIDDLE, True)])
def test_appearance_cannot_give_a_number_the_other_camera_shows_on_somebody_else(shared, a, b, taken):
    f = strip_feed()
    if not shared:
        f.policy.strip = None
    holder = numbered(f, boxed(1, a))[1]
    assert holder["global_id"] == "P001"
    seen = both(f, 2.1, a, b)[1]
    if taken:
        assert (seen["global_id"], seen["recovery_basis"], seen["recovery_scope"]) == ("P001", "differ", "cross_camera")
        assert numbers(f, 2.3, a, b) == ["P001", "P001"]
        assert f.policy.drain_vetoes() == f.policy.drain_exclusions() == f.policy.drain_breaks() == []
        return
    assert seen["global_id"] is None and seen["state"] == "RECOVERING"
    refused = [("B", seen["segment"], "P001", b, "A", a)]
    assert f.policy.drain_vetoes() == refused and f.policy.drain_exclusions() == []
    for t in (2.3, 2.5, 2.7):
        assert numbers(f, t, a, b) == ["P001", None]
    # Half a second side by side settles it for this track. The refusal is reported once.
    assert f.policy.drain_exclusions() == [("B", seen["segment"], "P001")] and f.policy.drain_vetoes() == []
    # The person in camera A is hidden: the track in camera B is still somebody else.
    for t in (2.9, 3.5, 4.):
        assert both(f, t, None, b)[1]["global_id"] is None
    assert both(f, 4.2, None, b)[1]["global_id"] == "P002"
    # Tracks whose numbers are settled are not compared with anybody.
    for t in (4.4, 4.6, 4.8, 5., 5.2):
        assert numbers(f, t, a, b) == ["P001", "P002"]
    assert f.policy.drain_vetoes() == f.policy.drain_exclusions() == f.policy.drain_breaks() == []


def test_refusal_needs_both_frame_sizes_and_a_current_frame_of_the_other_camera():
    for missing in ("A", "B"):
        f = strip_feed()
        for camera, t, raw, box in (("A", 0., 1, FAR), ("A", 1., 1, FAR), ("A", 2., 1, FAR), ("B", 2.05, 5, MIDDLE)):
            f.size = None if camera == missing else SIZE
            label = f.show(t, boxed(raw, box), camera=camera)[raw]
        assert label["global_id"] == "P001"
    for delay, expected in ((.3, None), (.5, "P001")):
        f = strip_feed()
        numbered(f, boxed(1, FAR))
        assert f.show(2. + delay, boxed(5, MIDDLE), camera="B")[5]["global_id"] == expected
    with pytest.raises(TypeError):
        TrackFirstPolicy(2., strip=SharedStrip({("A", "B"): (.65, 1.)}), unknown=True)


def doubled(f):
    """P001 stands in camera A. While it is missed there for one frame, a track in camera B takes it."""
    assert numbered(f, boxed(1, FAR))[1]["global_id"] == "P001"
    assert f.show(2.2) == {}
    taken = f.show(2.25, boxed(5, MIDDLE), camera="B")[5]
    assert taken["global_id"] == "P001"
    return taken


def test_two_tracks_that_cannot_be_one_person_do_not_keep_one_number():
    f = strip_feed()
    taken = doubled(f)
    # The tracker brings the person in camera A back: both tracks now show P001.
    for t in (2.4, 2.6, 2.8, 3., 3.2):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    both(f, 3.4, FAR, MIDDLE)
    # After a second the track that got the number later gives it up and is checked again.
    kept, ended = both(f, 3.6, FAR, MIDDLE)
    assert kept["global_id"] == "P001" and kept["recovery_basis"] == "tracker"
    assert ended["global_id"] is None and ended["segment"] != taken["segment"]
    assert f.policy.drain_breaks() == [("B", taken["segment"], ELSEWHERE)]
    assert f.policy.drain_vetoes() == [("B", ended["segment"], "P001", MIDDLE, "A", FAR)]
    for t in (3.8, 4.4, 5.):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", None]
    assert numbers(f, 5.7, FAR, MIDDLE) == ["P001", "P002"]
    for t in (6., 7., 8.):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P002"]
    assert f.policy.drain_breaks() == [] and f.policy.drain_vetoes() == []


def test_the_camera_that_had_the_number_first_keeps_it_whichever_it_is():
    f = strip_feed()
    f.lookup = lambda camera, segment, start, stamp, excluded: "P001" if camera == "A" else None
    for t in (0., 1., 2.):
        assert f.show(t, boxed(5, MIDDLE), camera="B")
    assert f.show(2.2, camera="B") == {}
    assert f.show(2.25, boxed(1, FAR))[1]["global_id"] == "P001"
    for t in (2.4, 2.6, 2.8, 3., 3.2, 3.4):
        f.show(t, boxed(5, MIDDLE), camera="B")
        f.show(t + .05, boxed(1, FAR))
    assert f.show(3.6, boxed(5, MIDDLE), camera="B")[5]["global_id"] == "P001"
    assert f.show(3.65, boxed(1, FAR))[1]["global_id"] is None
    assert [(camera, reason) for camera, _, reason in f.policy.drain_breaks()] == [("A", ELSEWHERE)]


def test_two_tracks_that_fit_one_person_again_or_lose_sight_of_each_other_start_over():
    f = strip_feed()
    doubled(f)
    for t in (2.4, 2.6, 2.8, 3., 3.2):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    # For one frame the two boxes fit one person.
    assert numbers(f, 3.3, SEATED, SLIVER) == ["P001", "P001"]
    for t in (3.5, 3.7, 3.9):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    # Camera A misses its person for a frame: the count goes on.
    assert f.show(4.) == {}
    for t in (4.1, 4.3):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    both(f, 4.5, FAR, MIDDLE)
    assert numbers(f, 4.7, FAR, MIDDLE) == ["P001", None]
    # After a longer gap the two are watched for a full second again.
    f = strip_feed()
    doubled(f)
    for t in (2.4, 2.6, 2.8, 3., 3.2):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    for t in (3.3, 3.5, 3.7, 3.9):
        assert f.show(t) == {}
    for t in (4., 4.2, 4.4, 4.6, 4.8):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    assert numbers(f, 5.2, FAR, MIDDLE) == ["P001", None]


def returned_by_place(f):
    """P001 is doubled, then returns in camera A on a new local track at its old place."""
    doubled(f)
    # Camera B's last frame is too old to compare.
    back = f.show(2.7, boxed(7, FAR))[7]
    assert (back["global_id"], back["recovery_basis"]) == ("P001", "position")
    return back


def side_by_side(f, times):
    """Frames of camera B (local track 5) and camera A (local track 7) in turn."""
    return [(f.show(t, boxed(5, MIDDLE), camera="B")[5]["global_id"],
             f.show(t + .15, boxed(7, FAR))[7]["global_id"]) for t in times]


def test_number_that_returned_by_place_keeps_its_earlier_claim_once_appearance_confirms_it():
    f = strip_feed()
    back = returned_by_place(f)
    # Not yet checked, it does not take the number from the track appearance gave it to.
    assert side_by_side(f, (2.75, 2.95, 3.15, 3.35, 3.55, 3.75, 3.95)) == [("P001", "P001")] * 7
    f.policy.trust("A", back["segment"])
    assert side_by_side(f, (4.15, 4.35)) == [(None, "P001")] * 2
    assert [(camera, reason) for camera, _, reason in f.policy.drain_breaks()] == [("B", ELSEWHERE)]
    # Confirming a track that is gone, or a camera that is not there, changes nothing.
    f.policy.trust("A", "gone")
    f.policy.trust("C", back["segment"])


def test_number_that_returned_by_place_and_is_never_checked_gives_way_to_a_proven_one():
    f = strip_feed()
    back = returned_by_place(f)
    times = [round(2.75 + .2 * n, 2) for n in range(18)]
    # It has three seconds for its appearance check, not one.
    assert side_by_side(f, times[:15]) == [("P001", "P001")] * 15
    side_by_side(f, times[15:16])
    assert side_by_side(f, times[16:]) == [("P001", None)] * 2
    assert f.policy.drain_breaks() == [("A", back["segment"], ELSEWHERE)]


@pytest.mark.parametrize("checked", [False, True])
def test_number_taken_by_place_refuses_nobody_until_appearance_has_checked_it(checked):
    f = strip_feed()
    assert numbered(f, boxed(1, FAR))[1]["global_id"] == "P001"
    assert f.show(2.2) == {}
    back = f.show(2.6, boxed(7, FAR))[7]
    assert (back["global_id"], back["recovery_basis"]) == ("P001", "position")
    if checked:
        # The confirmation arrives while the tracker misses the person for a frame.
        assert f.show(2.62) == {}
        f.policy.trust("A", back["segment"])
        assert f.show(2.64, boxed(7, FAR))[7]["global_id"] == "P001"
    else:
        # Confirming another track, or the same name in another camera, proves nothing here.
        f.policy.trust("A", "somebody else")
        f.policy.trust("B", back["segment"])
    # Appearance says the newcomer in camera B is P001, at a place where the track in camera A cannot be.
    seen = f.show(2.65, boxed(5, MIDDLE), camera="B")[5]
    assert seen["global_id"] == (None if checked else "P001")
    assert [veto[:3] for veto in f.policy.drain_vetoes()] == ([("B", seen["segment"], "P001")] if checked else [])
    if checked:
        return
    # Appearance can also restore it late, and the unchecked track is not told apart from anybody.
    f = strip_feed(late_merge=True)
    f.lookup = None
    numbered(f, boxed(1, FAR))
    f.show(2.2)
    assert f.show(2.6, boxed(7, FAR))[7]["global_id"] == "P001"
    for n in range(12):
        late = f.show(2.65 + .2 * n, boxed(5, MIDDLE), camera="B")[5]
        f.show(2.8 + .2 * n, boxed(7, FAR))
    assert late["global_id"] == "P002" and f.policy.drain_exclusions() == []
    assert f.policy.confirm_appearance("B", late["segment"], "P002", "P001")


@pytest.mark.parametrize("shared", [True, False])
def test_number_the_other_camera_shows_elsewhere_does_not_return_by_place(shared):
    f = strip_feed()
    if not shared:
        f.policy.strip = None
    doubled(f)
    back = f.show(2.5, boxed(7, FAR))[7]
    if not shared:
        assert (back["global_id"], back["recovery_basis"]) == ("P001", "position")
        return
    assert back["global_id"] is None
    assert f.policy.drain_vetoes() == [("A", back["segment"], "P001", FAR, "B", MIDDLE)]
    for t in (2.7, 3.3, 3.9, 4.3):
        assert f.show(t, boxed(5, MIDDLE), camera="B")[5]["global_id"] == "P001"
        assert f.show(t + .1, boxed(7, FAR))[7]["global_id"] is None
    f.show(4.5, boxed(5, MIDDLE), camera="B")
    assert f.show(4.6, boxed(7, FAR))[7]["global_id"] == "P002"
    assert f.policy.drain_vetoes() == [] and f.policy.drain_breaks() == []


@pytest.mark.parametrize("a,b,returns,merged", [(FAR, MIDDLE, True, False), (FAR, MIDDLE, False, True),
                                                (SEATED, SLIVER, True, True)])
def test_late_evidence_cannot_restore_a_number_the_other_camera_shows_on_somebody_else(a, b, returns, merged):
    f = strip_feed(late_merge=True)
    f.lookup = None
    holder = numbered(f, boxed(1, a))[1]
    f.policy.settle("A", holder["segment"])
    assert f.show(2.2) == {}
    for t in (2.25, 3., 3.8):
        assert f.show(t, boxed(5, b), camera="B")[5]["global_id"] is None
    late = f.show(4.3, boxed(5, b), camera="B")[5]
    assert late["global_id"] == "P002" and late["retry_appearance"]
    if returns:
        assert f.show(4.35, boxed(1, a))[1]["global_id"] == "P001"
    assert f.policy.confirm_appearance("B", late["segment"], "P002", "P001") is merged
    assert f.policy.drain_vetoes() == ([] if merged else [("B", late["segment"], "P001", b, "A", a)])
    assert f.show(4.5, boxed(5, b), camera="B")[5]["global_id"] == ("P001" if merged else "P002")
    if not merged:
        # Seen side by side for half a second, the track stays somebody else when the other one is hidden.
        for t in (4.6, 4.8, 5.):
            f.show(t, boxed(1, a))
            f.show(t + .1, boxed(5, b), camera="B")
        assert f.policy.drain_exclusions() == [("B", late["segment"], "P001")]
        assert f.show(5.2) == {} and f.show(5.7) == {}
        assert f.show(5.8, boxed(5, b), camera="B")[5]["global_id"] == "P002"
        assert not f.policy.confirm_appearance("B", late["segment"], "P002", "P001")
        assert f.policy.drain_vetoes() == []


@pytest.mark.parametrize("a,b,expected,asked", [(FAR, MIDDLE, "P005", 2), (SEATED, SLIVER, "P001", 1)])
def test_new_number_shared_with_a_track_that_cannot_be_the_same_person_is_replaced(a, b, expected, asked):
    f = strip_feed()
    f.lookup = None
    numbered(f, boxed(1, a))
    offers = iter(["P001", "P005"])
    calls = []

    def allocate(camera, segment, box, timestamp):
        calls.append(segment)
        return next(offers)

    def arrive(t):
        f.show(t - .05, boxed(1, a))
        return f.policy.update("B", 1, t, [boxed(5, b)], allocate=allocate, frame_size=SIZE)[5]

    for t in (2.1, 3., 4.):
        assert arrive(t)["global_id"] is None
    label = arrive(4.2)
    assert label["global_id"] == expected and calls == [label["segment"]] * asked
    assert arrive(4.4)["global_id"] == expected and len(calls) == asked


def test_number_that_was_on_the_wrong_person_no_longer_rules_anybody_out():
    f = strip_feed()
    holder = numbered(f, boxed(1, FAR))[1]
    for t in (2.1, 2.3, 2.5, 2.7):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", None]
    assert f.policy.drain_exclusions() and f.show(2.9) == {}
    assert f.show(2.95, boxed(5, MIDDLE), camera="B")[5]["global_id"] is None
    # Appearance ends the track in camera A: its number was somebody else's.
    f.policy.discontinue("A", holder["segment"])
    assert f.show(3.15, boxed(5, MIDDLE), camera="B")[5]["global_id"] == "P001"


def test_two_cameras_that_got_the_number_at_the_same_moment_do_not_both_keep_it():
    f = strip_feed()
    f.size = None
    numbered(f, boxed(1, FAR))
    # Without frame sizes nothing can be compared yet.
    assert f.show(2., boxed(5, MIDDLE), camera="B")[5]["global_id"] == "P001"
    f.size = SIZE
    for t in (2.2, 2.4, 2.6, 2.8, 3.):
        assert numbers(f, t, FAR, MIDDLE) == ["P001", "P001"]
    both(f, 3.2, FAR, MIDDLE)
    both(f, 3.4, FAR, MIDDLE)
    assert numbers(f, 3.6, FAR, MIDDLE) == ["P001", None]
    assert numbers(f, 3.8, FAR, MIDDLE) == ["P001", None]
    assert [(camera, reason) for camera, _, reason in f.policy.drain_breaks()] == [("B", ELSEWHERE)]


def test_track_is_told_apart_for_good_only_after_half_a_second_side_by_side_without_a_break():
    f = strip_feed(late_merge=True)
    f.lookup = None
    holder = numbered(f, boxed(1, FAR))[1]
    f.policy.settle("A", holder["segment"])
    assert f.show(2.2) == {}
    for t in (2.25, 3., 3.8):
        f.show(t, boxed(5, MIDDLE), camera="B")
    late = f.show(4.3, boxed(5, MIDDLE), camera="B")[5]
    assert late["global_id"] == "P002" and late["retry_appearance"]

    def pair(t, a=FAR, b=MIDDLE):
        assert f.show(t, boxed(1, a))[1]["global_id"] == "P001"
        assert f.show(t + .05, boxed(5, b), camera="B")[5]["global_id"] == "P002"

    pair(4.4)
    pair(4.6)
    # For one frame the two boxes fit one person.
    pair(4.8, SEATED, SLIVER)
    for t in (5., 5.2, 5.4):
        pair(t)
    # The person in camera A is hidden for most of a second.
    for t in (5.6, 5.8, 6.):
        assert f.show(t) == {}
        f.show(t + .05, boxed(5, MIDDLE), camera="B")
    for t in (6.2, 6.4, 6.6):
        pair(t)
    assert f.policy.drain_exclusions() == []
    pair(6.8)
    pair(7.)
    assert f.policy.drain_exclusions() == [("B", late["segment"], "P001")]


def test_number_that_lost_to_the_other_camera_no_longer_rules_anybody_out():
    f = strip_feed()
    free = []
    f.lookup = lambda camera, segment, start, stamp, excluded: "P001" if camera == "B" or free else None
    doubled(f)
    # Somebody else stands in camera A. The track that wrongly holds P001 in
    # camera B tells them apart from P001.
    for t in (2.4, 2.6, 2.8, 3., 3.2, 3.4, 3.6):
        labels = f.show(t, boxed(1, FAR), boxed(2, (800, 250, 900, 537)))
        assert (labels[1]["global_id"], labels[2]["global_id"]) == ("P001", None)
        wrong = f.show(t + .05, boxed(5, MIDDLE), camera="B")[5]
    assert wrong["global_id"] is None and ("A", labels[2]["segment"], "P001") in f.policy.drain_exclusions()
    # The person with P001 leaves camera A, and appearance says the other one is P001.
    free.append(True)
    assert f.show(3.8, boxed(2, (800, 250, 900, 537)))[2]["global_id"] == "P001"


def test_count_of_a_double_goes_on_while_one_of_the_two_is_missed_for_a_frame():
    f = strip_feed()
    bystander = boxed(9, (800, 250, 900, 537))
    numbered(f, boxed(1, FAR), bystander)
    assert f.show(2.2, bystander)[9]["global_id"] == "P002"
    assert f.show(2.25, boxed(5, MIDDLE), camera="B")[5]["global_id"] == "P001"

    def pair(t, *holder):
        f.show(t, *holder, bystander)
        return f.show(t + .05, boxed(5, MIDDLE), camera="B")[5]["global_id"]

    for t in (2.4, 2.6, 2.8):
        assert pair(t, boxed(1, FAR)) == "P001"
    # Camera A misses the person with P001 for one frame and still shows the bystander.
    assert pair(3.) == "P001"
    assert pair(3.2, boxed(1, FAR)) == "P001"
    pair(3.4, boxed(1, FAR))
    assert pair(3.6, boxed(1, FAR)) is None

