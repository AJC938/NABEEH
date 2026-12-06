from types import SimpleNamespace

import numpy as np
import pytest

from src.live.detection_geometry import OcclusionBox, TrackingDetections, occluded_track_ids, overlap_interruptions
from src.live.legacy_differ_gallery import LegacyDifferGallery


def vectors(axis):
    items = np.zeros((3, 1024), dtype=np.float32)
    items[:, axis] = 1.
    return items


class Scene:
    def __init__(self, **settings):
        self.g = LegacyDifferGallery(["A", "B"], {"recovery_seconds":60., **settings,
            "association":{"camera_relationships":{"A":{"B":"overlapping"}}}})
        self.frames = {}
        self.saved = {}

    def frame(self, cam, t, rows, conf=.98, blockers=(), unverified=()):
        dets = TrackingDetections(
            [SimpleNamespace(cls="person", track_id=n, box=(100*n, 10, 100*n+48, 152), conf=conf) for n, _, _ in rows],
            occlusion_blockers=[OcclusionBox(box, score) for box, score in blockers])
        labels = {n:dict(segment=key,global_id=gid,bbox=d.box) for (n,key,gid),d in zip(rows,dets)}
        self.g.observe(cam, t, labels, dets, unverified=unverified)
        self.frames[cam] = (dets, labels)

    def sample(self, cam, key, t, v):
        self.g.collect([(cam,key,t,v,t)])

    def query(self, cam, key, t, first=1.):
        dets, labels = self.frames[cam]
        return self.g.callback(cam,t,dets,labels,lambda:t)(cam,key,first,t,set())

    def save(self, *keys):
        def persist(gid, anchor, templates, location):
            self.saved[gid] = dict(anchor=anchor.copy(), templates=[v.copy() for v in templates], last_seen=location)
            return True
        self.g.save_ready(keys, persist, 0.)


def test_new_number_recovered_in_other_camera_and_checkpoint_restores_original_gallery():
    s = Scene()
    s.frame("A",1.,[(1,"a","P096")])
    s.sample("A","a",1.,vectors(6)); s.save("a")
    s.frame("B",2.,[(1,"b",None)])
    # Old SPD takes the largest coherent clique even if the last crop is an outlier.
    cohort = np.concatenate([vectors(6),vectors(7)[:1]])
    s.sample("B","b",2.,cohort)
    assert s.query("B","b",2.1) == "P096"
    s.frame("B",2.1,[(1,"b","P096")]); s.save("b")
    other = Scene()
    other.g.restore_profiles(s.saved,0.)
    other.frame("A",5.,[(1,"next",None)])
    other.sample("A","next",5.,vectors(6))
    assert other.query("A","next",5.1) == "P096"
    other.g.forget({"P096"})
    assert not other.query("A","next",5.2)


def test_two_similar_people_in_same_view_cannot_win_an_ambiguous_original_assignment():
    s = Scene()
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",2.,[(3,"b1",None),(4,"b2",None)])
    for key in ("b1","b2"):
        s.sample("B",key,2.,vectors(4))
    assert all(s.query("B",key,2.2) is False for key in ("b1","b2"))


def test_tracking_fallback_is_sticky_across_novel_appearance_but_known_person_switch_retires():
    s = Scene()
    s.g.restore([("P002","B",1.,vectors(2))],0.)
    s.frame("A",1.,[(1,"a","P077")]); s.sample("A","a",1.,vectors(7)); s.save("a")
    for t, axis, switched in [(2.,5,False),(3.,7,False),(4.,2,True)]:
        s.frame("A",t,[(1,"a","P077")]); s.sample("A","a",t,vectors(axis)); s.save("a")
        assert s.g.drain_discontinuities() == ({("A","a")} if switched else set())
    assert np.array_equal(s.saved["P077"]["anchor"],vectors(7)[0])
    s.g.discard_segment("A","a")
    s.g.collect([("A","a",4.,vectors(2),4.)]); s.save("a")
    assert len(s.saved["P077"]["templates"]) == 1


def test_stale_pending_crops_do_not_seed_fallback_and_future_fresh_crops_do():
    s = Scene()
    s.frame("A",1.,[(1,"a",None)]); s.sample("A","a",1.,vectors(2))
    s.frame("A",61.,[(1,"a","P077")]); s.save("a")
    assert not s.saved
    s.sample("A","a",61.,vectors(7)); s.save("a")
    assert np.array_equal(s.saved["P077"]["anchor"],vectors(7)[0])


@pytest.mark.parametrize("gap",[0.,.04])
def test_overlapping_unknown_pair_can_share_one_new_number_at_simultaneous_deadlines(gap):
    s = Scene()
    for cam, t, key in [("A",1.,"a"),("B",1.+gap,"b")]:
        s.frame(cam,t,[(1,key,None)])
        s.frame(cam,60.9,[(1,key,None)]); s.sample(cam,key,60.9,vectors(4))
    allocated = []
    def allocate():
        allocated.append(len(allocated)+1)
        return f"P{allocated[-1]:03d}"
    a = s.g.fallback("A","a",61.,allocate,detections=s.frames["A"][0])
    s.frame("A",61.,[(1,"a",a)]); s.save("a")
    b = s.g.fallback("B","b",61.+gap,allocate,detections=s.frames["B"][0])
    s.frame("B",61.+gap,[(1,"b",b)]); s.save("b")
    assert a == b == "P001" and allocated == [1]


def test_simultaneous_lookalikes_do_not_get_shared_new_fallback():
    s = Scene()
    s.frame("A",60.9,[(1,"a",None)])
    s.frame("B",60.9,[(1,"b1",None),(2,"b2",None)])
    for cam, key in [("A","a"),("B","b1"),("B","b2")]:
        s.sample(cam,key,60.9,vectors(4))
    a = s.g.fallback("A","a",61.,lambda:"P001",detections=s.frames["A"][0])
    s.frame("A",61.,[(1,"a",a)]); s.save("a")
    assert s.g.fallback("B","b1",61.,lambda:"P002",detections=s.frames["B"][0]) == "P002"


def test_retired_osnet_segment_still_in_previous_frame_cannot_block_fallback():
    s = Scene()
    s.frame("A",60.9,[(1,"keep",None),(2,"retired",None)])
    dets, old = s.frames["A"]
    s.sample("A","keep",60.9,vectors(3))
    s.g.discard_segment("A","retired")
    s.g.callback("A",61.,dets,old,lambda:61.)
    assert s.g.fallback("A","keep",61.,lambda:"P003",detections=dets) == "P003"


def test_travel_uses_last_published_owner_location_without_restamping_appearance():
    s = Scene()
    s.frame("A",101.,[(1,"a","P089")])
    s.sample("A","a",101.,vectors(8)); s.save("a")
    # No qualifying crop while the tracker continues to hold P089 for 16 minutes.
    s.frame("A",1061.,[(1,"a","P089")]); s.frame("A",1062.,[])
    s.frame("B",1063.,[(2,"b",None)]); s.sample("B","b",1063.,vectors(8))
    assert s.g._tracks["a"].evidence.timestamp == 101.
    assert s.query("B","b",1063.2,first=1063.) == "P089"


def test_late_cohort_restores_earlier_number_without_a_second_gallery_record():
    s = Scene(late_merge=True)
    s.frame("A",1.,[(1,"a","P096")]); s.sample("A","a",1.,vectors(6)); s.save("a")
    assert s.g.drain_settled() == {("A","a")}
    s.frame("A",2.,[])
    s.frame("B",2.,[(1,"b",None)])
    # The deadline issued a new number before any clean cohort was available.
    s.frame("B",62.,[(1,"b","P097")]); s.sample("B","b",62.,vectors(6)); s.save("b")
    assert set(s.saved) == {"P096"} and not s.g.drain_settled()
    assert s.g.late_candidate("B","b",{"P096"}) is None
    assert s.g.late_candidate("B","b",set()) == "P096"
    s.g.adopt("B","b","P096")
    s.frame("B",62.1,[(1,"b","P096")]); s.save("b")
    assert set(s.saved) == {"P096"} and s.g._coordinator._owners["B","b"] == "P096"
    assert s.g.late_candidate("B","b",set()) is None


def test_late_merge_is_off_by_default_and_rejects_invalid_settings():
    s = Scene()
    s.frame("A",1.,[(1,"a","P096")]); s.sample("A","a",1.,vectors(6)); s.save("a")
    s.frame("B",62.,[(1,"b","P097")]); s.sample("B","b",62.,vectors(6)); s.save("b")
    assert set(s.saved) == {"P096","P097"} and not s.g.drain_settled()
    for settings in ({"late_merge":1}, {"late_merge":True,"late_merge_seconds":-1.}):
        with pytest.raises(ValueError):
            Scene(**settings)


def test_first_cohort_without_resemblance_enrolls_the_deadline_number_at_once():
    s = Scene(late_merge=True)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",62.,[(1,"b","P002")]); s.sample("B","b",62.,vectors(6)); s.save("b")
    assert np.array_equal(s.saved["P002"]["anchor"],vectors(6)[0])
    assert s.g.drain_settled() == {("B","b")}


def test_number_seen_beside_the_track_is_another_person_not_a_late_match():
    s = Scene(late_merge=True)
    s.frame("A",1.,[(1,"a","P001"),(2,"b",None)]); s.sample("A","a",1.,vectors(4)); s.save("a")
    s.frame("A",1.6,[(1,"a","P001"),(2,"b",None)])
    s.frame("A",61.,[(2,"b",None)])
    s.frame("A",62.,[(2,"b","P002")]); s.sample("A","b",62.,vectors(4)); s.save("b")
    assert s.g.late_candidate("A","b",set()) is None
    assert np.array_equal(s.saved["P002"]["anchor"],vectors(4)[0])


def test_single_frame_beside_a_number_does_not_rule_it_out():
    s = Scene(late_merge=True)
    s.frame("A",1.,[(1,"a","P001"),(2,"b",None)]); s.sample("A","a",1.,vectors(4)); s.save("a")
    s.frame("A",1.1,[(2,"b",None)])
    s.frame("A",62.,[(2,"b","P002")]); s.sample("A","b",62.,vectors(4)); s.save("b")
    assert s.g.late_candidate("A","b",set()) == "P001" and "P002" not in s.saved


def test_ambiguous_first_cohort_waits_for_a_clearer_one_before_enrolling():
    s = Scene(late_merge=True)
    s.g.restore([("P001","A",1.,vectors(4)),("P002","A",1.,vectors(4))],0.)
    for t, enrolled in [(62.,False),(65.,False),(68.5,True)]:
        s.frame("B",t,[(1,"b","P003")]); s.sample("B","b",t,vectors(4)); s.save("b")
        assert ("P003" in s.saved) == enrolled and s.g.late_candidate("B","b",set()) is None
    assert s.g.drain_settled() == {("B","b")}


def test_verified_match_with_a_later_number_is_proposed_instead_of_a_second_record():
    s = Scene(late_merge=True)
    s.g.restore([("P099","B",1.,vectors(6))],0.)
    s.frame("A",62.,[(1,"a","P050")]); s.sample("A","a",62.,vectors(6)); s.save("a")
    assert not s.saved and s.g.late_candidate("A","a",set()) == "P099" and not s.g.drain_settled()
    check, = s.g.drain_checks()
    assert check == dict(kind="first_cohort",camera="A",segment="a",id="P050",verdict="is P099",best=pytest.approx(1.),
                         state="MATCHED",top=[["P099",pytest.approx(1.)]],barred=[],
                         first_clean=0.,collected=0.,encoded=0.)
    assert s.g.drain_checks() == [] and s.g.enrolled("P099") and not s.g.enrolled("P050")


def test_two_unverified_numbers_cannot_both_claim_one_earlier_person():
    s = Scene(late_merge=True)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",62.,[(1,"b1","P002"),(2,"b2","P003")])
    for key in ("b1","b2"):
        s.sample("B",key,62.,vectors(4))
    s.save("b1","b2")
    assert not s.saved and all(s.g.late_candidate("B",key,set()) is None for key in ("b1","b2"))


def test_fresh_cohort_or_declined_proposal_withdraws_a_late_candidate():
    s = Scene(late_merge=True)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",62.,[(1,"b","P002")]); s.sample("B","b",62.,vectors(4)); s.save("b")
    assert s.g.late_candidate("B","b",set()) == "P001"
    s.g.decline("B","b")
    assert s.g.late_candidate("B","b",set()) is None
    s.frame("B",63.,[(1,"b","P002")]); s.sample("B","b",63.,vectors(4)); s.save("b")
    assert s.g.late_candidate("B","b",set()) == "P001"
    s.frame("B",64.,[(1,"b","P002")]); s.sample("B","b",64.,vectors(7))
    assert s.g.late_candidate("B","b",set()) is None


def test_overlap_interruptions_separate_weak_untracked_geometry_from_real_people():
    people = [SimpleNamespace(cls="person", track_id=n, box=box, conf=.9)
              for n, box in ((1,(0,0,40,100)), (2,(100,0,140,100)), (3,(200,0,240,100)), (4,(220,0,260,100)),
                             (5,(400,0,440,100)))]
    dets = TrackingDetections(people, occlusion_blockers=[
        OcclusionBox((5,10,35,60), .3), OcclusionBox((105,10,135,60), .7), OcclusionBox((1,1,39,99), .2)])
    hard, soft = overlap_interruptions(dets)
    assert (hard, soft) == ({2,3,4}, {1}) and hard | soft == occluded_track_ids(dets)
    assert overlap_interruptions([]) == (set(), set())


def test_brief_weak_frame_keeps_evidence_and_a_sustained_or_real_overlap_voids_it():
    row = [(1,"b",None)]
    weak_box = [((105,20,140,90), .3)]
    for options in (dict(conf=.3), dict(blockers=weak_box)):
        s = Scene(evidence_interruption_tolerance_seconds=.5)
        s.g.restore([("P001","A",1.,vectors(4))],0.)
        s.frame("B",2.,row); s.sample("B","b",2.,vectors(4))
        s.frame("B",2.1,row,**options)
        assert s.g._tracks["b"].evidence is not None
        s.frame("B",2.2,row)
        assert s.query("B","b",2.2,first=2.) == "P001"
        for t, kept in [(2.3,True),(2.6,True),(2.9,False)]:
            s.frame("B",t,row,**options)
            assert (s.g._tracks["b"].evidence is not None) == kept
        strict = Scene()
        strict.frame("B",2.,row); strict.sample("B","b",2.,vectors(4))
        strict.frame("B",2.1,row,**options)
        assert strict.g._tracks["b"].evidence is None
    s = Scene(evidence_interruption_tolerance_seconds=.5)
    s.frame("B",2.,row); s.sample("B","b",2.,vectors(4))
    s.frame("B",2.1,row,blockers=[((105,20,140,90), .8)])
    assert s.g._tracks["b"].evidence is None
    with pytest.raises(ValueError):
        Scene(evidence_interruption_tolerance_seconds=3.)


def test_abrupt_local_change_voids_earlier_evidence_and_only_a_differ_disagreement_ends_the_track():
    s = Scene()
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",2.,[(1,"b",None)]); s.sample("B","b",2.,vectors(4))
    s.g.void_evidence("B","b",2.)
    assert s.query("B","b",2.1,first=2.) is False
    s.frame("B",2.5,[(1,"b",None)]); s.g.collect([("B","b",2.5,vectors(4),2.)])
    assert s.query("B","b",2.6,first=2.) is False
    s.g.collect([("B","b",2.5,vectors(4),2.3)])
    assert s.query("B","b",2.6,first=2.) == "P001"

    s = Scene()
    s.frame("A",1.,[(1,"a","P077")]); s.sample("A","a",1.,vectors(7)); s.save("a")
    for t, axis, doubted, ended in [(2.,5,False,False),(3.,7,True,False),(4.,5,True,True)]:
        if doubted:
            s.g.void_evidence("A","a",t-.5)
        s.frame("A",t,[(1,"a","P077")]); s.sample("A","a",t,vectors(axis)); s.save("a")
        assert s.g.drain_discontinuities() == ({("A","a")} if ended else set())
    assert len(s.saved["P077"]["templates"]) == 1


@pytest.mark.parametrize("axis,kept", [(7,True),(5,False)])
def test_number_bound_by_place_ends_when_its_first_clean_cohort_contradicts_the_owner(axis, kept):
    s = Scene()
    s.frame("A",1.,[(1,"a","P077")]); s.sample("A","a",1.,vectors(7)); s.save("a")
    s.frame("A",2.,[])
    # A new local track took the number because it stands in the same place.
    s.frame("A",3.,[(2,"b","P077")]); s.g.doubt("A","b")
    s.g.doubt("B","b")
    s.sample("A","b",3.,vectors(axis)); s.save("b")
    assert s.g.drain_discontinuities() == (set() if kept else {("A","b")})
    check, = s.g.drain_checks()
    assert check == dict(kind="doubt",camera="A",segment="b",id="P077",score=pytest.approx(float(kept)),kept=kept,
                         first_clean=0.,collected=0.,encoded=0.)
    # The check is made once. Later cohorts follow the ordinary sticky rule.
    s.frame("A",4.,[(2,"b","P077")]); s.sample("A","b",4.,vectors(4)); s.save("b")
    assert s.g.drain_checks() == []


def test_number_that_sat_on_the_wrong_person_no_longer_rules_out_its_neighbors():
    s = Scene(late_merge=True)
    s.frame("A",1.,[(1,"a","P001"),(2,"b",None)]); s.sample("A","a",1.,vectors(4)); s.save("a")
    s.frame("A",1.6,[(1,"a","P001"),(2,"b",None)])
    assert "P001" in s.g._tracks["b"].excluded
    # P001 had been carried onto a passer-by. The person beside it is its owner.
    s.g.mistaken("B","a")
    assert "a" in s.g._tracks
    s.g.mistaken("A","a")
    assert "a" not in s.g._tracks and not s.g._tracks["b"].excluded and not s.g._tracks["b"].companions
    s.frame("A",61.,[(2,"b",None)])
    s.frame("A",62.,[(2,"b","P002")]); s.sample("A","b",62.,vectors(4)); s.save("b")
    assert s.g.late_candidate("A","b",set()) == "P001" and "P002" not in s.saved


def test_track_forgets_its_neighbors_after_an_abrupt_change_or_when_it_takes_their_number():
    for reason in ("changed","renumbered"):
        s = Scene(late_merge=True)
        s.frame("A",1.,[(1,"a","P001"),(2,"b",None)])
        s.frame("A",1.6,[(1,"a","P001"),(2,"b",None),(3,"c","P002")])
        track = s.g._tracks["b"]
        assert track.excluded == {"P001"} and set(track.companions) == {"P002"}
        if reason == "changed":
            s.g.void_evidence("A","b",1.6)
            assert not track.excluded and not track.companions
        else:
            s.frame("A",1.7,[(2,"b","P001")])
            assert not track.excluded and set(track.companions) == {"P002"}


def test_number_another_camera_shows_on_somebody_else_is_not_a_late_match():
    s = Scene(late_merge=True)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",62.,[(1,"b","P002")]); s.sample("B","b",62.,vectors(4)); s.save("b")
    assert s.g.late_candidate("B","b",set()) == "P001"
    # Only the track's own camera and another number count.
    s.g.exclude("A","b","P001"); s.g.exclude("B","b","P002"); s.g.exclude("B","missing","P001")
    assert s.g.late_candidate("B","b",set()) == "P001" and s.g._tracks["b"].excluded == set()
    s.g.exclude("B","b","P001")
    assert s.g.late_candidate("B","b",set()) is None and not s.saved
    # With nobody left to resemble, the next cohort enrolls the track as a new person.
    s.frame("B",63.,[(1,"b","P002")]); s.sample("B","b",63.,vectors(4)); s.save("b")
    assert np.array_equal(s.saved["P002"]["anchor"],vectors(4)[0]) and s.g.drain_settled() == {("B","b")}


def test_number_that_sat_on_the_wrong_person_no_longer_rules_out_tracks_of_other_cameras():
    s = Scene(late_merge=True)
    s.frame("A",1.,[(1,"a","P001")]); s.sample("A","a",1.,vectors(4)); s.save("a")
    s.frame("B",1.,[(1,"b",None)])
    s.g.exclude("B","b","P001")
    assert s.g._tracks["b"].excluded == {"P001"}
    s.g.mistaken("A","a")
    assert s.g._tracks["b"].excluded == set()



def near(axis, other, similarity, third=None, share=0.):
    """Three views of somebody who looks ``similarity`` like the person on ``axis``."""
    items = np.zeros((3, 1024), dtype=np.float32)
    items[:, axis], items[:, other] = similarity, share or (1 - similarity ** 2) ** .5
    if third is not None:
        items[:, third] = (1 - similarity ** 2 - share ** 2) ** .5
    return items


# Seen halfway between two records that are 0.9 alike, a person scores 0.975 on both.
BETWEEN = near(4, 5, .9747)


def twins(alike=.9, **settings):
    """P001 and P002 are two gallery records of one person."""
    s = Scene(late_merge=True, duplicate_min_similarity=.85, **settings)
    s.g.restore([("P001","A",1.,vectors(4)),("P002","A",1.,near(4,5,alike))],0.)
    return s


def late(s, t=62., key="b", gid="P003", cohort=BETWEEN, cam="B"):
    """A track numbered at its deadline gets its clean cohort."""
    s.frame(cam,t,[(1,key,gid)]); s.sample(cam,key,t,cohort); s.save(key)
    return s.g.drain_checks()


def test_two_records_of_one_person_are_joined_when_a_clean_cohort_matches_both():
    s = twins()
    joined, verdict = late(s)
    assert joined == dict(kind="joined",camera="B",segment="b",id="P001",was="P002",alike=pytest.approx(.9,abs=1e-3))
    assert (verdict["verdict"], verdict["state"], verdict["top"]) == ("is P001", "MATCHED", [["P001", pytest.approx(.975,abs=1e-3)]])
    assert s.g.drain_joined() == [("P002","P001")] and s.g.enrolled("P001") and not s.g.enrolled("P002")
    assert s.g.late_candidate("B","b",set()) == "P001" and not s.g.drain_settled()
    # The record that is kept has learned what the other one knew, and is saved. Its first appearance stays.
    kept = s.saved["P001"]
    assert set(s.saved) == {"P001"} and np.array_equal(kept["anchor"],vectors(4)[0])
    assert any(np.allclose(view,near(4,5,.9)[0]) for view in kept["templates"])
    s.g.adopt("B","b","P001")
    s.frame("B",62.1,[(1,"b","P001")]); s.save("b")
    assert set(s.saved) == {"P001"} and s.g._coordinator._owners["B","b"] == "P001"
    # Without the setting the two records stay, and the person waits and is enrolled a third time.
    s = twins()
    s.g._twin = None
    assert [check["verdict"] for check in late(s)] == ["unclear"] and s.g.drain_joined() == []
    assert [check["verdict"] for check in late(s, 68.5)] == ["new after waiting"] and "P003" in s.saved


def test_two_records_of_one_person_are_joined_before_the_deadline_as_well():
    s = twins()
    s.frame("B",2.,[(1,"b",None)]); s.sample("B","b",2.,BETWEEN)
    assert s.query("B","b",2.1) == "P001"
    assert s.g.drain_joined() == [("P002","P001")] and [check["kind"] for check in s.g.drain_checks()] == ["joined"]
    # The match is granted once and stays valid on the next frame.
    assert s.query("B","b",2.2) == "P001" and s.g.drain_joined() == []


def test_number_a_track_holds_in_view_is_the_one_that_is_kept():
    s = twins()
    s.frame("A",61.9,[(1,"a","P002")])
    assert [check.get("was") for check in late(s)] == ["P001", None]
    assert s.g.drain_joined() == [("P001","P002")] and s.g.late_candidate("B","b",set()) == "P002"
    assert s.g._tracks["a"].gid == "P002" and s.g._coordinator._owners["A","a"] == "P002"


def weak_views():
    """Crops that agree with each other and whose average matches both records, while no single crop does."""
    between = BETWEEN[0] * .9028
    between[6] = (1 - .9028 ** 2) ** .5
    items = np.stack([between * .91] * 3)
    for n in range(3):
        items[n, 10 + n] = (1 - .91 ** 2) ** .5
    return items


@pytest.mark.parametrize("reason", ["unlike","third","together","beside","relative","both","unchecked","here","rival","weak"])
def test_records_stay_apart_when_they_may_be_two_people(reason):
    s = twins(alike=.8 if reason == "unlike" else .9)
    cohort = near(4, 5, .9487) if reason == "unlike" else weak_views() if reason == "weak" else BETWEEN
    if reason == "relative":
        # A third record of the same person, which this cohort resembles less, and which the track stood beside.
        s.g.restore([("P009","A",1.,near(4,7,.86))],0.)
        s.frame("B",3.,[(1,"b",None),(2,"y","P009")]); s.frame("B",3.6,[(1,"b",None),(2,"y","P009")])
    if reason == "third":
        # A third person the cohort also resembles, who is not alike the first record.
        s.g.restore([("P009","A",1.,near(4,5,.84,third=6,share=.5))],0.)
    if reason == "together":
        # The two numbers stood side by side in one view.
        s.frame("A",3.,[(1,"x","P001"),(2,"y","P002")]); s.frame("A",3.6,[(1,"x","P001"),(2,"y","P002")])
        s.frame("A",4.,[])
        assert s.g._distinct == {frozenset(("P001","P002"))}
    if reason == "beside":
        # This track stood beside one of them.
        s.frame("B",3.,[(1,"b",None),(2,"y","P002")]); s.frame("B",3.6,[(1,"b",None),(2,"y","P002")])
    if reason == "both":
        s.frame("A",61.9,[(1,"x","P001"),(2,"y","P002")])
    if reason == "unchecked":
        # The track that holds one of them took it by place and has not been checked.
        s.frame("A",61.9,[(1,"x","P002")],unverified=["x"]); s.g.doubt("A","x")
    if reason == "here":
        # One of them stands elsewhere in the track's own view.
        s.frame("B",61.9,[(1,"b","P003"),(2,"y","P002")])
        s.frame("B",62.,[(1,"b","P003"),(2,"y","P002")]); s.sample("B","b",62.,cohort); s.save("b")
        checks = s.g.drain_checks()
    elif reason == "rival":
        # Another track in the same view waits with the same appearance: there may be two people.
        s.frame("B",62.,[(1,"b","P003"),(2,"w",None)])
        s.sample("B","b",62.,cohort); s.sample("B","w",62.,cohort); s.save("b")
        checks = s.g.drain_checks()
    else:
        checks = late(s, cohort=cohort)
    assert [check["kind"] for check in checks] == ["first_cohort"] and s.g.drain_joined() == []
    assert s.g.enrolled("P001") and s.g.enrolled("P002") and s.g.late_candidate("B","b",set()) is None
    assert checks[0]["verdict"] == "unclear"
    assert checks[0]["state"] == ("UNRESOLVED_CONFLICT" if reason == "rival" else "UNRESOLVED_AMBIGUOUS")


@pytest.mark.parametrize("later", ["clearer", "nothing", "never"])
def test_view_that_resembles_nobody_does_not_end_a_wait_that_has_begun(later):
    s = Scene(late_merge=True, duplicate_min_similarity=.85)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    if later == "never":
        # Somebody who never resembled a known person is a new person at once, as before.
        assert [check["verdict"] for check in late(s, cohort=near(4, 5, .77))] == ["new"] and "P003" in s.saved
        return
    # The first view resembles a known person, 0.81. The next one, 0.77, resembles nobody.
    assert [check["verdict"] for check in late(s, cohort=near(4, 5, .81))] == ["unclear"]
    check, = late(s, 64., cohort=near(4, 5, .77))
    assert (check["verdict"], check["state"]) == ("unclear", "UNRESOLVED_RECOVERY") and not s.saved
    if later == "clearer":
        # It was the least typical view of that person.
        assert [check["verdict"] for check in late(s, 66., cohort=vectors(4))] == ["is P001"] and not s.saved
    else:
        assert [check["verdict"] for check in late(s, 67.9, cohort=near(4, 5, .77))] == ["unclear"] and not s.saved
        assert [check["verdict"] for check in late(s, 68., cohort=near(4, 5, .77))] == ["new after waiting"]
        assert "P003" in s.saved and s.g.drain_settled() == {("B","b")}


# Seen halfway between two records that are only 0.8 alike, a person scores 0.949 on both.
APART = near(4, 5, .9487)


def test_records_unlike_each_other_are_joined_once_every_cohort_of_a_track_matched_both_for_six_seconds():
    s = twins(alike=.8)
    for t in (62., 65., 67.9):
        check, = late(s, t, cohort=APART)
        assert (check["verdict"], check["state"]) == ("unclear", "UNRESOLVED_AMBIGUOUS") and s.g.drain_joined() == []
    joined, verdict = late(s, 68., cohort=APART)
    assert joined == dict(kind="joined",camera="B",segment="b",id="P001",was="P002",alike=pytest.approx(.8,abs=1e-3),
                          cohort=pytest.approx(.949,abs=1e-3),seconds=6.)
    assert verdict["verdict"] == "is P001" and s.g.drain_joined() == [("P002","P001")]
    assert s.g.late_candidate("B","b",set()) == "P001" and set(s.saved) == {"P001"}


def test_records_unlike_each_other_are_joined_before_the_deadline_as_well():
    s = twins(alike=.8)
    for t in (2., 5.):
        s.frame("B",t,[(1,"b",None)]); s.sample("B","b",t,APART)
        assert not s.query("B","b",t+.1) and not s.query("B","b",t+2.9) and s.g.drain_joined() == []
    s.frame("B",8.,[(1,"b",None)]); s.sample("B","b",8.,APART)
    assert s.query("B","b",8.1) == "P001" and s.g.drain_joined() == [("P002","P001")]


@pytest.mark.parametrize("reason", ["weaker","changed","other","together"])
def test_records_unlike_each_other_stay_apart_until_one_person_has_matched_both_all_the_time(reason):
    s = twins(alike=.8)
    cohorts = {62.:APART, 65.:APART, 68.:APART}
    if reason == "weaker":
        # One cohort resembles the second record less, though the matcher still cannot choose.
        cohorts[65.], cohorts[71.] = near(4, 5, .9, third=6, share=.2), APART
    if reason == "other":
        # A third record, and from then on the cohorts match the first and the third.
        s.g.restore([("P009","A",1.,near(4,7,.8))],0.)
        cohorts[65.] = cohorts[68.] = cohorts[71.] = near(4, 7, .9487)
    if reason == "together":
        s.frame("A",3.,[(1,"x","P001"),(2,"y","P002")]); s.frame("A",3.6,[(1,"x","P001"),(2,"y","P002")])
        s.frame("A",4.,[])
    for t, cohort in cohorts.items():
        if reason == "changed" and t == 65.:
            # The person in the box looks different all at once: the tracker may have moved to somebody else.
            s.g.void_evidence("B","b",63.)
        checks = late(s, t, cohort=cohort)
        if reason == "other" and t == 71.:
            assert [check.get("was") for check in checks] == ["P009", None]
            assert s.g.drain_joined() == [("P009","P001")] and s.g.enrolled("P002")
        else:
            assert [check["kind"] for check in checks] == ["first_cohort"] and s.g.drain_joined() == []
            assert checks[0]["state"] == "UNRESOLVED_AMBIGUOUS"
    if reason in ("weaker", "changed"):
        # Six seconds after the count started again.
        again = 74. if reason == "weaker" else 71.
        assert [check.get("was") for check in late(s, again, cohort=APART)] == ["P002", None]
    assert s.g.enrolled("P001") and s.g.enrolled("P002") == (reason in ("other", "together"))


def test_joined_record_is_where_and_when_either_number_was_last_seen():
    for when, live in ((5.,False),(.5,False),(5.,True)):
        s = Scene(late_merge=True, duplicate_min_similarity=.85)
        if live:
            s.frame("A",1.,[(1,"a","P001")]); s.sample("A","a",1.,vectors(4)); s.save("a")
            s.frame("A",2.,[])
        else:
            s.g.restore([("P001","A",1.,vectors(4))],0.)
        s.g.restore([("P002","B",when,near(4,5,.9))],0.)
        late(s, cam="A", key="c")
        record = s.g._coordinator._records["P001"]
        assert s.g.drain_joined() == [("P002","P001")]
        assert (record["last_seen"]["camera_id"], record["last_seen"]["timestamp"]) == (("B",5.) if when == 5. else ("A",1.))
        # A record that was seen in this run obeys the travel rules. One known only from earlier runs does not.
        assert record["restored"] is not live


def test_joining_moves_what_was_known_about_the_number_that_is_given_up():
    s = twins()
    # P005 was seen beside P002, a waiting track was told apart from P002, and a track that just left held P002.
    s.frame("A",3.,[(1,"x","P005"),(2,"y","P002")]); s.frame("A",3.6,[(1,"x","P005"),(2,"y","P002")])
    s.frame("A",60.,[(1,"x","P005"),(3,"w",None)])
    s.g.exclude("A","w","P002")
    assert s.g._distinct == {frozenset(("P005","P002"))} and "y" in s.g._tracks
    late(s)
    assert s.g.drain_joined() == [("P002","P001")]
    assert s.g._distinct == {frozenset(("P005","P001"))}
    assert s.g._tracks["w"].excluded == {"P001"} and s.g._tracks["x"].excluded == {"P001"}
    assert "y" not in s.g._tracks and "P002" not in s.g._coordinator._owners.values() and "P002" not in s.g._known
    # A number that is forgotten, or that sat on the wrong person, takes its pairs along.
    s.g.forget({"P005"})
    assert s.g._distinct == set()


def test_no_second_record_is_made_for_somebody_who_looks_like_a_known_person():
    # Ambiguous between two people who stood side by side: after waiting, the number still gets no record.
    s = twins(alike=.8)
    s.frame("A",3.,[(1,"x","P001"),(2,"y","P002")]); s.frame("A",3.6,[(1,"x","P001"),(2,"y","P002")])
    s.frame("A",4.,[])
    cohort = near(4, 5, .9487)
    assert [check["verdict"] for check in late(s, cohort=cohort)] == ["unclear"]
    assert [check["verdict"] for check in late(s, 65., cohort=cohort)] == ["unclear"]
    held, = late(s, 68.5, cohort=cohort)
    assert held["verdict"] in ("like P001", "like P002") and not s.saved and not s.g.drain_settled()
    # A clearer cohort later is still matched.
    assert [check["verdict"] for check in late(s, 70., cohort=vectors(4))] == ["is P001"]
    # The known person stands elsewhere in this view: no record at once, and none later.
    s = Scene(late_merge=True, duplicate_min_similarity=.85)
    s.frame("A",1.,[(1,"a","P001")]); s.sample("A","a",1.,vectors(4)); s.save("a")
    s.frame("A",62.,[(1,"a","P001"),(2,"b","P002")]); s.sample("A","b",62.,vectors(4)); s.save("b")
    check = s.g.drain_checks()[-1]
    assert (check["verdict"], check["barred"]) == ("like P001", ["P001"]) and set(s.saved) == {"P001"}
    # Half a second side by side proves two people: now the lookalike is enrolled.
    s.frame("A",62.6,[(1,"a","P001"),(2,"b","P002")])
    s.frame("A",63.,[(1,"a","P001"),(2,"b","P002")]); s.sample("A","b",63.,vectors(4)); s.save("b")
    assert s.g.drain_checks()[-1]["verdict"] == "new" and set(s.saved) == {"P001","P002"}
    assert s.g._distinct == {frozenset(("P001","P002"))}
    # Somebody who resembles two known people a little, 0.84 each, is enrolled after waiting as before.
    s = twins(alike=.5)
    for t, verdict in ((62.,"unclear"),(68.5,"new after waiting")):
        assert [check["verdict"] for check in late(s, t, cohort=near(4,5,.84,third=6,share=.485))] == [verdict]
    assert "P003" in s.saved and s.g.drain_joined() == []


def test_duplicate_setting_is_checked():
    for value in (True, "0.9", .5, 1.2):
        with pytest.raises(ValueError):
            Scene(duplicate_min_similarity=value)
    assert Scene(duplicate_min_similarity=.82).g._twin == .82 and Scene().g._twin is None


def test_number_taken_by_place_tells_nobody_apart_until_it_is_checked():
    s = Scene(late_merge=True, duplicate_min_similarity=.85)
    s.frame("A",1.,[(1,"a","P001")]); s.sample("A","a",1.,vectors(4)); s.save("a")
    assert s.g.drain_confirmed() == [("A","a")]
    s.frame("A",2.,[])
    # A new local track took P001 by place. Somebody stands beside it.
    s.frame("A",3.,[(2,"c","P001"),(3,"b","P007")],unverified=["c"]); s.g.doubt("A","c")
    s.frame("A",3.3,[(2,"c","P001"),(3,"b","P007")])
    s.frame("A",3.6,[(2,"c","P001"),(3,"b","P007")])
    assert not s.g._tracks["b"].excluded and not s.g._tracks["b"].companions and not s.g._distinct
    assert s.g.drain_confirmed() == []
    # Its clean cohort resembles the owner: from now on it counts, with whom it stood beside meanwhile.
    s.sample("A","c",3.6,vectors(4)); s.save("c")
    assert s.g.drain_confirmed() == [("A","c")] and s.g._distinct == {frozenset(("P001","P007"))}
    s.frame("A",3.7,[(2,"c","P001"),(3,"b","P007")])
    s.frame("A",4.3,[(2,"c","P001"),(3,"b","P007")])
    assert s.g._tracks["b"].excluded == {"P001"} and s.g._distinct == {frozenset(("P001","P007"))}
    # Had the number sat on the wrong person after all, nothing it stood beside would count.
    s.g.mistaken("A","c")
    assert s.g._distinct == set()
    # A cohort that contradicts the owner confirms nothing.
    s = Scene()
    s.frame("A",1.,[(1,"a","P001")]); s.sample("A","a",1.,vectors(4)); s.save("a")
    s.frame("A",3.,[(2,"c","P001")],unverified=["c"]); s.g.doubt("A","c")
    s.sample("A","c",3.,vectors(5)); s.save("c")
    assert s.g.drain_confirmed() == [] and s.g.drain_discontinuities() == {("A","c")}


def test_track_told_apart_by_the_other_camera_stays_another_person_after_it_is_enrolled():
    s = Scene(late_merge=True, duplicate_min_similarity=.85)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",62.,[(1,"b","P002")])
    s.g.exclude("B","b","P001")
    assert s.g._distinct == {frozenset(("P001","P002"))}
    # Told apart, the lookalike is enrolled as a new person.
    s.sample("B","b",62.,near(4,5,.9)); s.save("b")
    assert s.g.drain_checks()[-1]["verdict"] == "new" and s.g.enrolled("P002")
    s.frame("B",63.,[])
    # A later cohort that matches both records does not make them one person.
    check, = late(s, 70., key="c", cam="A")
    assert check["verdict"] == "unclear" and s.g.drain_joined() == [] and s.g.enrolled("P002")
    # A number taken by place and not yet checked says nothing about who its owner is not.
    s = Scene(late_merge=True, duplicate_min_similarity=.85)
    s.g.restore([("P001","A",1.,vectors(4))],0.)
    s.frame("B",62.,[(1,"b","P002")],unverified=["b"]); s.g.doubt("B","b")
    s.g.exclude("B","b","P001")
    assert s.g._tracks["b"].excluded == {"P001"} and s.g._distinct == set()


def test_record_that_once_learned_a_view_of_somebody_else_is_not_joined_with_that_person():
    s = Scene(late_merge=True, duplicate_min_similarity=.85)
    # P001 first looked like nobody else. Later it learned a view that resembles P002.
    s.g.restore([("P001","A",1.,vectors(4)),("P002","A",1.,vectors(5)),("P001","A",2.,near(5,6,.95))],0.)
    assert s.g._alike("P001","P002") == pytest.approx(0.) and s.g._alike("P002","P001") == pytest.approx(0.)
    check, = late(s, cohort=near(5,6,.97))
    assert (check["verdict"], check["state"]) == ("unclear", "UNRESOLVED_AMBIGUOUS") and s.g.drain_joined() == []


def test_track_that_left_with_the_number_given_up_does_not_write_its_record_back():
    s = twins()
    s.frame("A",60.,[(2,"y","P002")]); s.sample("A","y",60.,near(4,5,.9))
    s.frame("A",61.,[])
    # Its last cohort is processed in the same step in which the two records are joined.
    s.frame("B",62.,[(1,"b","P003")]); s.sample("B","b",62.,BETWEEN)
    s.save("b","y")
    assert s.g.drain_joined() == [("P002","P001")] and not s.g.enrolled("P002") and set(s.saved) == {"P001"}
