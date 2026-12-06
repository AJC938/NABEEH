"""Checks of the feature building blocks on small made-up data: zones, frame windows, density count,
child score, hazard zone, unaccompanied child.

Usage: python -m tests.test_features      (plain asserts; also runs under pytest)
Uses in-memory databases; data/tracks.db is not touched.
"""
import math
import sqlite3

import numpy as np

from src.alerts.alerts import AlertManager, list_alerts
from src.features.child import ChildScorer, child_score
from src.features.density import count_in_zone, severity
from src.features import limits
from src.features.hazard import Hazard
from src.features.occupancy import Occupancy
from src.features.unaccompanied import Unaccompanied
from src.features.view import CameraClock, View, load_clocks
from src.features.zones import Zone, parse_name
from src.pipeline import db

CHILD_CFG = {"adult_ratio": 0.85, "child_ratio": 0.65, "min_boxes": 10, "min_ref_px": 40, "border_px": 3}
INSTANT = {"min_duration_s": 0, "cooldown_s": 0}    # alert rule: every report raises / extends at once


class FakeChildren:
    """Child source for the checks: these person ids are children, everybody else an adult."""

    def __init__(self, kids: set[int]):
        self.kids = kids

    def update(self, view: View) -> None:
        pass

    def score(self, cam: str, person_id: int) -> float:
        return 1.0 if person_id in self.kids else 0.0


def made_up_db(boxes: list[tuple[int, int, float, float, float, float]], fps: float = 10.0,
               frames: int = 20) -> sqlite3.Connection:
    """One camera 'cam09' (1920x1080); boxes: (track_id, frame, x1, y1, x2, y2), all people."""
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    db.insert_detections(con, [("cam09", tid, f, f / fps, x1, y1, x2, y2, 0.9) for tid, f, x1, y1, x2, y2 in boxes])
    for tid in {b[0] for b in boxes}:
        fs = [b[1] for b in boxes if b[0] == tid]
        db.upsert_track(con, "cam09", tid, "person", min(fs) / fps, max(fs) / fps, False, None)
    db.record_run(con, "cam09", "test", frames, fps, "", 0, "", 0, 1920, 1080)
    return con


def square_zone() -> Zone:
    return Zone("cam09_density_1", "cam09", "density",
                np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.float32))


def test_zone_names_and_contains():
    assert parse_name("cam02_density_1") == ("cam02", "density")
    assert parse_name("cam02_staff_entrance_3") == ("cam02", "staff_entrance")
    for bad in ("cam02_density", "cam02_crowd_1", "density_1"):
        try:
            parse_name(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")
    z = square_zone()
    assert z.contains(200, 200) and z.contains(100, 150) and not z.contains(99, 200) and not z.contains(200, 301)


def test_frame_windows():
    clock = CameraClock(0.0, 30.0, 60)
    assert clock.frames_between(0.5, 1.0) == range(16, 31)       # 0.5 s itself belongs to the window before
    assert clock.frames_between(-math.inf, 0.0) == range(0, 1)
    assert clock.frames_between(1.9, 5.0)[-1] == 59              # clipped to the last frame
    assert len(clock.frames_between(-5.0, -1.0)) == 0            # before the video
    assert clock.frame_at(1.0) == 30 and clock.frame_at(2.5) is None


def test_density_counts_empty_frames_as_zero():
    # frame 10: two people inside, one outside; frame 9: one inside; frames 1-8: nobody
    con = made_up_db([(1, 10, 150, 150, 170, 200), (2, 10, 200, 150, 220, 250), (3, 10, 500, 150, 520, 250),
                      (1, 9, 150, 150, 170, 200)])
    view = View(con, load_clocks(con), now=1.0)
    assert view.frames("cam09", 0.0) == range(1, 11)
    assert math.isclose(count_in_zone(view, square_zone(), 1.0), 3 / 10)
    assert count_in_zone(View(con, load_clocks(con), now=-1.0), square_zone(), 1.0) is None   # no frames yet


def test_density_severity():
    limits = {"medium": 8, "high": 10}
    assert (severity(7.9, limits), severity(8, limits), severity(10, limits)) == (None, "medium", "high")


def test_people_limits_and_their_defaults():
    # the Settings page's limits: own limit first, else the default of that level, else none
    site = {"cameras": {"cam09": {"area": "Hall", "max_people": 4}, "cam10": {"area": "Hall"}, "cam11": {}},
            "groups": {"Hall": {"max_people": 9}, "Empty": {}}, "default_limits": {"camera": 20, "area": 6},
            "main": "cam10"}
    assert (limits.camera_limit(site, "cam09"), limits.camera_limit(site, "cam10")) == (4, 20)
    assert (limits.group_limit(site, "Hall"), limits.group_limit(site, "Empty")) == (9, None)
    assert limits.groups(site) == {"Hall": ["cam09", "cam10"], "Empty": [], limits.NO_GROUP: ["cam11"]}
    assert limits.main_camera(site) == "cam10" and limits.main_camera({"main": "gone", "cameras": {}}) is None
    # a group view's main camera: the group's own choice, else the overall main if it is a member, else the first
    hall = ["cam09", "cam10"]
    assert limits.group_main(site, "Hall", hall) == "cam10" and limits.group_main(site, None, ["cam09", "cam11"]) == "cam09"
    assert limits.group_main({**site, "groups": {"Hall": {"main": "cam09"}}}, "Hall", hall) == "cam09"
    assert limits.group_main({**site, "groups": {"Hall": {"main": "gone"}}}, "Hall", ["cam09"]) == "cam09"
    assert limits.group_main(site, "Empty", []) is None
    points, older = square_zone().points, {"limits": {"cam09_density_2": {"medium": 8, "high": 10}}}
    own = Zone("cam09_density_1", "cam09", "density", points, max_people=3)
    assert limits.zone_limits(own, site, older) == {"max": 3}
    assert limits.zone_limits(Zone("cam09_density_2", "cam09", "density", points), site, older) == {"medium": 8, "high": 10}
    assert limits.zone_limits(Zone("cam09_density_3", "cam09", "density", points), site, older) == {"max": 6}
    assert limits.zone_limits(Zone("cam09_density_3", "cam09", "density", points), {}, {}) is None
    # "no more than 5": 5 is fine, more is not
    assert (severity(5, {"max": 5}), severity(5.1, {"max": 5})) == (None, "high")


def test_occupancy_camera_and_group_limits():
    # 3 people in every frame of the last second
    con = made_up_db([(p, f, 100 * p, 100, 100 * p + 40, 250) for p in (1, 2, 3) for f in range(1, 11)])
    manager = AlertManager(con, {"occupancy": INSTANT})
    occupancy = Occupancy(manager)
    occupancy.camera_max = {"cam09": 2}                                       # 3 > 2: alert
    occupancy.groups = {"Hall": (["cam09", "cam10"], 2), "Big hall": (["cam09"], 3)}   # 3 > 2; 3 is not over 3
    occupancy.update(1.0, View(con, load_clocks(con), now=1.0))
    manager.end_step(1.0)
    raised = {a["subject"]: a["details"] for a in list_alerts(con)}
    assert set(raised) == {"cam09", "group:Hall"}
    assert raised["cam09"]["people"] == 3.0 and raised["group:Hall"]["cameras"] == {"cam09": 3.0}


def test_child_score_scale():
    assert child_score(0.9, CHILD_CFG) == 0.0 and child_score(0.6, CHILD_CFG) == 1.0
    assert math.isclose(child_score(0.75, CHILD_CFG), 0.5)


def test_child_scorer():
    # flat reference: an adult is 200 px tall everywhere. Person 1: 150 px -> ratio 0.75 x12 boxes;
    # person 2: adult x12; person 3: too few boxes; person 4: cut off by the top border (not usable)
    boxes = ([(1, f, 100, 600, 150, 750) for f in range(12)] + [(2, f, 300, 550, 350, 750) for f in range(12)]
             + [(3, f, 500, 650, 550, 750) for f in range(5)] + [(4, f, 700, 0, 750, 100) for f in range(12)])
    con = made_up_db(boxes)
    scorer = ChildScorer(CHILD_CFG, {"cam09": (0.0, 200.0)})
    clocks = load_clocks(con)
    for now in (0.5, 1.1):                        # two steps: boxes are taken in once each
        scorer.update(View(con, clocks, now))
    assert len(scorer.ratios[("cam09", 1)]) == 12
    assert math.isclose(scorer.score("cam09", 1), 0.5) and scorer.score("cam09", 2) == 0.0
    assert scorer.score("cam09", 3) is None and scorer.score("cam09", 4) is None


def test_latest_position():
    # person 1 seen at frames 5 and 8, person 2 only at frame 2 (outside a 0.5 s window at t=1.0)
    con = made_up_db([(1, 5, 0, 0, 10, 50), (1, 8, 20, 0, 30, 60), (2, 2, 0, 0, 10, 10)])
    latest = View(con, load_clocks(con), now=1.0).latest("cam09", 0.5)
    assert list(latest) == [1] and latest[1].frame == 8 and latest[1].foot == (25, 60)


def test_hazard_only_children_inside():
    # child 1 inside the zone, adult 2 inside, child 3 outside
    con = made_up_db([(1, 10, 180, 100, 220, 200), (2, 10, 150, 100, 190, 250), (3, 10, 500, 100, 540, 200)])
    manager = AlertManager(con, {"hazard": INSTANT})
    hazard = Hazard(manager, FakeChildren({1, 3}))
    hazard.zones = {"cam09": [Zone("cam09_hazard_1", "cam09", "hazard", square_zone().points)]}
    hazard.update(1.0, View(con, load_clocks(con), now=1.0))
    manager.end_step(1.0)
    assert [a["subject"] for a in list_alerts(con)] == ["cam09_hazard_1 P1"]


def test_unaccompanied_needs_an_adult_nearby():
    # adult height 200 px everywhere; limit 2 heights = 400 px between foot points.
    # child 1 has adult 2 at 300 px; child 3 has only child 4 (children are no company) and adult 5 at 500 px
    con = made_up_db([(1, 10, 90, 600, 110, 700), (2, 10, 390, 500, 410, 700),
                      (3, 10, 1290, 600, 1310, 700), (4, 10, 1340, 600, 1360, 700), (5, 10, 1790, 500, 1810, 700)])
    manager = AlertManager(con, {"unaccompanied": INSTANT})
    feature = Unaccompanied(manager, FakeChildren({1, 3, 4}))
    feature.refs, feature.max_distance = {"cam09": (0.0, 200.0)}, 2.0
    feature.update(1.0, View(con, load_clocks(con), now=1.0))
    manager.end_step(1.0)
    alerts = {a["subject"]: a["details"]["nearest_adult_heights"] for a in list_alerts(con)}
    assert alerts == {"P3": 2.5, "P4": 2.2}


def main() -> None:
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"all {len(tests)} feature checks passed")


if __name__ == "__main__":
    main()
