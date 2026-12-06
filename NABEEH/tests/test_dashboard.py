"""Checks of the monitoring-wall pictures (src/dashboard/overlays.py) on made-up data.

Usage: python -m tests.test_dashboard      (plain asserts; also runs under pytest)
No Streamlit, no video: a grey frame and an in-memory database.
"""
from datetime import date

import numpy as np

from src.dashboard import recordings
from src.dashboard.overlays import MODES, ChildTimeline, Scene, frame_index, render
from src.features.view import load_clocks
from src.features.zones import Zone
from tests.test_features import made_up_db

SQUARE = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.float32)


def made_up_scene(alerts: list[dict] | None = None) -> Scene:
    # person 1 (a child from t=0.5) inside both zones; person 2 an adult; bag 3
    con = made_up_db([(1, f, 180, 100, 220, 200) for f in range(12)] + [(2, 10, 500, 100, 540, 250),
                     (3, 10, 600, 200, 620, 220)])
    con.execute("UPDATE tracks SET class = 'bag' WHERE track_id = 3")
    zones = {"density": {"cam09": [Zone("cam09_density_1", "cam09", "density", SQUARE, "hall")]},
             "hazard": {"cam09": [Zone("cam09_hazard_1", "cam09", "hazard", SQUARE, "stairs")]}}
    return Scene(con, load_clocks(con), zones, {"window_s": 1.0, "limits": {"cam09_density_1": {"medium": 1, "high": 2}}},
                 ChildTimeline({("cam09", 1): [(0.5, 0.9)]}), alerts or [], {"cam09": (0.0, 200.0)},
                 {("cam09", 2): {"rank": 1, "score": 0.8, "decision": None}}, ("cam09", 1))


def test_child_timeline_never_early():
    tl = ChildTimeline({("cam09", 1): [(0.5, 0.2), (1.0, 0.9)]})
    assert tl.score("cam09", 1, 0.4) is None and tl.score("cam09", 1, 0.7) == 0.2
    assert tl.score("cam09", 1, 1.0) == 0.9 and tl.score("cam09", 2, 5.0) is None


def test_every_mode_draws():
    alert = {"camera_id": "cam09", "feature": "hazard", "subject": "cam09_hazard_1 P1", "severity": "high",
             "t_raised": 0.5, "t_end": 1.0, "decision": None, "details": {"zone": "cam09_hazard_1", "person": 1}}
    scene = made_up_scene([alert])
    frame = np.full((1080, 1920, 3), 90, np.uint8)
    idx, state = frame_index(scene.clocks["cam09"], 1.0)
    assert (idx, state) == (10, "live")
    for mode in MODES:
        out = render(frame, idx, state, mode, "cam09", "CCTV 09 · Test", scene, 640)
        assert out.shape == (360, 640, 3), mode
        if mode != "normal":
            assert (out[:300] != 90).any(), f"{mode} drew nothing"   # above the label bar: not just grey
    assert frame.mean() == 90                                            # the source frame is not changed


def test_rejected_alerts_are_hidden_and_ended_cameras_dim():
    alert = {"camera_id": "cam09", "t_raised": 0.5, "t_end": 1.0, "decision": "rejected"}
    scene = made_up_scene([alert])
    assert scene.active_alerts("cam09", 0.8) == []
    assert frame_index(scene.clocks["cam09"], 99.0) == (19, "ended")
    out = render(np.full((1080, 1920, 3), 200, np.uint8), 19, "ended", "normal", "cam09", "CCTV 09", scene, 640)
    assert out[100, 100].max() < 100                                     # darkened


def test_recording_days_follow_the_switch():
    # Monday off, Tuesday on, Wednesday still on, looked at on Wednesday (and the clip's own day)
    cam, mon, tue, wed = {}, date(2026, 11, 9), date(2026, 11, 10), date(2026, 11, 11)
    recordings.switch(cam, False, mon)
    assert cam == {} and recordings.days(cam, mon) == []
    recordings.switch(cam, True, tue)
    assert recordings.is_on(cam) and recordings.days(cam, wed) == [tue, wed]
    recordings.switch(cam, False, wed)
    recordings.switch(cam, False, wed)                                   # (off twice changes nothing)
    assert not recordings.is_on(cam) and recordings.days(cam, date(2026, 11, 20)) == [tue, wed]
    assert recordings.days(cam, date(2026, 11, 20), clip_day=date(2026, 9, 26))[0] == date(2026, 9, 26)


def main() -> None:
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"all {len(tests)} dashboard checks passed")


if __name__ == "__main__":
    main()
