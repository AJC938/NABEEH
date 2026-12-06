"""A live box too small to be a person in the room is not a detection."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import config
from src.live import tracking


# xyxy, track, confidence, class
BILLBOARD = [530., 381., 546., 408., 1., .9, 0.]
BANNER = [91., 321., 161., 376., 2., .9, 0.]
SEATED = [477., 371., 714., 506., 3., .9, 0.]
SLIVER = [0., 133., 25., 520., 4., .9, 0.]
LYING = [300., 480., 450., 530., 5., .9, 0.]


def tracker(rows, smallest):
    live = object.__new__(tracking._LocalYoloTracker)
    live.model = SimpleNamespace(track=lambda image, **options: [
        SimpleNamespace(boxes=SimpleNamespace(id=object(), data=np.array(rows)))])
    live.imgsz, live.conf, live.tracker_path, live.device, live._counter = 960, .1, "tracker.yaml", "cpu", 0
    live.min_side = smallest
    return live


def test_box_smaller_than_a_person_in_the_room_is_left_out():
    rows = [BILLBOARD, BANNER, SEATED, SLIVER, LYING]
    found = tracker(rows, 80.).update(np.zeros((540, 960, 3), np.uint8))
    # A person cut by the frame edge is narrow and one on the floor is low: the longer side counts.
    assert [(item.track_id, item.cls) for item in found] == [(3, "person"), (4, "person"), (5, "person")]
    assert found[0].box == tuple(SEATED[:4]) and found[0].conf == .9
    # The limit itself is a person. Without a limit every box stays.
    assert [item.track_id for item in tracker([[0., 0., 80., 10., 6., .9, 0.]], 80.).update(None)] == [6]
    assert [item.track_id for item in tracker(rows, 0.).update(None)] == [1, 2, 3, 4, 5]


def test_live_cameras_use_the_limit_measured_in_the_room(monkeypatch):
    settings = config.load("thresholds")["pipeline"]
    assert settings["live_min_person_side"] == 80
    made = {}

    class Model:
        def __init__(self, path):
            made["model"] = path

        def add_callback(self, *args):
            pass

    import ultralytics
    import ultralytics.trackers
    monkeypatch.setattr(ultralytics, "YOLO", Model)
    monkeypatch.setattr(ultralytics.trackers, "register_tracker", lambda *args, **options: None)
    # The model file itself is not needed here.
    monkeypatch.setattr(config, "project_path", lambda path: Path(__file__))
    assert tracking._LocalYoloTracker("CAM_A").min_side == 80.
    for wrong, limit in ((-1, None), (float("nan"), None), (float("inf"), None), (None, 0.)):
        changed = dict(settings)
        changed.pop("live_min_person_side")
        if wrong is not None:
            changed["live_min_person_side"] = wrong
        monkeypatch.setattr(config, "load", lambda name, changed=changed: {"pipeline": changed})
        if limit is None:
            with pytest.raises(ValueError):
                tracking._LocalYoloTracker("CAM_A")
        else:
            assert tracking._LocalYoloTracker("CAM_A").min_side == limit
