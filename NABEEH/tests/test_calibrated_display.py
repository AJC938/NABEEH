from types import SimpleNamespace

import numpy as np

from src import config
from src.live.calibrated_display import CalibratedDisplay, landmark_gradient
from src.live import tracking


def scene():
    image = np.random.default_rng(14).integers(0, 256, (160, 260, 3), dtype=np.uint8)
    locations = [(5, 15, 27, 36), (215, 15, 240, 34), (5, 125, 25, 146)]
    marks = [dict(box=box, gradient=landmark_gradient(image, box)) for box in locations]
    display = CalibratedDisplay(dict(size=[260, 160], display_box=[100, 65, 190, 140],
                                     max_person_height=52, landmarks=marks))
    return image, display


def test_only_small_contained_boxes_in_the_recognized_view_are_excluded():
    image, display = scene()
    rows = np.array([[105, 70, 130, 110, .75, 0], [110, 10, 140, 150, .95, 0],
                     [170, 75, 205, 135, .25, 0], [110, 70, 140, 133, .85, 0]])
    assert display.keep_indices(rows, image).tolist() == [1, 2, 3]
    assert display.keep_indices(rows, np.roll(image, 6, axis=1)).tolist() == [0, 1, 2, 3]
    assert display.keep_indices(rows, image[:, :-1]).tolist() == [0, 1, 2, 3]
    # The mandatory window landmark disappears when the view is obscured.
    image[15:36, 5:27] = 0
    assert display.keep_indices(rows, image).tolist() == [0, 1, 2, 3]


def test_camera_calibration_and_tracker_source_indices(monkeypatch):
    settings = config.load("thresholds")["pipeline"]["live_display_calibrations"]
    assert "CAM_A" in settings and "CAM_B" not in settings
    with monkeypatch.context() as patch:
        patch.setattr(tracking, "_LocalYoloTracker", lambda camera_id: camera_id)
        assert tracking._default_tracker_factory("CAM_A") == "CAM_A"
        assert tracking._default_tracker_factory("CAM_B") == "CAM_B"
    image, display = scene()
    rows = np.array([[105, 70, 130, 110, .75, 0], [10, 10, 55, 66, .32, 0],
                     [170, 70, 230, 149, .95, 0]])

    class Boxes:
        def __init__(self, data):
            self.data = data

        def __getitem__(self, indices):
            return Boxes(self.data[indices])

    def update(boxes, frame, *, feats):
        assert np.array_equal(boxes.data, rows[1:])
        assert feats.tolist() == [1, 2]
        # Confirm the final detection. Its original source index is 2.
        return np.array([[170, 70, 230, 149, 1, .95, 0, 1]])

    tracker = SimpleNamespace(update=update)
    owner = tracking._LocalYoloTracker.__new__(tracking._LocalYoloTracker)
    owner._display_filter = display
    owner._capture_raw_tracking_evidence(SimpleNamespace(trackers=[tracker]))
    tracks = tracker.update(Boxes(rows), image, feats=np.arange(len(rows)))
    assert tracks[0, -1] == 2
    assert [box.box for box in owner._occlusion_blockers] == [tuple(rows[1, :4])]
