from types import SimpleNamespace

import numpy as np
import pytest

from src.live.identity_service import GlobalIdentityService, _Segment
from src.live.reid_models import LiveReIDModels


def segment(cam, key):
    return _Segment((cam, key), 1, ("session", 1), 1.0, (100, 80, 220, 350))


def miss(count):
    return {"reason_code": "keypoints", "required_keypoints": 9, "visible_keypoints": count}


def test_detail_scheduling_is_segment_local_and_budgeted_per_camera():
    service = GlobalIdentityService.__new__(GlobalIdentityService)
    service._detail_pose_retry = True
    a, b = segment("A", "first"), segment("B", "first")
    service._segments = {"A": {1: a}, "B": {1: b}}
    service._last_detail_pose = {"A": -100, "B": -100}
    for person in (a, b):
        person.record_quality(miss(7), 1.0)
        assert not service._detail_pose_tracks(person.key[0], {1}, 1.15)
        person.record_quality(miss(8), 1.2)
    assert service._detail_pose_tracks("A", {1}, 1.4) == {1}
    assert not service._detail_pose_tracks("A", {1}, 1.6)
    assert service._detail_pose_tracks("B", {1}, 1.6) == {1}
    assert not service._detail_pose_tracks("A", {1}, 2.5)  # observations are stale
    a.record_quality(miss(8), 2.6)
    assert not service._detail_pose_tracks("A", {1}, 2.7)
    a.record_quality(miss(8), 2.8)
    service._segments["A"][1] = segment("A", "replacement")
    assert not service._detail_pose_tracks("A", {1}, 3.0)
    b.record_quality(miss(7), 3.0)
    b.record_quality(miss(8), 3.1)
    service._detail_pose_retry = False
    assert not service._detail_pose_tracks("B", {1}, 3.2)


@pytest.mark.parametrize("quality", [{"reason_code": "overlap"}, {"reason_code": "clean"}, miss(6)])
def test_quality_interruption_resets_streak(quality):
    person = segment("B", "first")
    person.record_quality(miss(8), 0.5)
    person.record_quality(quality, 0.7)
    person.record_quality(miss(8), 0.9)
    assert person.near_keypoint_misses == 1


def test_exactly_one_pose_inference_with_full_geometry_and_landmark_checks():
    calls = []
    box = (100, 80, 220, 350)
    points = np.zeros((1, 17, 3), dtype=np.float32)
    points[0, :8] = [150, 180, .9]
    result = SimpleNamespace(boxes=SimpleNamespace(xyxy=np.asarray([box])),
                             keypoints=SimpleNamespace(data=points))

    def predict(frame, *, imgsz, **kwargs):
        calls.append(imgsz)
        return [result]

    models = LiveReIDModels({}, pose_factory=lambda: SimpleNamespace(predict=predict))
    frame = np.random.default_rng(42).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    person = SimpleNamespace(cls="person", track_id=1, box=box, conf=.95)
    assert not models.clean_crops(frame, [person], detail_tracks={2})
    assert not models.clean_crops(frame, [person], detail_tracks={1})
    assert calls == [768, 960]
    assert models.last_crop_diagnostics[1] == miss(8)
    points[0, 8] = [140, 190, .9]
    assert models.clean_crops(frame, [person], detail_tracks={1})[1].visible_keypoints == 9
    blocker = SimpleNamespace(cls="person", track_id=2, box=(150, 85, 240, 340), conf=.3)
    assert not models.clean_crops(frame, [person, blocker], detail_tracks={1})
    assert calls == [768, 960, 960]  # rejected geometry never reaches pose


def test_partial_handoff_uses_real_clipped_upper_body_only():
    box = (-7, 90, 160, 541)
    clipped = (0, 90, 160, 540)
    points = np.zeros((1, 17, 3), dtype=np.float32)
    points[0, [0, 1, 2, 5, 6, 7, 8], :] = [
        (70, 120, .9), (64, 115, .9), (76, 115, .9),
        (40, 165, .9), (105, 165, .9), (30, 240, .9), (113, 250, .9)]
    result = SimpleNamespace(boxes=SimpleNamespace(xyxy=np.array([clipped])),
                             keypoints=SimpleNamespace(data=points))
    model = LiveReIDModels({}, pose_factory=lambda: SimpleNamespace(predict=lambda *a, **kw: [result]))
    image = np.random.default_rng(12).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    target = SimpleNamespace(cls="person", track_id=1, box=box, conf=.90)
    assert not model.clean_crops(image, [target])
    crop = model.clean_crops(image, [target], partial_tracks={1})[1]
    assert crop.bbox == clipped and crop.visible_keypoints == 7
    assert np.array_equal(image[90:540, :160], crop.image)
    other = SimpleNamespace(cls="person", track_id=2, box=(70, 200, 170, 370), conf=.4)
    assert not model.clean_crops(image, [target, other], partial_tracks={1})
    assert model.last_crop_diagnostics[1]["reason_code"] == "overlap"
    for confidence in (.55, .01):
        target.conf = confidence
        assert not model.clean_crops(image, [target], partial_tracks={1})
    target.conf = .9
    points[0, 6, 2] = .3
    assert not model.clean_crops(image, [target], partial_tracks={1})
    points[0, 6, 2] = .9
    result.boxes.xyxy = np.array([clipped, (1, 92, 158, 537)])
    result.keypoints.data = np.repeat(points, 2, axis=0)
    assert not model.clean_crops(image, [target], partial_tracks={1})
    result.boxes.xyxy = np.array([clipped])
    result.keypoints.data = points
    points[0, :, :2] = (70, 120)
    assert not model.clean_crops(image, [target], partial_tracks={1})
