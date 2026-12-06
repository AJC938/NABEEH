"""Optional skeletons stay on their own pixels and cannot alter person identity."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.live.model_lock import GPU_EXECUTION_LOCK
from src.live.system import LiveCameraSystem
from src.live.tracking import LiveTrackingWorker
from src.live.visible_pose import VisiblePose, match_keypoints


def person(track=1, box=(10, 10, 40, 80)):
    return SimpleNamespace(cls="person", track_id=track, box=box, conf=.9)


def points(x=20):
    return tuple((float(x), 30., .9) for _ in range(17))


def frame(sequence=1, generation="first"):
    image = np.full((90, 100, 3), sequence, np.uint8)
    image.setflags(write=False)
    return SimpleNamespace(sequence=sequence, generation=generation, connection_id=1,
                           captured_at=time.monotonic(), image=image)


def until(condition):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(.005)
    raise AssertionError("Worker did not publish the expected fixture result")


class Identity:
    def submit(self, camera, snapshot, detections):
        return {d.track_id: {"state": "MATCHED", "global_id": "P007", "segment": "same-person"}
                for d in detections}
    def reset(self): pass
    def stop(self, timeout=0): return True


def test_matching_is_immutable_one_to_one_and_rejects_ambiguous_bodies():
    detections = [person(), person(2, (50, 10, 80, 80))]
    boxes = np.array([d.box for d in detections])
    keypoints = np.array([points(20), points(60)])
    keypoints[0, 0, 0] = -10
    matched = match_keypoints(detections, boxes, keypoints, (100, 90))
    assert set(matched) == {1, 2} and matched[1][0][2] == 0
    assert matched[2][0] == (60., 30., .9)
    keypoints[:] = 0
    assert matched[2][0] == (60., 30., .9)
    with pytest.raises(TypeError):
        matched[2][0][0] = 0
    assert match_keypoints([person(), person()], boxes, np.array([points(), points()]), (100, 90)) == {}
    assert match_keypoints([person()], np.array([person().box, person().box]),
                           np.array([points(), points()]), (100, 90)) == {}
    assert match_keypoints([person()], boxes, np.zeros((2, 16, 3)), (100, 90)) == {}
    face_only = np.array([points()])
    face_only[:, 5:, 2] = .1
    assert match_keypoints([person()], boxes[:1], face_only, (100, 90)) == {}


def test_visible_model_inference_and_cpu_transfer_share_gpu_slot_without_changing_source():
    calls = []
    class Tensor:
        def __init__(self, data): self.data = data
        def detach(self): return self
        def cpu(self):
            assert GPU_EXECUTION_LOCK._owner == threading.get_ident()
            calls.append("transfer")
            return self.data
    class Model:
        task = "pose"
        def predict(self, image, **kwargs):
            assert GPU_EXECUTION_LOCK._owner == threading.get_ident()
            assert kwargs["imgsz"] == 640
            image[:] = 0
            calls.append("predict")
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor(np.array([person().box]))),
                                    keypoints=SimpleNamespace(data=Tensor(np.array([points()]))))]
    model = VisiblePose({"sentry_root": "/fixture"}, model_factory=Model)
    source = frame().image
    assert model.predict(source, []) == {} and calls == []
    assert model.predict(source, [person()])[1] == points()
    assert calls == ["predict", "transfer", "transfer"] and np.all(source == 1)


def test_worker_pose_off_has_no_model_cost_then_enabled_camera_keeps_exact_pixels_and_ids():
    frames = {"A": frame(), "B": frame()}
    calls, factories = [], []
    class Pose:
        def predict(self, image, detections):
            calls.append(int(image[0, 0, 0]))
            return {1: points(image[0, 0, 0])}
    def create_pose():
        factories.append(True)
        return Pose()
    worker = LiveTrackingWorker({cam: lambda cam=cam: frames[cam] for cam in frames},
        lambda _: SimpleNamespace(update=lambda image: [person()]), identity_factory=Identity,
        pose_factory=create_pose, annotate=False, fall_settings={"enabled": False})
    try:
        worker.set_enabled(True)
        until(lambda: all(worker.result(cam) is not None for cam in frames))
        assert not factories and all("keypoints" not in worker.result(cam).rows[0] for cam in frames)
        assert worker.set_pose("A", True)
        frames["A"], frames["B"] = frame(2), frame(3)
        until(lambda: worker.result("A").sequence == 2 and worker.result("B").sequence == 3)
        result = worker.result("A")
        assert factories == [True] and calls == [2]
        assert result.source_image is frames["A"].image and result.rows[0]["keypoints"] == points(2)
        assert result.rows[0]["global_id"] == "P007" and result.rows[0]["segment"] == "same-person"
        assert "keypoints" not in worker.result("B").rows[0]
        assert worker.pose_health("A")[0] == "ready"
        worker.set_pose("A", False)
        assert "keypoints" not in worker.result("A").rows[0]
        frames["A"] = frame(4)
        until(lambda: worker.result("A").sequence == 4)
        assert calls == [2] and worker.pose_health("A")[0] == "off"
    finally:
        assert worker.stop()


def test_disabling_inflight_pose_prevents_late_skeleton_publication():
    current = [frame()]
    started, release = threading.Event(), threading.Event()
    class Pose:
        def predict(self, image, detections):
            started.set()
            assert release.wait(2)
            return {1: points()}
    worker = LiveTrackingWorker({"A": lambda: current[0]},
        lambda _: SimpleNamespace(update=lambda image: [person()]), pose_factory=Pose, annotate=False, fall_settings={"enabled": False})
    try:
        worker.set_pose("A", True)
        worker.set_enabled(True)
        assert started.wait(2)
        worker.set_pose("A", False)
        release.set()
        until(lambda: worker.result("A") is not None)
        assert "keypoints" not in worker.result("A").rows[0]
        assert worker.pose_health("A")[0] == "off"
    finally:
        release.set()
        assert worker.stop()


def test_pose_failure_is_isolated_and_never_exposes_exception_text():
    current, built = [frame()], []
    class Pose:
        def predict(self, image, detections):
            raise RuntimeError("private-camera-url-and-password")
    def tracker(camera):
        built.append(camera)
        return SimpleNamespace(update=lambda image: [person()])
    worker = LiveTrackingWorker({"A": lambda: current[0]}, tracker,
                                pose_factory=Pose, identity_factory=Identity, annotate=False, fall_settings={"enabled": False})
    try:
        worker.set_pose("A", True)
        worker.set_enabled(True)
        until(lambda: worker.result("A") is not None)
        assert worker.error("A") is None and worker.result("A").rows[0]["global_id"] == "P007"
        assert worker.pose_health("A")[0] == "unavailable"
        assert "private" not in worker.pose_health("A")[1]
        current[0] = frame(2)
        until(lambda: worker.result("A").sequence == 2)
        assert built == ["A"] and "keypoints" not in worker.result("A").rows[0]
    finally:
        assert worker.stop()


def test_system_preserves_observation_contract_and_rejects_pose_from_previous_connection():
    current = [frame()]
    class Pose:
        def predict(self, image, detections): return {1: points()}
    worker = LiveTrackingWorker({"A": lambda: current[0]},
        lambda _: SimpleNamespace(update=lambda image: [person()]), pose_factory=Pose, annotate=False, fall_settings={"enabled": False})
    system = LiveCameraSystem()
    system._captures["A"] = SimpleNamespace(peek=lambda: current[0], status=lambda: dict(
        frame_age=.01, connection_id=current[0].connection_id, generation=current[0].generation))
    system._worker = worker
    try:
        assert not system.set_pose("unknown", True)
        assert system.set_pose("A", True)
        worker.set_enabled(True)
        until(lambda: worker.result("A") is not None)
        observation = system.observation("A")
        assert len(observation) == 6 and observation[0] is current[0].image
        assert observation[5][0]["keypoints"] == points()
        assert system.status("A")["pose_state"] == "ready"
        # Hold the worker so no new generation can race this rejection check.
        with GPU_EXECUTION_LOCK:
            current[0] = frame(1, "reconnected")
            assert system.observation("A")[5] is None
            assert system.status("A")["pose_state"] == "loading"
        until(lambda: worker.result("A") is not None and worker.result("A").generation == "reconnected")
        assert system.observation("A")[5][0]["keypoints"] == points()
    finally:
        assert worker.stop()
