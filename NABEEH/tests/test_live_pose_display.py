from types import SimpleNamespace

import numpy as np

from src.dashboard import sentry_live
from src.dashboard.live_picture import _body_pose, render
from src.dashboard.live_stream import LocalVideoServer, VideoView


def test_pose_toggle_draws_confident_body_joints_on_owned_exact_pixels():
    source = np.zeros((180, 240, 3), np.uint8)
    source.setflags(write=False)
    points = [(0., 0., 0.)] * 17
    points[5], points[6] = (60., 70., .9), (140., 70., .9)
    points[7], points[8] = (60., 110., .1), (140., 110., .9)
    row = {"track_id": 1, "global_id": None, "state": "PENDING", "confidence": .9,
           "bbox": (20, 30, 200, 160), "keypoints": tuple(points)}
    sample = sentry_live.LiveSample("cam04", "a", 12, 100., 1., source, (row,))
    scene = SimpleNamespace(follow=None, zones={}, show_pose=False)
    hidden = render(sample, "cam04", "tracking", scene, 240, check_alerts=False)[0]
    scene.show_pose = True
    visible = render(sample, "cam04", "tracking", scene, 240, check_alerts=False)[0]
    assert not hidden[70, 100].any() and visible[70, 100].any()
    assert not visible[100, 60].any()  # low-confidence elbow is not invented
    assert not source.any()
    small = render(sample, "cam04", "tracking", scene, 120, check_alerts=False)[0]
    assert small[35, 50].any()


def test_pose_renderer_drops_invalid_or_outside_joints():
    image = np.zeros((100, 100, 3), np.uint8)
    for points in (None, (), "bad", [(1, 1, 1)] * 16, [(float("nan"), 1, 1)] * 17,
                   [(1000, 1000, 1)] * 17):
        _body_pose(image, points, 1, (255, 202, 108))
    assert not image.any()


def test_pose_view_leases_are_camera_scoped_shared_and_expire(monkeypatch):
    calls = []
    system = SimpleNamespace(set_pose=lambda camera, enabled: calls.append((camera, enabled)))
    runtime = sentry_live.MonitorRuntime(system)
    runtime._nodes = {"cam04": SimpleNamespace(camera_id="CAM_A"),
                      "cam05": SimpleNamespace(camera_id="CAM_B")}
    now = [100.]
    monkeypatch.setattr(sentry_live, "time", SimpleNamespace(monotonic=lambda: now[0]))
    runtime.request_pose("tab1", "cam04")
    runtime.request_pose("tab2", "cam04")
    runtime.request_pose("tab1", "cam05")
    assert calls == [("CAM_A", True), ("CAM_B", True)]
    runtime.request_pose("tab2")
    assert calls[-1] == ("CAM_A", False)
    now[0] = 116.
    runtime._apply_pose_requests(now[0])
    assert calls[-1] == ("CAM_B", False)
    assert not runtime._pose_requests
    runtime.request_pose("tab1", "removed-camera")
    assert not runtime._pose_enabled


def test_native_pose_toggle_replaces_stream_so_same_frame_redraws():
    from dataclasses import replace
    server = LocalVideoServer(SimpleNamespace())
    view = VideoView("A", "tracking", 160, True, None, 3., {}, {}, {})
    try:
        first = server.register("owner", "big", "http://127.0.0.1:8502", view)[0]
        second = server.register("owner", "big", "http://127.0.0.1:8502", replace(view, show_pose=True))[0]
        assert first != second
        assert len(server.routes) == 1
    finally:
        server.close()
