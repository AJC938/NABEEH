"""Exercise the operator's live wall with two independently advancing camera doubles."""
import base64
import time
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.dashboard import common, data, sentry_live, wall


class TwoFeeds:
    running = True
    error = None
    system = SimpleNamespace(identity_health=lambda: ("ready", ""))

    def __init__(self):
        self.seq = 1
        self.raw = []
        self.image = np.zeros((90, 160, 3), np.uint8)
        self.image.setflags(write=False)

    def latest(self, cam):
        row = {"track_id": 2, "bbox": (10, 10, 65, 80), "confidence": .95,
               "global_id": "P007" if cam == "cam04" else "P018", "state": "MATCHED"}
        return sentry_live.LiveSample(cam, "session", self.seq, 100., time.monotonic(), self.image, (row,))

    def latest_video(self, cam):
        self.raw.append(cam)
        return sentry_live.LiveSample(cam, "session", self.seq, 100., time.monotonic(), self.image, None)

    def trails(self, cam):
        return ()

    def status(self, cam):
        return {"state": "live", "message": "Connected"}

    def stop(self):
        pass


def test_grid_focus_raw_and_back_show_only_the_requested_feeds(monkeypatch, tmp_path):
    feeds = TwoFeeds()
    site = {"cameras": {cam: {"name": cam, "source": f"rtsp://test/{cam}"}
                        for cam in ("cam04", "cam05")}}
    monkeypatch.setattr(common, "site", lambda: site)
    monkeypatch.setattr(wall, "site", lambda: site)
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "wall.sqlite3")
    monkeypatch.setattr(wall, "settings", lambda: ({}, {}, {"window_s": 1, "limits": {}}))
    labels = []
    put_text = cv2.putText

    def capture_text(image, label, *args):
        labels.append(label)
        return put_text(image, label, *args)

    monkeypatch.setattr(cv2, "putText", capture_text)
    app = AppTest.from_string("from src.dashboard.wall import live_page\nlive_page()").run(timeout=10)
    assert not app.exception
    assert sorted(labels) == ["P007", "P018"]
    assert len(app.get("image")) == 2
    labels.clear()
    app.button(key="open_cam04").click().run()
    assert not app.exception
    assert app.segmented_control(key="mode_bar").value == "tracking"
    assert sorted(labels) == ["P007", "P007", "P018"]  # main image and the two thumbnails
    assert len(app.get("image")) == 3
    assert any("1 identified" in node.proto.body for node in app.get("html"))
    labels.clear()
    feeds.raw.clear()
    app.segmented_control(key="mode_bar").set_value("normal").run()
    assert not app.exception and not labels
    assert sorted(feeds.raw) == ["cam04", "cam04", "cam05"]
    assert app.query_params.get("mode") == ["normal"]
    app.button(key="pick_cam04").click().run()
    assert not app.exception and len(app.get("image")) == 2
    assert sorted(labels) == ["P007", "P018"]


def test_independent_video_tick_draws_only_a_new_frame(monkeypatch):
    feeds = TwoFeeds()
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    encoded = []
    imencode = cv2.imencode

    def encode(extension, image, *args):
        encoded.append(image.shape)
        return imencode(extension, image, *args)

    monkeypatch.setattr(cv2, "imencode", encode)
    sent = []
    monkeypatch.setattr(wall.st, "image", lambda jpeg, **kwargs: sent.append(jpeg))
    memo = {}
    scene = SimpleNamespace(follow=None, trail_s=3)
    for sequence in (1, 1, 2):
        feeds.seq = sequence
        wall.live_video("cam04", "tracking", scene, 1280, True, memo)
    assert len(sent) == 3 and base64.b64decode(sent[0].split(",", 1)[1]) == sent[1]
    assert encoded == [(90, 160, 3)] * 2
    assert not feeds.image.any()


def test_operator_can_show_hide_pose_and_mode_change_releases_compute(monkeypatch, tmp_path):
    feeds = TwoFeeds()
    requests = []
    feeds.request_pose = lambda owner, camera=None: requests.append(camera)
    site = {"cameras": {cam: {"name": cam, "source": f"rtsp://test/{cam}"}
                        for cam in ("cam04", "cam05")}}
    monkeypatch.setattr(common, "site", lambda: site)
    monkeypatch.setattr(wall, "site", lambda: site)
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "pose-wall.sqlite3")
    monkeypatch.setattr(wall, "settings", lambda: ({}, {}, {"window_s": 1, "limits": {}}))
    app = AppTest.from_string("from src.dashboard.wall import live_page\nlive_page()").run(timeout=10)
    app.button(key="open_cam04").click().run()
    assert not app.exception and not app.toggle(key="show_pose").value
    app.toggle(key="show_pose").set_value(True).run()
    assert not app.exception and requests[-1] == "cam04"
    app.run()
    assert app.toggle(key="show_pose").value and requests[-1] == "cam04"
    app.toggle(key="show_pose").set_value(False).run()
    assert not app.exception and requests[-1] is None
    app.toggle(key="show_pose").set_value(True).run()
    app.segmented_control(key="mode_bar").set_value("normal").run()
    assert not app.exception and requests[-1] is None
    app.segmented_control(key="mode_bar").set_value("tracking").run()
    assert not app.exception and app.toggle(key="show_pose").value
    assert requests[-1] == "cam04"


def test_recovering_tracker_cannot_rewind_the_camera(monkeypatch):
    feeds = TwoFeeds()
    base = feeds.latest("cam04")
    raw = replace(base, sequence=10, captured_at=100.0, rows=None)
    behind = replace(base, sequence=9, captured_at=99.98)
    current = replace(base, sequence=10, captured_at=100.0)
    reconnect = replace(base, sequence=1, session="reconnected", captured_at=101.0)
    samples = iter([raw, behind, current, behind, None, reconnect])
    captures = iter([raw, raw, raw, replace(raw, sequence=15, captured_at=100.6),
                     None, replace(reconnect, rows=None)])
    feeds.latest = lambda cam: next(samples)
    feeds.latest_video = lambda cam: next(captures)
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    now = [100.01]
    monkeypatch.setattr(wall, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(wall.st, "image", lambda *a, **kw: None)
    scene = SimpleNamespace(follow=None, trail_s=3)
    memo = {}

    def tick():
        note = wall.live_video("cam04", "tracking", scene, 160, False, memo)
        return memo["signature"], note

    assert tick() == (("session", 10, False), "Waiting for tracking")
    memo["redraw"] = True  # the slower control fragment rebuilt while the tracker was behind
    assert tick() == (("session", 10, False), "Waiting for tracking")
    assert tick() == (("session", 10, True), "1 person · 1 identified")
    now[0] = 100.61
    assert tick() == (("session", 15, False), "Waiting for tracking")
    assert tick()[0] is None  # hide the previous camera picture on dropout
    now[0] = 101.01
    assert tick()[0] == ("reconnected", 1, True)


def test_inline_tracking_keeps_box_while_newer_raw_frames_arrive(monkeypatch):
    feeds = TwoFeeds()
    now = [100.2]
    analyzed = replace(feeds.latest("cam04"), sequence=10, captured_at=100.0)
    feeds.latest = lambda cam: analyzed
    feeds.latest_video = lambda cam: replace(analyzed, rows=None,
                                            sequence=10 + round((now[0] - 100.0) * 20),
                                            captured_at=now[0])
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    monkeypatch.setattr(wall, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(wall.st, "image", lambda *a, **kw: None)
    scene, memo = SimpleNamespace(follow=None, trail_s=3), {}
    for timestamp in (100.2, 100.25, 100.3):
        now[0] = timestamp
        assert wall.live_video("cam04", "tracking", scene, 160, False, memo) == "1 person · 1 identified"
        assert memo["signature"] == ("session", 10, True)
        assert memo["sample"].image is analyzed.image
