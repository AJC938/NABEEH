"""The Live Feed follows one person on every camera and offers no Search Results mode."""
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.dashboard import common, data, live_picture, live_stream, overlays, sentry_live, wall
from tests.test_live_wall_video import TwoFeeds

BIG, SMALL = (10, 10, 65, 80), (10, 10, 30, 40)


def row(gid, box=BIG, state="MATCHED", track=2):
    return {"track_id": track, "bbox": box, "confidence": .95, "global_id": gid, "state": state}


def sample(cam, *rows, age=0., now=500.):
    image = np.zeros((90, 160, 3), np.uint8)
    return sentry_live.LiveSample(cam, "session", 1, 100., now - age, image, tuple(rows))


class MovingFeeds(TwoFeeds):
    """Each camera shows the people the test places in it."""

    def __init__(self, **people):
        super().__init__()
        self.people = people

    def latest(self, cam):
        rows = tuple(row(gid, track=i) for i, gid in enumerate(self.people.get(cam, ()), 1))
        return sentry_live.LiveSample(cam, "session", self.seq, 100., time.monotonic(), self.image, rows)

    def feet_window(self, sample, window_seconds):
        return ()


def live_wall(monkeypatch, tmp_path, feeds):
    site = {"cameras": {cam: {"name": cam, "source": f"rtsp://test/{cam}"} for cam in ("cam04", "cam05")}}
    monkeypatch.setattr(common, "site", lambda: site)
    monkeypatch.setattr(wall, "site", lambda: site)
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "wall.sqlite3")
    monkeypatch.setattr(wall, "settings", lambda: ({}, {}, {"window_s": 1, "limits": {}}))
    return AppTest.from_string("from src.dashboard.wall import live_page\nlive_page()")


def yellow_boxes(monkeypatch):
    """Count the outlines drawn in the followed person's colour (a label's filled box is not one)."""
    drawn, rectangle = [], cv2.rectangle

    def capture(image, left, right, color, *args, **kwargs):
        if color == overlays.YELLOW and (args[:1] or (2,))[0] > 0:
            drawn.append((left, right))
        return rectangle(image, left, right, color, *args, **kwargs)

    monkeypatch.setattr(cv2, "rectangle", capture)
    return drawn


# ---------- Search Results ----------

def test_search_results_mode_is_offered_in_recordings_only():
    assert wall.SHOWN_MODES == {"live": ["normal", "tracking", "density"],
                                "records": ["normal", "tracking", "density", "search"]}
    assert overlays.MODES["search"][0] == "Search Results" and overlays.DRAW["search"] is overlays.draw_search


def test_live_feed_mode_bar_has_no_search_results(monkeypatch, tmp_path):
    app = live_wall(monkeypatch, tmp_path, TwoFeeds()).run(timeout=10)
    app.button(key="open_cam04").click().run()
    assert not app.exception
    bar = app.segmented_control(key="mode_bar")
    assert bar.options == ["Normal", "Tracking", "Density"] and bar.value == "tracking"
    assert not app.get("selectbox")                     # the search's own row is not drawn either


@pytest.mark.parametrize("arrival", ["link", "recordings"])
def test_search_results_cannot_be_opened_on_the_live_feed(arrival, monkeypatch, tmp_path):
    app = live_wall(monkeypatch, tmp_path, TwoFeeds())
    if arrival == "link":                               # an old link: ?camera=cam04&mode=search
        app.query_params["camera"], app.query_params["mode"] = "cam04", "search"
    else:                                               # the mode was chosen in Recordings just before
        app.session_state["mode"], app.session_state["live_focus"] = "search", "cam04"
        app.session_state["cam_page"], app.session_state["mode_bar"] = "records", "search"
    app.run(timeout=10)
    assert not app.exception
    assert app.session_state["focus"] == "cam04" and app.session_state["mode"] == "tracking"
    assert app.segmented_control(key="mode_bar").value == "tracking"


# ---------- following one person on every camera ----------

def test_live_number_is_followed_on_every_camera_and_a_recorded_one_on_its_own():
    everywhere, one = SimpleNamespace(follow=(None, 7)), SimpleNamespace(follow=("cam04", 7))
    assert [overlays.followed(everywhere, cam) for cam in ("cam04", "cam05")] == [7, 7]
    assert [overlays.followed(one, cam) for cam in ("cam04", "cam05")] == [7, None]
    assert overlays.followed(SimpleNamespace(follow=None), "cam04") is None


@pytest.mark.parametrize("follow,marked", [((None, 7), ["cam04", "cam05"]), (("cam04", 7), ["cam04"]), (None, [])])
def test_followed_person_is_marked_on_each_live_camera(follow, marked, monkeypatch):
    drawn = yellow_boxes(monkeypatch)
    scene = SimpleNamespace(follow=follow, zones={}, show_pose=False, trail_s=3.)
    seen = []
    for cam in ("cam04", "cam05"):
        drawn.clear()
        live_picture.render(sample(cam, row("P007"), row("P018", (90, 10, 140, 80), track=3)), cam, "tracking",
                            scene, 160, check_alerts=False)
        if drawn:
            assert drawn == [((10, 10), (65, 80))]      # only the followed person, not the other one
            seen.append(cam)
    assert seen == marked


def test_video_stream_note_follows_on_every_camera():
    feeds = MovingFeeds(cam04=["P007"], cam05=["P007", "P018"])
    feeds.latest_video = feeds.latest
    notes = {}
    for cam in ("cam04", "cam05"):
        view = live_stream.VideoView(cam, "tracking", 160, False, (None, 18), 3., {}, {"window_s": 1}, {})
        reader = live_stream.VideoReader()
        assert reader.next(feeds, view)
        notes[cam] = reader.note
    assert "following P018 (not on this camera now)" in notes["cam04"]
    assert "following P018 ·" in notes["cam05"] and "not on this camera" not in notes["cam05"]


def test_note_says_when_the_followed_person_is_not_on_the_camera():
    assert "following P007 ·" in live_picture._tracking_note([row("P007")], 7)
    assert "following P018 (not on this camera now)" in live_picture._tracking_note([row("P007")], 18)
    # a number the picture does not show (the person is hidden behind somebody) does not count
    assert "(not on this camera now)" in live_picture._tracking_note([row("P007", state="OCCLUDED")], 7)
    assert "following" not in live_picture._tracking_note([row("P007")], None)


@pytest.mark.parametrize("name,samples,expected", [
    ("stays while the camera in focus shows the person, even smaller than another camera does",
     {"cam04": sample("cam04", row("P007", SMALL)), "cam05": sample("cam05", row("P007"))}, "cam04"),
    ("moves once only another camera shows the person",
     {"cam04": sample("cam04", row("P018")), "cam05": sample("cam05", row("P007"))}, "cam05"),
    ("the biggest view wins between two other cameras",
     {"cam04": sample("cam04"), "cam05": sample("cam05", row("P007", SMALL)),
      "cam06": sample("cam06", row("P018"), row("P007", track=3))}, "cam06"),
    ("equal views: the first camera by name",
     {"cam04": sample("cam04"), "cam06": sample("cam06", row("P007")), "cam05": sample("cam05", row("P007"))},
     "cam05"),
    ("stays while no camera shows the person",
     {"cam04": sample("cam04", row("P018")), "cam05": sample("cam05", row("P019"))}, "cam04"),
    ("a number the picture does not show is not a sighting",
     {"cam04": sample("cam04"), "cam05": sample("cam05", row("P007", state="OCCLUDED"))}, "cam04"),
    ("an old picture is not a sighting",
     {"cam04": sample("cam04"), "cam05": sample("cam05", row("P007"), age=wall.FOLLOW_FRESH_S + .1)}, "cam04"),
    ("a picture as old as the limit still is",
     {"cam04": sample("cam04"), "cam05": sample("cam05", row("P007"), age=wall.FOLLOW_FRESH_S)}, "cam05"),
    ("a picture from the future is not a sighting",
     {"cam04": sample("cam04"), "cam05": sample("cam05", row("P007"), age=-.1)}, "cam04"),
    ("a camera with no picture or no tracking yet is skipped",
     {"cam04": None, "cam05": sample("cam05", row("P007")),
      "cam06": sentry_live.LiveSample("cam06", "session", 1, 100., 500., None, None)}, "cam05"),
])
def test_big_picture_goes_to_the_camera_that_shows_the_followed_person(name, samples, expected):
    assert wall.follow_camera("cam04", 7, samples, 500.) == expected, name


def test_big_picture_stays_when_nobody_is_followed_or_the_camera_is_not_live():
    samples = {"cam04": sample("cam04"), "cam05": sample("cam05", row("P007"))}
    assert wall.follow_camera("cam04", None, samples, 500.) == "cam04"
    assert wall.follow_camera("recorded", 7, samples, 500.) == "recorded"   # its numbers are its own
    assert wall.follow_camera(None, 7, samples, 500.) is None               # all cameras: nothing to move


def test_operator_follows_a_person_from_camera_to_camera(monkeypatch, tmp_path):
    feeds = MovingFeeds(cam04=["P007"], cam05=["P018"])
    app = live_wall(monkeypatch, tmp_path, feeds).run(timeout=10)
    app.button(key="open_cam04").click().run()
    drawn = yellow_boxes(monkeypatch)

    def big():
        assert not app.exception
        return app.session_state["focus"], app.query_params.get("camera"), len(drawn)

    # P018 is on the other camera: the big picture goes there; marked big and on that thumbnail only
    app.number_input(key="follow_pid").set_value(18).run()
    assert big() == ("cam05", ["cam05"], 2)
    assert any("following P018" in node.proto.body and "not on this camera" not in node.proto.body
               for node in app.get("html"))
    # the person walks into both pictures: marked on every camera, the big picture stays
    drawn.clear()
    feeds.people = dict(cam04=["P007", "P018"], cam05=["P018"])
    app.run()
    assert big() == ("cam05", ["cam05"], 3)
    # ... and leaves the first camera: the big picture goes with them
    drawn.clear()
    feeds.people = dict(cam04=["P007", "P018"], cam05=[])
    app.run()
    assert big() == ("cam04", ["cam04"], 2)
    # out of every picture: it waits where they were last seen, and says so
    drawn.clear()
    feeds.people = dict(cam04=["P007"], cam05=[])
    app.run()
    assert big() == ("cam04", ["cam04"], 0)
    assert any("following P018 (not on this camera now)" in node.proto.body for node in app.get("html"))
    # the operator opens the other camera; the person comes back on the first one
    feeds.people = dict(cam04=["P007", "P018"], cam05=[])
    app.button(key="switch_cam05").click().run()
    assert big()[0] == "cam04"
    # nobody followed any more: the operator's own choice of camera stands
    app.number_input(key="follow_pid").set_value(None).run()
    app.button(key="switch_cam05").click().run()
    assert big()[:2] == ("cam05", ["cam05"])


def test_following_does_not_move_the_picture_in_another_mode(monkeypatch, tmp_path):
    feeds = MovingFeeds(cam04=["P007"], cam05=["P018"])
    app = live_wall(monkeypatch, tmp_path, feeds).run(timeout=10)
    app.button(key="open_cam04").click().run()
    app.number_input(key="follow_pid").set_value(18).run()
    assert app.session_state["focus"] == "cam05"
    feeds.people = dict(cam04=["P018"], cam05=[])       # the person moves as the operator changes the mode
    app.segmented_control(key="mode_bar").set_value("density").run()
    assert not app.exception and app.session_state["focus"] == "cam05"
    app.run()
    assert not app.exception and app.session_state["focus"] == "cam05"


def recordings_camera():
    """One recorded camera open in Recordings, as `wall._screen` leaves it for `focus_view`."""
    import streamlit as st
    from src.dashboard import overlays, wall
    from src.features.view import CameraClock

    ss = st.session_state
    for name, value in {"cam_page": "records", "mode": "normal", "focus": "cam04"}.items():
        ss.setdefault(name, value)
    scene = overlays.Scene(None, {"cam04": CameraClock(0., 10., 100, 960, 540)}, {}, {"window_s": 1, "limits": {}},
                           overlays.ChildTimeline({}), [])
    wall.focus_view("cam04", ["cam04"], [], {"cam04": 1.}, scene, None)
    st.session_state.followed = scene.follow


def test_recordings_keep_the_search_results_mode_and_follow_on_their_own_camera(monkeypatch):
    picture = cv2.imencode(".jpg", np.zeros((90, 160, 3), np.uint8))[1].tobytes()
    shown = []
    monkeypatch.setattr(wall, "drawn", lambda cam, idx, state, mode, *rest: shown.append(mode) or (picture, "", False))
    monkeypatch.setattr(wall, "camera_title", lambda cam: cam)
    monkeypatch.setattr(wall, "camera_area", lambda cam: "Hall")
    monkeypatch.setattr(data, "recent_search_choices", lambda con: [])
    app = AppTest.from_function(recordings_camera).run(timeout=10)
    assert not app.exception
    bar = app.segmented_control(key="mode_bar")
    assert bar.options == ["Normal", "Tracking", "Density", "Search Results"]
    bar.set_value("search").run()
    assert not app.exception and shown[-1] == "search"
    assert [c.value for c in app.caption] == ["No searches yet. Make one on the Search page."]
    app.segmented_control(key="mode_bar").set_value("tracking").run()
    app.number_input(key="follow_pid").set_value(7).run()
    assert not app.exception and app.session_state["followed"] == ("cam04", 7)
