"""Exercise browser video transport with delayed inference and independently moving cameras."""
from dataclasses import replace
from http.client import HTTPConnection
from types import SimpleNamespace
import time
import re
import socket
import threading

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.routing import Route
from urllib.parse import urlsplit

import cv2
import numpy as np

from src.dashboard.live_stream import LocalVideoServer, VideoView, local_origin, camera_video
from src.dashboard.sentry_live import LiveSample


class LiveFixture:
    def __init__(self):
        self.start = time.monotonic() - 0.5
        self.analyze = True
        self.drop = False
        self.session = "first"

    def _frame(self, cam, number, rows):
        image = np.full((96, 160, 3), number % 160, np.uint8)
        image.setflags(write=False)
        stamp = self.start + number / 20
        return LiveSample(cam, self.session, number, stamp, stamp, image, rows)

    def latest_video(self, cam):
        number = int((time.monotonic() - self.start) * 20)
        return None if self.drop else self._frame(cam, number, None)

    def latest(self, cam):
        raw = self.latest_video(cam)
        if not self.analyze or raw is None:
            return raw
        seq = (raw.sequence - 3) // 2 * 2
        rows = ({"track_id": 1, "global_id": "P015" if cam == "A" else "P023", "state": "MATCHED",
                 "bbox": (20, 30, 85, 85), "confidence": .95},)
        return self._frame(cam, seq, rows)

    def trails(self, cam):
        return []


def part(response):
    assert response.readline().strip() == b"--sentryframe"
    assert response.readline().strip() == b"Content-Type: image/jpeg"
    length = int(response.readline().split(b":")[1])
    assert response.readline() == b"\r\n"
    image = cv2.imdecode(np.frombuffer(response.read(length), np.uint8), cv2.IMREAD_COLOR)
    assert response.readline() == b"\r\n"
    return image


def fetch(url, **headers):
    parts = urlsplit(url)
    conn = HTTPConnection(parts.hostname, parts.port, timeout=3)
    conn.request("GET", parts.path, headers=headers)
    return conn, conn.getresponse()


ORIGIN = "http://127.0.0.1:8502"
VIEW = VideoView("A", "tracking", 160, False, None, 3.0, {}, {}, {})


@pytest.fixture
def http_origin():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    app = Starlette(routes=[Route("/sentry-video/{token}", camera_video)])
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets":[sock]})
    thread.start()
    try:
        for _ in range(150):
            if server.started:
                break
            time.sleep(0.01)
        assert server.started
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(4)
        sock.close()


def test_real_multipart_advances_with_lag_and_keeps_exact_labels(http_origin):
    fixture = LiveFixture()
    hub = LocalVideoServer(fixture)
    conn = None
    try:
        url, _, _, healthy = hub.register("session", "tile", http_origin, VIEW)
        assert not healthy and url.startswith("/sentry-video/")
        conn, feed = fetch(http_origin + url, Referer=http_origin + "/", **{"Accept-Encoding":"gzip, br"})
        assert feed.headers.get("Content-Encoding") == "identity"
        assert feed.status == 200 and feed.headers.get_content_type() == "multipart/x-mixed-replace"
        times, nums, labeled = [], [], []
        for _ in range(18):
            frame = part(feed)
            times.append(time.monotonic())
            nums.append(int(frame[-1, -1, 0]))
            # The fixture is neutral grey; a coloured edge proves the box is present
            # under either dashboard palette, independently of the source sequence.
            labeled.append(np.ptp(frame[60, 20, :]) > 40)
        assert nums == sorted(set(nums))  # the background carries the source sequence
        assert all(labeled)  # raw interleaving used to erase the box between detections
        assert max(b-a for a,b in zip(times,times[1:])) < 0.35
        assert (len(times)-1) / (times[-1]-times[0]) >= 8  # follows this fixture's 10 Hz detector
        renewed, note, recent, healthy = hub.register("session", "tile", http_origin, VIEW)
        assert healthy and renewed == url and "1 identified" in note and "Last seen P015" in recent
        fixture.analyze = False
        raw = [part(feed) for _ in range(8)]
        visible = [int(image[-1,-1,0]) for image in raw]
        assert visible == sorted(set(visible)) and max(np.ptp(image[60,20,:]) for image in raw[2:]) < 8
        fixture.drop = True
        for _ in range(4):
            if int(part(feed)[0,0,0]) == 34:
                break
        else:
            raise AssertionError("Offline placeholder was not delivered")
        fixture.session, fixture.drop = "reopened", False
        assert int(part(feed)[-1,-1,0]) > 0
        hub.retain("session", set())
        assert feed.readline().strip() == b"--sentryframe"
        assert feed.readline() == b""
    finally:
        if conn:
            conn.close()
        hub.close()


def test_route_lifecycle_and_local_origin(http_origin):
    hub = LocalVideoServer(LiveFixture())
    try:
        assert local_origin("http://camera.invalid:8502/") is None
        first, _, _, _ = hub.register("browser-A", "tile", http_origin, VIEW)
        for headers in ({"Host": "camera.invalid"}, {"Origin": "https://example.org"},
                        {"Referer": "http://127.0.0.1:8499/"}, {"Sec-Fetch-Site": "cross-site"}):
            conn, response = fetch(http_origin + first, **headers)
            assert response.status == 403
            conn.close()
        other, _, _, _ = hub.register("browser-B", "tile", http_origin, VIEW)
        new, _, _, _ = hub.register("browser-A", "tile", http_origin, replace(VIEW, camera="B"))
        assert len({first, other, new}) == 3
        conn, response = fetch(http_origin + first)
        assert response.status == 404
        conn.close()
        hub.retain("browser-B", set())
        conn, response = fetch(http_origin + other)
        assert response.status == 404
        conn.close()
        conn, response = fetch(http_origin + new)
        assert response.status == 200
        part(response)
        hub.close()
        conn.close()
        assert not hub.thread.is_alive()
    finally:
        if hub.thread.is_alive():
            hub.close()


def test_transport_stats_count_live_consumers_without_route_details():
    hub = LocalVideoServer(LiveFixture())
    empty = {"routes": 0, "active_routes": 0, "healthy_routes": 0}
    try:
        assert hub.transport_stats() == empty
        for key in ("healthy", "stalled", "idle", "expired"):
            hub.register("private-owner", key, ORIGIN, VIEW)
        now = time.monotonic()
        with hub.lock:
            for route in hub.routes.values():
                route.active = route.key != "idle"
                route.delivered_at = now - (.2 if route.key == "healthy" else 2)
                if route.key == "expired":
                    route.expires = now - 1
        assert hub.transport_stats() == {"routes": 3, "active_routes": 2, "healthy_routes": 1}
    finally:
        hub.close()
    assert hub.transport_stats() == empty


def test_monitor_diagnostics_include_transport_counts_without_starting_cameras():
    from src.dashboard.sentry_live import MonitorRuntime
    monitor = MonitorRuntime(system=SimpleNamespace(identity_health=lambda: ("ready", "")))
    counts = {"routes": 3, "active_routes": 2, "healthy_routes": 1}
    monitor._video_server = SimpleNamespace(transport_stats=lambda: counts.copy())
    written = []

    def write(state, cameras, identity, **kwargs):
        written.append((state, cameras, identity, kwargs))
        monitor._stop.set()

    monitor._performance = SimpleNamespace(last_write=None, write=write)
    monitor._observe()
    assert written == [("running", {}, "ready", {"transport": counts})]


def test_slow_render_dispatch_does_not_treat_fresh_analysis_as_a_future_frame(http_origin, monkeypatch):
    from src.dashboard import live_stream
    dispatch = live_stream.asyncio.to_thread

    async def delayed_dispatch(function, *args):
        await live_stream.asyncio.sleep(.3)
        return await dispatch(function, *args)

    monkeypatch.setattr(live_stream.asyncio, "to_thread", delayed_dispatch)
    hub = LocalVideoServer(LiveFixture())
    conn = None
    try:
        path, _, _, _ = hub.register("browser", "tile", http_origin, VIEW)
        conn, feed = fetch(http_origin + path)
        assert feed.status == 200
        for _ in range(3):
            image = part(feed)
            assert np.ptp(image[60, 20, :]) > 40
    finally:
        if conn:
            conn.close()
        hub.close()


def test_native_wall_preserves_group_focus_and_mode(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from src.dashboard import common, data, sentry_live, wall
    from tests.test_live_wall_video import TwoFeeds

    feeds = TwoFeeds()
    site = {"cameras": {"cam04": {"source":"rtsp://x/A","area":"Hall"},
                        "cam05": {"source":"rtsp://y/B","area":"Gate"}}}
    monkeypatch.setattr(common, "site", lambda: site)
    monkeypatch.setattr(wall, "site", lambda: site)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "wall.sqlite3")
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    monkeypatch.setattr(type(wall.st.context), "url", property(lambda self: ORIGIN))
    hub = LocalVideoServer(feeds)
    monkeypatch.setattr(feeds, "video_server", lambda: hub, raising=False)
    from src.dashboard import live_stream
    monkeypatch.setattr(live_stream,"NATIVE_ROUTE_INSTALLED",True)
    app = AppTest.from_string("from src.dashboard.wall import live_page\nlive_page()")
    def paths():
        return [path for el in app.get("html") for path in re.findall(r'class="native-camera" src="([^"]+)"', el.proto.body)]
    try:
        app.run(timeout=10)
        assert not app.exception and len(paths()) == len(hub.routes) == 2
        assert {r.view.mode for r in hub.routes.values()} == {"tracking"}
        assert all(i.value[0].startswith("data:image/jpeg;base64,") for i in app.image)
        assert len(app.image) == 2  # both native requests are unclaimed: real posters remain visible
        initial = paths()
        def ready_headers():
            return sum('tile-head video-ready' in element.proto.body for element in app.get("html"))
        assert ready_headers() == 0
        for route in hub.routes.values():
            route.active, route.delivered_at = True, time.monotonic()
        app.run()
        assert ready_headers() == 2 and len(app.image) == 2
        for route in hub.routes.values():
            route.delivered_at = time.monotonic() - 3.0  # connected client receiving no new bytes
        app.run()
        assert paths() == initial and ready_headers() == 0 and len(app.image) == 2
        app.button(key="open_cam04").click().run()
        assert not app.exception and len(paths()) == len(hub.routes) == 3
        assert not set(paths()) & set(initial)
        assert app.segmented_control(key="mode_bar").value == "tracking"
        app.segmented_control(key="mode_bar").set_value("normal").run()
        assert not app.exception and {r.view.mode for r in hub.routes.values()} == {"normal"}
        app.button(key="pick_cam04").click().run()
        app.session_state.scope = "Gate"
        app.run()
        assert not app.exception and len(paths()) == len(hub.routes) == 1
        assert next(iter(hub.routes.values())).view.camera == "cam05"
    finally:
        hub.close()
