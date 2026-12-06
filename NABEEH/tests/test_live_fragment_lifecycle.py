"""Native video takeover must cancel the fallback fragment's existing timer."""
from dataclasses import replace
import math
import time

from streamlit.testing.v1 import AppTest
from streamlit.testing.v1 import local_script_runner

from src.dashboard import common, data, live_stream, sentry_live, wall
from tests.test_live_wall_video import TwoFeeds


def test_native_takeover_stops_fallback_timers_on_parent_fragment_rerun(monkeypatch, tmp_path):
    feeds = TwoFeeds()
    site = {"cameras": {cam: {"source": f"rtsp://test/{cam}"}
                        for cam in ("cam04", "cam05")}}
    monkeypatch.setattr(common, "site", lambda: site)
    monkeypatch.setattr(wall, "site", lambda: site)
    monkeypatch.setattr(data, "DB_PATH", tmp_path / "wall.sqlite3")
    monkeypatch.setattr(sentry_live, "runtime", lambda: feeds)
    monkeypatch.setattr(type(wall.st.context), "url", property(lambda _: "http://127.0.0.1:8502"))
    monkeypatch.setattr(live_stream, "NATIVE_ROUTE_INSTALLED", True)
    hub = live_stream.LocalVideoServer(feeds)
    monkeypatch.setattr(feeds, "video_server", lambda: hub, raising=False)

    messages = []
    original_run = local_script_runner.LocalScriptRunner.run

    def capture_run(runner, *args, **kwargs):
        result = original_run(runner, *args, **kwargs)
        messages[:] = runner.forward_msgs()
        return result

    monkeypatch.setattr(local_script_runner.LocalScriptRunner, "run", capture_run)
    app = AppTest.from_string("from src.dashboard.wall import live_page\nlive_page()")
    try:
        app.run(timeout=10)
        assert not app.exception
        timers = {msg.auto_rerun.fragment_id: msg.auto_rerun.interval
                  for msg in messages if msg.HasField("auto_rerun")}
        parents = {key for key, interval in timers.items()
                   if math.isclose(interval, wall.LIVE_CONTROLS_TICK_S, rel_tol=1e-6)}
        children = {key for key, interval in timers.items()
                    if math.isclose(interval, wall.LIVE_VIDEO_TICK_S, rel_tol=1e-6)}
        assert len(parents) == 1 and len(children) == 2
        parent = parents.pop()
        assert all(app._fragment_storage.contains(key) for key in children)

        # Model the existing browser's 1Hz control timer, without a full script
        # run (which would independently clear browser timers and mask the bug).
        original_data = local_script_runner.RerunData

        def parent_rerun(*args, **kwargs):
            return replace(original_data(*args, **kwargs),
                           fragment_id_queue=[parent], is_auto_rerun=True)

        monkeypatch.setattr(local_script_runner, "RerunData", parent_rerun)
        for route in hub.routes.values():
            route.active, route.delivered_at = True, time.monotonic()
        app.run(timeout=10)
        assert not app.exception
        stopped = {key for msg in messages if msg.HasField("stop_auto_rerun")
                   for key in msg.stop_auto_rerun.fragment_ids}
        assert children <= stopped
        assert all(not app._fragment_storage.contains(key) for key in children)
        assert len(app.image) == 2  # poster remains available below native video

        # Losing native delivery must restore the real fallback timers.
        for route in hub.routes.values():
            route.delivered_at = time.monotonic() - 3.0
        app.run(timeout=10)
        assert not app.exception
        restarted = {msg.auto_rerun.fragment_id for msg in messages
                     if msg.HasField("auto_rerun")
                     and math.isclose(msg.auto_rerun.interval, wall.LIVE_VIDEO_TICK_S, rel_tol=1e-6)}
        assert len(restarted) == 2
        assert all(app._fragment_storage.contains(key) for key in restarted)
    finally:
        hub.close()
