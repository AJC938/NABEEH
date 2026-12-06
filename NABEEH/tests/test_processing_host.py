"""Check local reader handoff using fake cameras, a real OS lease and temporary files."""
import json
from threading import Event
import time
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from src.dashboard import processing_host, serve
from src.dashboard.sentry_live import MonitorRuntime
from src.live.capture import Credentials


ENTRIES = {"cam1": {"source": "rtsp://192.0.2.1/Streaming/Channels/101", "sentry_id": "CAM_A"}}
CREDS = {"cam1": Credentials("fixture", "fixture")}


class FakeCameras:
    running = False

    def connect(self, specs, credentials):
        self.running = True

    def observation(self, camera):
        return None

    def stop(self):
        self.running = False


def select(path, host):
    staged = path.with_suffix(".new")
    staged.write_text(json.dumps({"host": host}))
    staged.replace(path)


def test_switch_away_drains_active_readers_before_lease_release(tmp_path):
    fcntl = pytest.importorskip("fcntl")
    path = tmp_path / "processing-host.json"
    select(path, "mac")
    cameras = FakeCameras()
    close_started, allow_close = Event(), Event()

    def close():
        assert not cameras.running
        close_started.set()
        assert allow_close.wait(3)

    runtime = MonitorRuntime(cameras, lambda: SimpleNamespace(close=close), selector_path=path)
    runtime.connect(ENTRIES, CREDS)
    try:
        assert runtime.running
        with path.with_name("mac-camera-ownership.lock").open("rb") as other:
            select(path, "switching")
            assert close_started.wait(2)
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            allow_close.set()
            deadline = time.monotonic() + 2
            while True:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline
                    time.sleep(.01)
        assert not runtime._credentials
        select(path, "pc")
        with pytest.raises(ValueError, match="AboHanood"):
            runtime.connect(ENTRIES, CREDS)
        assert not cameras.running
        select(path, "mac")
        runtime.connect(ENTRIES, CREDS)
        assert cameras.running
    finally:
        allow_close.set()
        runtime.stop()


def test_corrupt_or_missing_managed_state_fails_closed(tmp_path):
    pytest.importorskip("fcntl")
    path = tmp_path / "processing-host.json"
    assert processing_host.acquire_mac_lease(path) is None
    for contents in ("[]", "{}", "broken", '{"host": "wrong"}'):
        path.write_text(contents)
        with pytest.raises(ValueError):
            processing_host.acquire_mac_lease(path)
    select(path, "mac")
    with processing_host.acquire_mac_lease(path):
        with pytest.raises(ValueError, match="owns the cameras"):
            processing_host.acquire_mac_lease(path)
    path.unlink()
    with pytest.raises(ValueError):
        processing_host.acquire_mac_lease(path)


def test_restart_and_failed_start_release_lease(tmp_path):
    pytest.importorskip("fcntl")
    path = tmp_path / "processing-host.json"
    select(path, "mac")

    def failing_archive():
        raise OSError("fixture open failure")

    runtime = MonitorRuntime(FakeCameras(), failing_archive, selector_path=path)
    with pytest.raises(OSError):
        runtime.connect(ENTRIES, CREDS)
    with processing_host.acquire_mac_lease(path):
        assert not runtime.running


def test_windows_and_demo_never_expose_local_readiness(tmp_path, monkeypatch):
    def make_routes():
        monkeypatch.setattr(serve.st, "App", lambda _script, routes: Starlette(routes=routes))
        return TestClient(serve.make_app())

    monkeypatch.setattr(processing_host, "sys", SimpleNamespace(platform="win32"))
    assert processing_host.mac_selector_path() is None
    with make_routes() as client:
        assert client.head("/nabeeh/mac-station/ready").status_code == 404

    monkeypatch.setattr(serve, "mac_selector_path", lambda: tmp_path / "switch.json")
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "demo")
    with make_routes() as client:
        assert client.head("/nabeeh/mac-station/ready").status_code == 404
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    with make_routes() as client:
        for method in ("GET", "HEAD"):
            r = client.request(method, "/nabeeh/mac-station/ready")
            assert r.status_code == 200 and r.headers["X-NABEEH-Station"] == "mac-v1"
        assert client.post("/nabeeh/mac-station/ready").status_code == 405



def test_inactive_mac_tab_disables_credential_entry(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.dashboard import sentry_live

    path = tmp_path / "processing-host.json"
    monkeypatch.setattr(sentry_live, "mac_selector_path", lambda: path)
    monkeypatch.setattr(sentry_live, "local_mac_name", lambda: "Team NABEEH’s Mac mini")
    monkeypatch.setattr(sentry_live, "runtime", lambda: SimpleNamespace(running=False, error=None))
    monkeypatch.setenv("SENTRY_DASHBOARD_PROFILE", "live")
    ui = AppTest.from_string("""
from src.dashboard.sentry_live import connection_controls
connection_controls({"cam1": {"source": "rtsp://192.0.2.1/Streaming/Channels/101"}})
""")
    ui.run()
    assert not ui.exception and len(ui.text_input) == 2
    assert any(c.value == "Processing host · Team NABEEH’s Mac mini" for c in ui.caption)
    select(path, "pc")
    ui.run()
    assert not ui.exception and not ui.text_input and "AboHanood" in ui.info[0].value
    select(path, "mac")
    ui.run()
    assert not ui.exception and len(ui.text_input) == 2
    assert any(c.value == "Processing host · Team NABEEH’s Mac mini" for c in ui.caption)
