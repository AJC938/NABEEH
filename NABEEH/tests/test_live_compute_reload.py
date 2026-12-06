"""Reload compute on connected decoders while a previous identity writer is draining."""
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np

from src import config
from src.dashboard.sentry_live import MonitorRuntime
from src.live.capture import Credentials
from src.live import identity_service
from src.live.system import LiveCameraSystem
from src.live.tracking import LiveTrackingWorker


def until(condition, timeout=3.5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(.015)
    assert condition()


def test_running_reload_keeps_decoders_trackers_and_a_single_catalogue_owner(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    settings = {"differ_device":"cpu", "store_path":"original", "continuous_evidence_window_seconds":0}
    config.save("live_identity", settings)
    identities, captures, detectors = [], [], []
    collisions = []
    lease = threading.Lock()
    release_first = threading.Event()
    image = np.zeros((48, 64, 3), np.uint8)
    image.setflags(write=False)

    class Identity:
        def __init__(self, cameras, settings):
            if not lease.acquire(blocking=False):
                collisions.append(1)
                raise RuntimeError
            self.options = settings
            self.stopping = threading.Event()
            self.releasable = release_first if not identities else threading.Event()
            if identities:
                self.releasable.set()
            def own():
                self.stopping.wait()
                self.releasable.wait()
                lease.release()
            self.thread = threading.Thread(target=own)
            self.thread.start()
            identities.append(self)

        def submit(self, *args):
            return {}
        def health(self):
            return "ready", "ready"
        def snapshot(self, *args):
            return {"state":"ready","people":[],"tracks":[],"history":{}}
        def stop(self, timeout):
            self.stopping.set()
            self.thread.join(timeout)
            return not self.thread.is_alive()

    class Reader:
        def __init__(self, spec, credentials):
            self.starts = self.stops = 0
            captures.append(self)
        def start(self):
            self.starts += 1
        def stop(self):
            self.stops += 1
        def peek(self):
            now = time.monotonic()
            return SimpleNamespace(image=image, captured_at=now, sequence=int(now*20),
                                   connection_id=1, generation="unchanged")
        snapshot = peek

    def make_detector(camera):
        detectors.append(camera)
        return SimpleNamespace(update=lambda pixels: [])

    class Tracking(LiveTrackingWorker):
        def __init__(self, readers):
            super().__init__(readers, tracker_factory=make_detector, identity_factory=self._default_identity_factory,
                             annotate=False)

    monkeypatch.setattr(identity_service, "GlobalIdentityService", Identity)
    system = LiveCameraSystem(capture_factory=Reader, worker_factory=Tracking)
    runtime = MonitorRuntime(system, lambda:SimpleNamespace(observe=lambda *args:None, close=lambda:None))
    entries = {f"cam{i}":{"source":f"rtsp://192.0.2.{i}/Streaming/Channels/101"} for i in (1,2)}
    try:
        runtime.connect(entries, {cam:Credentials("fixture","fixture") for cam in entries})
        until(lambda: len(detectors) == 2 and len(identities) == 1)
        # The monitor's real timer notices the edit without any browser-side rerun.
        config.save("live_identity", {**settings, "differ_device":"mps", "store_path":"unrelated-edit"})
        assert identities[0].stopping.wait(2.5)
        assert system.identity_health()[0] == "loading" and len(identities) == 1
        assert all(runtime.latest_video(cam).image is image for cam in entries)
        assert all(runtime.latest(cam).rows is None for cam in entries)
        assert system.identity_snapshot()["tracks"] == []
        release_first.set()
        until(lambda: len(identities) == 2)
        assert identities[1].options["differ_device"] == "mps"
        assert identities[1].options["store_path"] == "original"
        assert not collisions
        config.save("live_identity", {**settings, "differ_device":"mps", "comment":"other"})
        runtime._check_identity_config()
        assert not identities[1].stopping.wait(.08)
        Path(tmp_path/"live_identity.yaml").write_text("differ_device: [", encoding="utf-8")
        runtime._check_identity_config()
        until(lambda: system.identity_health()[0] == "unavailable")
        assert runtime.error and all(runtime.latest_video(cam).image is image for cam in entries)
        assert len(identities) == 2 and not identities[1].thread.is_alive()
        config.save("live_identity", {**settings, "continuous_evidence_window_seconds":30.0})
        runtime._check_identity_config()
        until(lambda: len(identities) == 3 and system.identity_health()[0] == "ready")
        assert identities[2].options["continuous_evidence_window_seconds"] == 30.0
        assert identities[2].options["differ_device"] == "cpu"
        assert runtime.error is None and len(detectors) == 2 and not collisions
        assert all((c.starts,c.stops)==(1,0) for c in captures)
    finally:
        release_first.set()
        runtime.stop()
    assert not lease.locked() and all(not job.thread.is_alive() for job in identities)
    assert all((c.starts,c.stops)==(1,1) for c in captures)
