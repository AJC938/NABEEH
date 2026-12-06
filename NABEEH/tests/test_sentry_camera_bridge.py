"""Protect exact-frame UI/recording and source identity across dashboard reconnects."""
from types import SimpleNamespace
import time
from threading import Event

import numpy as np
import pytest

from src.dashboard.sentry_live import MonitorRuntime, camera_spec
from src.live.capture import Credentials
from src.live.system import LiveCameraSystem
from src.live.tracking import observed_rows


def entry(host="192.0.2.10", node="CAM_A"):
    return {"name":"Door", "sentry_id":node, "source":f"rtsp://{host}:554/Streaming/Channels/101"}


def test_embedded_credentials_never_reach_model_or_feedback():
    bad = entry()
    bad["source"] = "rtsp://operator:private@192.0.2.10/Streaming/Channels/101"
    with pytest.raises(ValueError) as rejected:
        camera_spec("cam04", bad)
    assert "private" not in str(rejected.value)


def test_accepted_number_only_on_aligned_confirmed_detection():
    ds = [SimpleNamespace(track_id=i, cls="person", box=(i, i, 5, 12), conf=.91) for i in (1, 2, 3)]
    dec = {1:{"state":"MATCHED", "global_id":"P005", "segment":"s1"},
           2:{"state":"OCCLUDED", "global_id":"P005", "segment":"s2"}}
    rows = observed_rows(ds, dec)
    assert [r["global_id"] for r in rows] == ["P005",None,None]
    assert rows[0]["bbox"] == (1.,1.,5.,12.)
    assert rows[1]["segment"] == "s2"


def test_old_result_not_transferred_to_new_stream_pixels():
    system = LiveCameraSystem(clock=lambda: 10.)
    new = np.zeros((4,4,3), np.uint8)
    old = np.ones_like(new)
    frame = SimpleNamespace(image=new, sequence=6, captured_at=10., connection_id=2, generation="a")
    result = SimpleNamespace(source_image=old, sequence=5, captured_at=9.9, connection_id=2, generation="a", rows=({"track_id":1},))
    system._captures["A"] = SimpleNamespace(peek=lambda:frame)
    system._worker = SimpleNamespace(enabled=True, result=lambda _: result)
    assert system.observation("A")[0] is old
    frame.connection_id = 3
    original, _, _, _, _, rows = system.observation("A")
    assert original is new and rows is None


def test_background_delivery_and_reconcile_untrusted_changed_endpoint():
    delivered = Event()
    class Archive:
        def __init__(self): self.saved=[]
        def observe(self, *args):
            self.saved.append(args)
            delivered.set()
        def close(self): pass
    class Cameras:
        running = False
        def connect(self,specs,credentials):
            self.ids = [s.camera_id for s in specs]
            self.running = True
        def stop(self): self.running = False
        def observation(self,cam):
            assert cam in self.ids
            return pixels, now, 12, 1, "epoch", ()
    pixels = np.zeros((4,4,3), np.uint8)
    now = time.monotonic()
    archive, cameras = Archive(), Cameras()
    runtime = MonitorRuntime(cameras, lambda:archive)
    runtime.connect({"cam04":entry()}, {"cam04":Credentials("test","test")})
    try:
        assert delivered.wait(2)
        assert len(archive.saved)==1
        camera, session, sequence, utc, image, rows = archive.saved[0]
        assert (camera,session,sequence,rows)==("cam04","epoch:1",12,())
        assert image is pixels and abs(time.time()-utc)<2
        runtime.reconcile({"cam04":entry("192.0.2.20")})
        assert not runtime.running and runtime.latest("cam04") is None
    finally:
        runtime.stop()
