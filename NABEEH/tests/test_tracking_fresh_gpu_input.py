"""A queued tracker must use current pixels and their actual capture metadata."""
from contextlib import contextmanager
from types import SimpleNamespace
import time

import numpy as np

from src.live import tracking
from src.live.capture import CapturedFrame


def test_gpu_admission_refreshes_capture_before_inference(monkeypatch):
    old=CapturedFrame(np.zeros((10,10,3),np.uint8),1,10.,1,"first")
    fresh=CapturedFrame(np.full((10,10,3),7,np.uint8),3,10.1,1,"first")
    current=[old]
    @contextmanager
    def queued():
        current[0]=fresh
        yield
    seen=[]
    tracker=object.__new__(tracking._LocalYoloTracker)
    tracker.device="fixture"
    tracker.update=lambda image:seen.append(image.copy()) or []
    monkeypatch.setattr(tracking,"GPU_EXECUTION_LOCK",queued())
    actual,detections=tracker.update_latest(lambda:current[0],old,clock=lambda:10.2,max_age=1)
    assert actual is fresh and detections==[]
    assert np.array_equal(seen[0],fresh.image)


def test_reconnect_while_waiting_does_not_update_previous_tracker(monkeypatch):
    old=CapturedFrame(np.zeros((10,10,3),np.uint8),1,10.,1,"first")
    new=CapturedFrame(np.zeros((10,10,3),np.uint8),1,10.1,2,"next")
    tracker=object.__new__(tracking._LocalYoloTracker)
    tracker.device="fixture"
    @contextmanager
    def immediate(): yield
    monkeypatch.setattr(tracking,"GPU_EXECUTION_LOCK",immediate())
    tracker.update=lambda _: (_ for _ in ()).throw(AssertionError("Old tracker consumed a new connection"))
    assert tracker.update_latest(lambda:new,old,clock=lambda:10.2,max_age=1) is None


def test_worker_publishes_the_capture_actually_used_by_queued_detector():
    seen=[]
    old=CapturedFrame(np.zeros((100,100,3),np.uint8),1,time.monotonic(),1,"first")
    fresh=CapturedFrame(np.full((100,100,3),7,np.uint8),3,time.monotonic(),1,"first")
    current=[old]
    class Tracker:
        def update_latest(self,reader,expected,**kwargs):
            current[0]=fresh
            return fresh,[SimpleNamespace(track_id=2,cls="person",box=(3,4,40,80),conf=.95)]
    class Identity:
        def submit(self,cam,frame,detections):
            seen.append(frame)
            return {}
        def stop(self,timeout=0):return True
    worker=tracking.LiveTrackingWorker({"A":lambda:current[0]},lambda _:Tracker(),
        identity_factory=Identity,annotate=False, fall_settings={"enabled": False})
    try:
        worker.set_enabled(True)
        deadline=time.monotonic()+2
        while worker.result("A") is None and time.monotonic()<deadline:time.sleep(.005)
        result=worker.result("A")
        assert result.sequence==fresh.sequence and result.captured_at==fresh.captured_at
        assert result.source_image is fresh.image
        assert seen[0].sequence==fresh.sequence and seen[0].captured_at==fresh.captured_at
        assert result.rows[0]["bbox"]==(3.,4.,40.,80.)
    finally:
        assert worker.stop()
