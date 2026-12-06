"""Keep an uninterrupted local encounter through scheduling stalls without trusting stale labels."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.live.identity_service import GlobalIdentityService


class Models:
    embedding_namespace = "fixture:stall"
    def __init__(self):
        self.block = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def clean_crops(self, image, detections):
        return {d.track_id: SimpleNamespace(image=image[:2,:2], bbox=d.box) for d in detections}

    def osnet(self, crops):
        if self.block:
            self.entered.set()
            assert self.release.wait(3)
        return self.vector(crops, 512)

    def differ(self, crops):
        return self.vector(crops, 1024)

    @staticmethod
    def vector(crops, size):
        result = np.zeros((len(crops),size), np.float32)
        for n,crop in enumerate(crops):
            result[n, int(crop[0,0,0])] = 1.
        return result


def send(app, code=1, present=True, connection=1):
    timestamp = time.monotonic()
    image = np.full((100,60,3), code, np.uint8)
    frame = SimpleNamespace(image=image, captured_at=timestamp, connection_id=connection, generation="test")
    people = [SimpleNamespace(track_id=1, cls="person", box=(10,10,50,90), conf=.95)] if present else []
    return app.submit("A", frame, people)


def pump(app, predicate, code=1):
    end = time.monotonic()+3
    while time.monotonic()<end:
        labels=send(app,code)
        if predicate(labels): return labels
        time.sleep(.01)
    raise AssertionError("Expected fresh identity state did not arrive.")


@pytest.mark.parametrize("changed", [False, True])
def test_delayed_camera_update_needs_fresh_appearance_before_old_label_can_return(tmp_path, changed):
    models=Models()
    app=GlobalIdentityService(["A"], {
        "store_path":str(tmp_path/"ids.sqlite"), "parallel_differ":True,
        "submit_interval_seconds":.005, "sample_interval_seconds":.015,
        "local_gap_seconds":.12, "validation_ttl_seconds":2,
        "refresh_seconds":.1, "association":{"arrival_batch_seconds":0.},
    }, models_factory=lambda _:models)
    try:
        initial=pump(app,lambda d:d[1]["global_id"] is not None)
        segment=initial[1]["segment"]
        gid=initial[1]["global_id"]
        time.sleep(.17)
        models.block=True
        next_code=2 if changed else 1
        pending=send(app,next_code)
        assert pending[1]["segment"]==segment
        assert pending[1]["global_id"] is None
        current = app._segments["A"][1]
        assert not app._current_raw_ids("A", app._epoch,
            current.continuity_check_after - .01, {1: current.key})
        assert models.entered.wait(1)
        assert not any(t.get("global_id") for t in app.snapshot()["tracks"])
        models.release.set()
        if changed:
            result=pump(app,lambda d:d[1]["segment"] != segment,next_code)
            assert result[1]["global_id"] is None and result[1]["recovery_only"]
        else:
            result=pump(app,lambda d:d[1]["global_id"] == gid,next_code)
            assert result[1]["segment"]==segment
    finally:
        models.release.set()
        assert app.stop()


@pytest.mark.parametrize("interruption",["absent","connection","expired"])
def test_actual_disappearance_reconnect_and_expired_stall_retire_local_encounter(tmp_path,interruption):
    models=Models()
    app=GlobalIdentityService(["A"],{
        "store_path":str(tmp_path/"ids.sqlite"), "parallel_differ":True,
        "submit_interval_seconds":.005,"sample_interval_seconds":.015,
        "local_gap_seconds":.08,"validation_ttl_seconds":.4,"refresh_seconds":.05,
        "association":{"arrival_batch_seconds":0.}
    },models_factory=lambda _:models)
    try:
        initial=pump(app,lambda d:d[1]["global_id"] is not None)
        if interruption=="absent": send(app,present=False)
        time.sleep(.5 if interruption=="expired" else .12)
        pending=send(app,connection=2 if interruption=="connection" else 1)
        assert pending[1]["global_id"] is None
        assert pending[1]["segment"]!=initial[1]["segment"]
    finally:
        assert app.stop()
