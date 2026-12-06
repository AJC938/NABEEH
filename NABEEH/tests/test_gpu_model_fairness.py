"""Queued detection must run before the next crop in a DIFFER burst."""
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.live import model_lock


def wait_for_queue(slot, count):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        with slot._condition:
            if len(slot._waiting) == count:
                return
        time.sleep(.001)
    raise AssertionError("A model thread failed to queue for its execution slot.")


def test_queued_detector_and_pose_run_before_the_next_differ_crop():
    slot = model_lock._FairRLock()
    calls = []

    def infer(name):
        with slot:
            calls.append(name)

    with slot:
        detector = threading.Thread(target=infer, args=("detector",))
        detector.start()
        wait_for_queue(slot, 1)
        pose = threading.Thread(target=infer, args=("pose",))
        pose.start()
        wait_for_queue(slot, 2)
        # A nested helper must not deadlock behind another thread.
        with slot:
            calls.append("first crop")
    with slot:
        calls.append("next crop")
    for worker in (detector, pose):
        worker.join(2)
        assert not worker.is_alive()
    assert calls == ["first crop", "detector", "pose", "next crop"]


def test_metal_sync_and_exception_complete_before_next_model(monkeypatch):
    slot = model_lock._FairRLock()
    monkeypatch.setattr(model_lock, "GPU_EXECUTION_LOCK", slot)
    calls = []

    def infer():
        with model_lock.gpu_execution("cpu"):
            calls.append("pose")

    torch = SimpleNamespace(mps=SimpleNamespace(synchronize=lambda: calls.append("sync")))
    with patch.dict("sys.modules", {"torch": torch}):
        with pytest.raises(ValueError):
            with model_lock.gpu_execution("mps"):
                worker = threading.Thread(target=infer)
                worker.start()
                wait_for_queue(slot, 1)
                calls.append("transfer")
                raise ValueError("fixture model exception")
        worker.join(2)
        assert not worker.is_alive()
    assert calls == ["transfer", "sync", "pose"]


def test_cancelled_waiter_does_not_block_following_models(monkeypatch):
    slot = model_lock._FairRLock()
    wait_for = slot._condition.wait_for
    cancelled = threading.Event()

    class Cancelled(BaseException):
        pass

    def wait(predicate):
        if threading.current_thread().name == "cancelled-model":
            raise Cancelled
        return wait_for(predicate)

    monkeypatch.setattr(slot._condition, "wait_for", wait)

    def abandoned():
        try:
            with slot:
                raise AssertionError("The cancelled model acquired the GPU.")
        except Cancelled:
            cancelled.set()

    with slot:
        worker = threading.Thread(target=abandoned, name="cancelled-model")
        worker.start()
        assert cancelled.wait(2)
    worker.join(2)
    with slot:
        assert not slot._waiting


def test_many_competing_model_calls_never_overlap():
    slot = model_lock._FairRLock()
    barrier = threading.Barrier(4)
    active, maximum = 0, 0
    completed = []

    def infer(name):
        nonlocal active, maximum
        barrier.wait()
        for _ in range(10):
            with slot:
                active += 1
                maximum = max(maximum, active)
                time.sleep(.001)
                completed.append(name)
                active -= 1

    workers = [threading.Thread(target=infer, args=(name,)) for name in ("detector", "pose", "differ")]
    for worker in workers:
        worker.start()
    barrier.wait()
    for worker in workers:
        worker.join(2)
        assert not worker.is_alive()
    assert maximum == 1 and active == 0
    assert all(completed.count(name) == 10 for name in ("detector", "pose", "differ"))
