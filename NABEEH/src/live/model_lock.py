"""Serialize detector/pose GPU work, including result transfers and completion."""
from contextlib import contextmanager
from collections import deque
import threading


class _FairRLock:
    """A reentrant execution slot that serves waiting model threads in order."""

    def __init__(self):
        self._condition = threading.Condition()
        self._waiting = deque()
        self._owner = None
        self._depth = 0

    def __enter__(self):
        owner = threading.get_ident()
        with self._condition:
            if self._owner == owner:
                self._depth += 1
                return self
            ticket = object()
            self._waiting.append(ticket)
            try:
                self._condition.wait_for(lambda: self._owner is None and self._waiting[0] is ticket)
            except BaseException:
                self._waiting.remove(ticket)
                self._condition.notify_all()
                raise
            self._waiting.popleft()
            self._owner, self._depth = owner, 1
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self._condition:
            if self._owner != threading.get_ident():
                raise RuntimeError("The model execution slot belongs to another thread.")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._condition.notify_all()


GPU_EXECUTION_LOCK = _FairRLock()


@contextmanager
def gpu_execution(device):
    # Independent Ultralytics threads otherwise race in Apple's Metal encoder.
    with GPU_EXECUTION_LOCK:
        try:
            yield
        finally:
            selected = device() if callable(device) else device
            if str(selected).startswith("mps"):
                import torch
                torch.mps.synchronize()
