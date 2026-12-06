"""Start the first Mac DIFFER worker while the live dashboard is opening."""
import atexit
from copy import deepcopy
import threading

from .handoff_encoder import HandoffEncoder


class StartupEncoder:
    def __init__(self, factory):
        self._factory = factory
        self._lock = threading.Lock()
        self._started = False
        self._worker = None
        self._settings = None

    def prepare(self, settings):
        """The worker loads its model on its own thread, before receiving frames."""
        with self._lock:
            if self._started:
                return
            self._started = True
            try:
                snapshot = deepcopy(settings)
                self._worker = self._factory(snapshot)
                self._settings = snapshot
            except (OSError, TypeError, ValueError, RuntimeError):
                # Startup is optional. The normal service initialization can
                # retry and report model/configuration errors after connection.
                return

    def acquire(self, settings):
        """Transfer ownership once. Subsequent camera sessions get a clean worker."""
        with self._lock:
            self._started = True
            worker, snapshot = self._worker, self._settings
            self._worker = self._settings = None
            if worker is not None:
                if snapshot == settings and worker.status()["state"] in {"loading", "ready"}:
                    return worker
                worker.stop(timeout=None)
        return self._factory(settings)

    def close(self):
        """Stop only an unclaimed worker. The active session owns its own shutdown."""
        with self._lock:
            self._started = True
            if self._worker is not None:
                self._worker.stop(timeout=None)
                self._worker = self._settings = None


startup_encoder = StartupEncoder(HandoffEncoder)
atexit.register(startup_encoder.close)
