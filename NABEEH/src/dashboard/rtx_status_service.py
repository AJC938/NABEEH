"""Share bounded background status probes between Windows dashboard viewers."""

import threading
import time
from pathlib import Path

from starlette.responses import JSONResponse, Response

from src.dashboard.rtx_status import collect_status


class StatusSampler:
    def __init__(self, project, port):
        self.project = project
        self.port = port
        self.lock = threading.Lock()
        self.running = False
        self.last_start = float("-inf")
        self.last_success = float("-inf")
        self.sample = None

    def _refresh(self):
        sample = None
        try:
            sample = collect_status(self.project, dashboard_port=self.port)
        except Exception:
            # A failing system probe must not stop the video page or expose its exception.
            pass
        finally:
            with self.lock:
                if sample is not None:
                    self.last_success = time.monotonic()
                    self.sample = sample
                self.running = False

    def latest(self):
        now = time.monotonic()
        with self.lock:
            if not self.running and now - self.last_start >= 3:
                self.running = True
                self.last_start = now
                threading.Thread(target=self._refresh, name="nabeeh-pc-status", daemon=True).start()
            return self.sample if now - self.last_success <= 15 else None


_samplers = {}
_lock = threading.Lock()


def latest_status(project, *, dashboard_port=8502):
    key = (Path(project).resolve(), int(dashboard_port))
    with _lock:
        if key not in _samplers:
            _samplers[key] = StatusSampler(*key)
        sampler = _samplers[key]
    return sampler.latest()


async def status_endpoint(request):
    headers = {"Cache-Control": "no-store", "X-NABEEH-Service": "dashboard"}
    if request.method == "HEAD":
        return Response(status_code=204, headers=headers)
    # The ASGI listener address is local; the browser's forwarded Host header
    # may carry a different port (for example, 8513 on the Mac).
    bound = request.scope.get("server")
    port = bound[1] if bound and isinstance(bound[1], int) else 8502
    sample = latest_status(Path(__file__).resolve().parents[2], dashboard_port=port)
    if sample is None:
        return JSONResponse({"state": "collecting"}, status_code=503,
                            headers={**headers, "Retry-After": "3"})
    return JSONResponse(sample, headers=headers)
