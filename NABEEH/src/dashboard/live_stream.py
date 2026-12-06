"""Local browser video transport. Each HTTP connection pulls the latest camera frames."""
from __future__ import annotations

import secrets
import asyncio
import threading
import time
from dataclasses import dataclass, field
from starlette.responses import Response, StreamingResponse
from urllib.parse import urlsplit

import cv2

from src.dashboard.live_picture import _tracking_note, render, tracking_sample
from src.dashboard.overlays import followed


FRAME_PERIOD = 1 / 20
LEASE_SECONDS = 15
MAX_ROUTES = 32
NATIVE_ROUTE_INSTALLED = False
_current_hub = None


def local_origin(url):
    try:
        parts = urlsplit(url or "")
        if (parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "localhost")
                or parts.username is not None or parts.password is not None):
            return None
        return f"http://{parts.hostname}:{parts.port or 80}"
    except ValueError:
        return None


@dataclass(frozen=True)
class VideoView:
    camera: str
    mode: str
    width: int
    detailed: bool
    follow: tuple | None
    trail_s: float
    zones: dict
    density: dict
    search_hits: dict
    show_pose: bool = False

    @property
    def selection(self):
        return self.camera, self.mode, self.width, self.detailed, self.follow, self.show_pose


class VideoReader:
    """A slow inference pass cannot stall the decoded video or move it backwards."""
    def __init__(self):
        self.reset(None)

    def reset(self, session):
        self.session = session
        self.sent = -1
        self.annotated = False
        self.previous = None
        self.sent_offline = False
        self.last_analysis = -1
        self.note = ""
        self.confirmed = ()
        self.confirmed_at = 0.0
        self.note_at = 0.0

    def next(self, runtime, view):
        raw = runtime.latest_video(view.camera)
        if raw is None:
            if self.sent_offline:
                return None
            self.reset(None)
            self.sent_offline = True
            return self._encode(None, view, runtime)
        if raw.session != self.session:
            self.reset(raw.session)
        analyzed = runtime.latest(view.camera) if view.mode != "normal" else None
        # A render job may wait for a thread while cameras and inference advance.
        # Measure age after reading its snapshots, rather than before dispatch.
        now = time.monotonic()
        usable = (analyzed is not None and analyzed.session == raw.session and analyzed.rows is not None
                  and 0 <= now - analyzed.captured_at <= 0.5)
        if usable and analyzed.sequence > self.last_analysis:
            self.last_analysis = analyzed.sequence
            if view.mode == "tracking":
                self.note = _tracking_note(analyzed.rows, followed(view, view.camera))
                self.note_at = analyzed.captured_at
                ids = sorted({row["global_id"] for row in analyzed.rows if row.get("global_id")})
                if ids:
                    self.confirmed = tuple(ids[:4])
                    self.confirmed_at = analyzed.captured_at
        selected = (raw if view.mode == "normal" else
                    tracking_sample(raw, analyzed, self.previous, now))
        if selected.sequence < self.sent or (selected.sequence == self.sent
                and (selected.rows is None or self.annotated)):
            return None
        self.sent = selected.sequence
        self.annotated = selected.rows is not None
        self.previous = selected
        return self._encode(selected, view, runtime)

    def _encode(self, sample, view, runtime):
        analyzed = sample is not None and sample.rows is not None
        trails = runtime.trails(view.camera) if analyzed and view.mode == "tracking" and view.detailed else ()
        feet = runtime.feet_window(sample, view.density["window_s"]) if analyzed and view.mode == "density" else ()
        image, note, _ = render(sample, view.camera, view.mode, view, view.width, "", trails, feet, check_alerts=False)
        if analyzed and view.mode != "tracking":
            self.note, self.note_at = note, sample.captured_at
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
        return jpeg.tobytes() if ok else None


@dataclass
class _Route:
    owner: str
    key: str
    origin: str
    view: VideoView
    expires: float
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    active: bool = False
    finished: bool = False
    note: str = ""
    note_at: float = 0.0
    confirmed: tuple = ()
    confirmed_at: float = 0.0
    delivered_at: float = 0.0


async def camera_video(request):
    hub = _current_hub
    if not hub:
        return Response(status_code=404)
    token = request.path_params["token"]
    origin = local_origin("http://" + request.headers.get("host", ""))
    if (not request.client or request.client.host not in ("127.0.0.1", "::1")
            or not origin or request.headers.get("sec-fetch-site") == "cross-site"):
        return Response(status_code=403)
    with hub.lock:
        route = hub.routes.get(token)
        if not route or route.expires <= time.monotonic():
            return Response(status_code=404)
        if origin != route.origin or any(local_origin(value) != origin
                for value in (request.headers.get("origin"), request.headers.get("referer")) if value):
            return Response(status_code=403)
        if route.active:
            return Response(status_code=409)
        route.active = True

    async def frames():
        reader = VideoReader()
        last_jpeg = None
        last_send = 0.0
        try:
            yield b"--sentryframe\r\n"
            while not hub.stop_event.is_set():
                started = time.monotonic()
                with hub.lock:
                    if hub.routes.get(token) is not route or route.expires < started:
                        break
                    view = route.view
                jpeg = await asyncio.to_thread(reader.next, hub.runtime, view)
                if jpeg is None and started - last_send >= 1.0:
                    jpeg = last_jpeg
                if jpeg is not None:
                    yield (b"Content-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode()
                           + b"\r\n\r\n" + jpeg + b"\r\n--sentryframe\r\n")
                    last_jpeg, last_send = jpeg, started
                    with hub.lock:
                        route.delivered_at = time.monotonic()
                with hub.lock:
                    route.note, route.note_at = reader.note, reader.note_at
                    route.confirmed, route.confirmed_at = reader.confirmed, reader.confirmed_at
                await asyncio.sleep(max(0.0, FRAME_PERIOD - (time.monotonic() - started)))
        finally:
            with hub.lock:
                route.active = False
                route.finished = True

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=sentryframe",
                             headers={"Cache-Control": "no-store", "Content-Encoding": "identity",
                                      "X-Accel-Buffering": "no", "X-Content-Type-Options": "nosniff",
                                      "Cross-Origin-Resource-Policy": "same-origin"})


class LocalVideoServer:
    def __init__(self, runtime):
        self.runtime = runtime
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.routes = {}
        global _current_hub
        _current_hub = self
        self.thread = threading.Thread(target=self._expire_loop, name="sentry-video-leases", daemon=True)
        self.thread.start()

    def _expire_loop(self):
        while not self.stop_event.wait(1.0):
            self.expire()

    def register(self, owner, key, origin, view):
        """Renew the current tile, or replace its URL after navigation/disconnect."""
        if local_origin(origin) != origin:
            raise ValueError("Video requires the local dashboard origin.")
        now = time.monotonic()
        with self.lock:
            route = next((r for r in self.routes.values() if (r.owner, r.key) == (owner, key)), None)
            if route and (route.origin != origin or route.view.selection != view.selection
                          or route.finished or route.expires <= now):
                del self.routes[route.token]
                route = None
            if route is None:
                if self.stop_event.is_set() or len(self.routes) >= MAX_ROUTES:
                    return None
                route = _Route(owner, key, origin, view, now + LEASE_SECONDS)
                self.routes[route.token] = route
            route.view, route.expires = view, now + LEASE_SECONDS
            seen = now - route.confirmed_at
            recent = (f"Last seen {', '.join(route.confirmed)} · {seen:.1f}s ago"
                      if route.confirmed and 0 <= seen <= 3.0 else "")
            note = route.note if now - route.note_at <= 1.0 else ""
            healthy = route.active and 0 <= now - route.delivered_at < 1.5
            return "/sentry-video/" + route.token, note, recent, healthy

    def retain(self, owner, visible):
        with self.lock:
            for token, route in list(self.routes.items()):
                if route.owner == owner and route.key not in visible:
                    del self.routes[token]

    def transport_stats(self):
        """Return bounded transport counters without exposing route tokens or URLs."""
        counts = {"routes": 0, "active_routes": 0, "healthy_routes": 0}
        now = time.monotonic()
        with self.lock:
            for route in self.routes.values():
                if route.expires <= now:
                    continue
                counts["routes"] += 1
                if route.active:
                    counts["active_routes"] += 1
                    if 0 <= now - route.delivered_at < 1.5:
                        counts["healthy_routes"] += 1
        return counts

    def expire(self):
        now = time.monotonic()
        with self.lock:
            for token, route in list(self.routes.items()):
                if route.expires < now:
                    del self.routes[token]

    def close(self):
        self.stop_event.set()
        with self.lock:
            self.routes.clear()
        global _current_hub
        if _current_hub is self:
            _current_hub = None
        self.thread.join()
