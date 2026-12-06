"""Bounded, reconnecting FFmpeg camera capture with no saved credentials.

Only the most recently decoded frame is kept. Network decoding stays off the UI
thread, and stalled reads are bounded even when FFmpeg itself fails to time out.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import platform
import re
import select
import shutil
import subprocess
import threading
import time
import uuid
from typing import Callable
from urllib.parse import quote

import numpy as np


MAX_FRAME_AGE_SECONDS = 2.0
READ_TIMEOUT_SECONDS = 7.0
RETRY_INITIAL_SECONDS = 0.5
RETRY_MAX_SECONDS = 5.0


@dataclass(frozen=True)
class CameraSpec:
    camera_id: str
    name: str
    host: str
    port: int = 554
    channel: str = "101"
    width: int = 960
    height: int = 540

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", self.camera_id):
            raise ValueError("Camera ID must use 1–64 letters, numbers, underscores or hyphens.")
        if not isinstance(self.name, str) or not 1 <= len(self.name.strip()) <= 80 or any(ord(c) < 32 for c in self.name):
            raise ValueError("Camera name must contain 1–80 printable characters.")
        if not isinstance(self.host, str):
            raise ValueError("Camera host must be an IPv4 or IPv6 address.")
        try:
            address = ipaddress.ip_address(self.host)
        except (ValueError, TypeError):
            raise ValueError("Camera host must be an IPv4 or IPv6 address.") from None
        # Scoped IPv6 needs additional URI escaping; keep camera configuration unambiguous.
        if isinstance(address, ipaddress.IPv6Address) and address.scope_id:
            raise ValueError("Use an IPv6 camera address without a scope suffix.")
        object.__setattr__(self, "host", address.compressed)
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError("Camera port must be an integer between 1 and 65535.")
        if self.channel not in ("101", "102"):
            raise ValueError("Hikvision channel must be 101 (main) or 102 (substream).")
        for value in (self.width, self.height):
            if isinstance(value, bool) or not isinstance(value, int) or not 16 <= value <= 4096 or value % 2:
                raise ValueError("Capture dimensions must be even integers between 16 and 4096.")


@dataclass(frozen=True)
class Credentials:
    username: str = field(repr=False)
    password: str = field(repr=False)

    def __post_init__(self) -> None:
        for value in (self.username, self.password):
            if not isinstance(value, str) or not value or len(value) > 512 or "\x00" in value:
                raise ValueError("Enter a nonempty camera username and password.")


def rtsp_url(spec: CameraSpec, credentials: Credentials) -> str:
    """Construct only in memory; never display, persist or log this return value."""
    host = f"[{spec.host}]" if ":" in spec.host else spec.host
    user = quote(credentials.username, safe="")
    password = quote(credentials.password, safe="")
    return f"rtsp://{user}:{password}@{host}:{spec.port}/Streaming/Channels/{spec.channel}"


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray = field(repr=False, compare=False)
    sequence: int
    captured_at: float
    connection_id: int
    generation: str | None = None


class _StreamEnded(Exception):
    pass


class _ReadStalled(Exception):
    pass


class _AuthenticationFailed(Exception):
    pass


class CameraCapture:
    def __init__(self, spec: CameraSpec, credentials: Credentials,
                 ffmpeg: str | None = None, popen_factory: Callable | None = None):
        self.spec = spec
        self._credentials = credentials
        homebrew = Path("/opt/homebrew/bin/ffmpeg")
        self._ffmpeg = str(ffmpeg) if ffmpeg else (str(homebrew) if homebrew.is_file() else shutil.which("ffmpeg"))
        self._popen = popen_factory or subprocess.Popen
        self._auto_decode = platform.system() == "Darwin" and platform.machine() == "arm64"
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = None
        self._latest: CapturedFrame | None = None
        self._frames = 0
        self._reconnects = 0
        self._connection_id = 0
        self._generation = uuid.uuid4().hex
        self._times: deque[float] = deque(maxlen=120)
        self._state = "stopped"
        self._message = "Camera stopped."

    def start(self) -> CameraCapture:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self
            if self._credentials is None:
                self._state = "authentication_required"
                self._message = "Enter camera login and connect again."
                return self
            if not self._ffmpeg:
                self._state = "error"
                self._message = "FFmpeg is unavailable on this Mac."
                return self
            self._stop.clear()
            self._latest = None
            self._times.clear()
            self._state = "connecting"
            self._message = "Connecting to camera."
            self._thread = threading.Thread(target=self._run, name=f"camera-capture-{self.spec.camera_id}", daemon=True)
            self._thread.start()
        return self

    def peek(self) -> CapturedFrame | None:
        """Return a read-only view without copying pixels or holding up decoding.

        Decoded arrays are backed by immutable ``bytes`` and replaced, never
        reused. A separate NumPy view protects the buffer's shape metadata too.
        Consumers that need writable storage must make their own copy.
        """
        with self._lock:
            frame = self._latest
            if self._stop.is_set() or frame is None or time.monotonic() - frame.captured_at > MAX_FRAME_AGE_SECONDS:
                return None
            return CapturedFrame(frame.image.view(), frame.sequence, frame.captured_at,
                                 frame.connection_id, frame.generation)

    def snapshot(self) -> CapturedFrame | None:
        """Return isolated storage for callers that need to edit their snapshot."""
        frame = self.peek()
        if frame is None:
            return None
        # Copy outside the capture lock. Existing callers may enable writes to
        # their isolated snapshot without affecting the decoder or other readers.
        image = frame.image.copy()
        image.flags.writeable = False
        return CapturedFrame(image, frame.sequence, frame.captured_at, frame.connection_id, frame.generation)

    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            age = None if self._latest is None else max(0.0, now - self._latest.captured_at)
            times = [t for t in self._times if now - t <= 3.0]
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) >= 2 and times[-1] > times[0] else 0.0
            if age is None or age > MAX_FRAME_AGE_SECONDS or self._stop.is_set():
                fps = 0.0
            stale = self._state == "live" and age is not None and age > MAX_FRAME_AGE_SECONDS
            return {"name": self.spec.name, "host": self.spec.host, "state": "stalled" if stale else self._state,
                    "decode_fps": fps, "frame_age": age, "frames": self._frames,
                    "reconnects": self._reconnects, "connection_id": self._connection_id,
                    "generation": self._generation,
                    "message": "Video paused; waiting to reconnect." if stale else self._message}

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        with self._lock:
            process, thread = self._process, self._thread
            self._state, self._message = "stopping", "Stopping camera."
        if process is not None:
            self._kill(process)
        if thread is not None and thread is not threading.current_thread():
            thread.join(max(0.0, timeout))
        with self._lock:
            if thread is None or not thread.is_alive():
                self._state, self._message = "stopped", "Camera stopped."
            self._latest = None
            self._credentials = None

    def _command(self) -> list[str]:
        if self._credentials is None:
            raise ValueError("Camera login is required.")
        scale = (f"scale={self.spec.width}:{self.spec.height}:force_original_aspect_ratio=decrease,"
                 f"pad={self.spec.width}:{self.spec.height}:(ow-iw)/2:(oh-ih)/2,setsar=1")
        return [self._ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-rtsp_transport", "tcp", "-timeout", "5000000", "-fflags", "nobuffer",
                "-flags", "low_delay", *(["-hwaccel", "auto"] if self._auto_decode else []),
                "-i", rtsp_url(self.spec, self._credentials),
                "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", scale,
                "-fps_mode", "passthrough", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]

    @staticmethod
    def _kill(process) -> None:
        try:
            if process.poll() is None:
                process.kill()
        except (OSError, ProcessLookupError):
            pass

    def _read_frame(self, pipe, length: int, stderr=None, diagnostics: bytearray | None = None) -> bytes | None:
        fd = pipe.fileno()
        error_fd = stderr.fileno() if stderr is not None else None
        deadline = time.monotonic() + READ_TIMEOUT_SECONDS
        data = bytearray()
        while len(data) < length:
            if self._stop.is_set():
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _ReadStalled
            readable, _, _ = select.select([fd] + ([error_fd] if error_fd is not None else []), [], [], min(remaining, 0.2))
            if not readable:
                continue
            if error_fd is not None and error_fd in readable:
                error_chunk = os.read(error_fd, 8192)
                if not error_chunk:
                    error_fd = None
                elif diagnostics is not None:
                    diagnostics.extend(error_chunk)
                    del diagnostics[:-4096]
                    # Scan only private, bounded memory; never publish raw FFmpeg errors.
                    # Require status/error context: a password or URL may itself
                    # contain strings such as "403" or "forbidden".
                    if re.search(rb"\b(?:401\s+unauthori[sz]ed|403\s+forbidden)\b|"
                                 rb"\b(?:server\s+returned|(?:describe|setup|play|options|request)\s+failed:)\s*(?:401|403)\b|"
                                 rb"(?:^|[\r\n])(?:authentication|authorization)\s+failed\b", diagnostics.lower()):
                        raise _AuthenticationFailed
            if fd not in readable:
                continue
            chunk = os.read(fd, min(length - len(data), 262144))
            if not chunk:
                raise _StreamEnded
            data.extend(chunk)
        return bytes(data)

    def _run(self) -> None:
        retry = RETRY_INITIAL_SECONDS
        try:
            while not self._stop.is_set():
                process = None
                decoded = False
                auth_failed = False
                diagnostics = bytearray()
                try:
                    process = self._popen(self._command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, bufsize=0)
                    with self._lock:
                        self._process = process
                        self._connection_id += 1
                        connection_id = self._connection_id
                    while not self._stop.is_set():
                        raw = self._read_frame(process.stdout, self.spec.width * self.spec.height * 3,
                                               getattr(process, "stderr", None), diagnostics)
                        if raw is None:
                            break
                        image = np.frombuffer(raw, dtype=np.uint8).reshape(self.spec.height, self.spec.width, 3)
                        now = time.monotonic()
                        with self._lock:
                            self._frames += 1
                            self._latest = CapturedFrame(image, self._frames, now, connection_id, self._generation)
                            self._times.append(now)
                            self._state, self._message = "live", "Receiving live video."
                        decoded = True
                except _AuthenticationFailed:
                    auth_failed = True
                except Exception:
                    # FFmpeg command/error strings can contain credentials. Never publish them.
                    pass
                finally:
                    if process is not None:
                        self._kill(process)
                        try:
                            process.wait(timeout=0.5)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                        for pipe in (getattr(process, "stdout", None), getattr(process, "stderr", None)):
                            try:
                                pipe.close()
                            except (AttributeError, OSError):
                                pass
                    diagnostics.clear()
                    with self._lock:
                        if self._process is process:
                            self._process = None
                if self._stop.is_set():
                    break
                if auth_failed:
                    with self._lock:
                        self._state = "authentication_failed"
                        self._message = "Camera rejected this login or access. Check credentials and connect again."
                        self._credentials = None
                    break
                if not decoded:
                    # The next ordinary retry uses the software decoder for the
                    # rest of this camera session if automatic decoding never started.
                    self._auto_decode = False
                with self._lock:
                    self._reconnects += 1
                    self._state = "reconnecting"
                    self._message = "Stream unavailable; retrying. Check camera address, login and RTSP settings."
                if decoded:
                    retry = RETRY_INITIAL_SECONDS
                if self._stop.wait(retry):
                    break
                retry = min(RETRY_MAX_SECONDS, retry * 2)
        finally:
            with self._lock:
                if self._state != "authentication_failed" or self._stop.is_set():
                    self._state, self._message = "stopped", "Camera stopped."
                self._latest = None
