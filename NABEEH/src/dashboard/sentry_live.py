"""Bridge the Security Monitor camera IDs to SENTRY's shared live tracker."""
from __future__ import annotations

import atexit
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import partial
from urllib.parse import urlsplit

import numpy as np
import streamlit as st
import yaml

from src.live.capture import CameraSpec, Credentials
from src.live.system import LiveCameraSystem
from src.live.tracking import LiveTrackingWorker
from src import config
from src.dashboard.live_performance import LivePerformance
from src.live.identity_store import configured_retention_seconds
from src.dashboard.processing_host import acquire_mac_lease, host_message, local_mac_name, mac_selector_path, selected_host


def is_live(entry):
    return str(entry.get("source", "")).lower().startswith("rtsp://")


def camera_spec(camera_id, entry):
    source = str(entry.get("source", ""))
    try:
        url = urlsplit(source)
        channel = re.fullmatch(r"/Streaming/Channels/(101|102)/?", url.path, re.IGNORECASE)
        if (url.scheme != "rtsp" or url.username is not None or url.password is not None
                or not url.hostname or url.query or url.fragment or channel is None
                or any(ord(c) < 33 for c in source)):
            raise ValueError
        return CameraSpec(str(entry.get("sentry_id", camera_id)), str(entry.get("name", camera_id)),
                          url.hostname, 554 if url.port is None else url.port, channel.group(1))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Use an RTSP camera IP address ending in /Streaming/Channels/101 or /102. Enter the login separately.") from None


@dataclass(frozen=True)
class LiveSample:
    camera_id: str
    session: str
    sequence: int
    timestamp: float
    captured_at: float
    image: np.ndarray
    rows: tuple[dict, ...] | None


def wall_time_rows(rows, offset):
    """Copy only fall metadata when mapping monotonic model time to event UTC."""
    if rows is None:
        return None
    out = []
    for row in rows:
        diagnostic = row.get("fall_diagnostic")
        if isinstance(diagnostic, dict):
            diagnostic = dict(diagnostic)
            stamp = diagnostic.get("observed_at")
            if type(stamp) in (int, float) and math.isfinite(stamp):
                diagnostic["observed_at"] = stamp + offset
            row = dict(row, fall_diagnostic=diagnostic)
        value = row.get("fall")
        if not isinstance(value, dict):
            out.append(row)
            continue
        fall = dict(value)
        for name in ("onset_at", "confirmed_at", "observed_at"):
            stamp = fall.get(name)
            if type(stamp) in (int, float) and math.isfinite(stamp):
                fall[name] = stamp + offset
        if isinstance(fall.get("event"), dict):
            event = dict(fall["event"])
            for name in ("onset_at", "confirmed_at", "observed_at"):
                stamp = event.get(name)
                if type(stamp) in (int, float) and math.isfinite(stamp):
                    event[name] = stamp + offset
            fall["event"] = event
        out.append(dict(row, fall=fall))
    return tuple(out)


class MonitorRuntime:
    def __init__(self, system=None, archive_factory=None, *, diagnostics_path=None, selector_path=None):
        self.system = system if system is not None else LiveCameraSystem(
            worker_factory=partial(LiveTrackingWorker, annotate=False))
        self._archive_factory = archive_factory
        self._archive = None
        self._video_server = None
        self._selector_path = selector_path
        self._camera_lease = None
        self._diagnostics_path = diagnostics_path
        self._performance = None
        self._lock = threading.RLock()
        self._actions = threading.RLock()
        self._nodes = {}
        self._credentials = {}
        self._stop = threading.Event()
        self._pump = None
        self._offset = time.time() - time.monotonic()
        self._error = None
        self._compute_error = None
        self._compute_stamp = self._compute_options = None
        self._paths = {}
        self._recent_feet = {}
        self._pose_requests = {}
        self._pose_enabled = set()

    @property
    def running(self):
        return self.system.running

    @property
    def error(self):
        return self._compute_error or self._error or getattr(self._archive, "error", None)

    def _check_identity_config(self, *, initial=False):
        path = config.CONFIG_DIR / "live_identity.yaml"
        try:
            version = path.stat()
            stamp = (version.st_ino, version.st_size, version.st_mtime_ns)
        except OSError:
            stamp = None
        if not initial and stamp == self._compute_stamp:
            return
        self._compute_stamp = stamp
        try:
            settings = config.load("live_identity")
            if not isinstance(settings, dict) or not settings:
                raise ValueError
            device = str(settings.get("differ_device", "cpu")).lower()
            window = settings.get("continuous_evidence_window_seconds", 0)
            if (device not in {"cpu", "auto", "mps", "cuda", "cuda:0"} or isinstance(window, bool)
                    or not math.isfinite(float(window)) or not 0 <= float(window) <= 60):
                raise ValueError
            options = {"differ_device": device, "continuous_evidence_window_seconds": float(window)}
            self._compute_error = None
        except (OSError, UnicodeError, ValueError, TypeError, OverflowError, yaml.YAMLError):
            options = None
            self._compute_error = "Identity compute settings could not be read. Check config/live_identity.yaml."
        changed = options != self._compute_options
        self._compute_options = options
        if not initial and changed:
            self.system.request_identity_settings(options)

    def video_server(self):
        from src.dashboard.live_stream import LocalVideoServer
        with self._lock:
            if self._stop.is_set() or not self.system.running:
                return None
            if self._video_server is None:
                self._video_server = LocalVideoServer(self)
            return self._video_server

    def request_pose(self, owner, camera=None):
        """Renew a visible control's request; closed tabs expire without GPU work."""
        with self._lock:
            now = time.monotonic()
            self._pose_requests = {key: item for key, item in self._pose_requests.items()
                                   if item[1] > now and key != owner}
            if camera in self._nodes and len(self._pose_requests) < 32:
                self._pose_requests[owner] = (camera, now + 15.0)
            self._apply_pose_requests(now)

    def _apply_pose_requests(self, now):
        with self._lock:
            self._pose_requests = {key: item for key, item in self._pose_requests.items()
                                   if item[1] > now and item[0] in self._nodes}
            wanted = {self._nodes[camera].camera_id for camera, _ in self._pose_requests.values()}
            setter = getattr(self.system, "set_pose", None)
            if setter is not None:
                for camera in self._pose_enabled - wanted:
                    setter(camera, False)
                for camera in wanted - self._pose_enabled:
                    setter(camera, True)
            self._pose_enabled = wanted

    def connect(self, entries, credentials):
        with self._actions:
            nodes = {key: camera_spec(key, entry) for key, entry in entries.items()
                     if is_live(entry) and key in credentials}
            if not nodes or len({x.camera_id for x in nodes.values()}) != len(nodes):
                raise ValueError("Select at least one camera and give each camera a unique SENTRY ID.")
            self.stop()
            from src.pipeline.live_archive import LiveArchive
            self._camera_lease = acquire_mac_lease(self._selector_path)
            try:
                self._archive = (self._archive_factory or LiveArchive)()
                watch_compute = hasattr(self.system, "request_identity_settings")
                if watch_compute:
                    self._check_identity_config(initial=True)
                self.system.connect(list(nodes.values()), {spec.camera_id: credentials[key] for key, spec in nodes.items()})
                if watch_compute and self._compute_error is not None:
                    self.system.request_identity_settings(None)
                with self._lock:
                    self._nodes = nodes
                    self._credentials = {key: credentials[key] for key in nodes}
                    if self._diagnostics_path is not None:
                        self._performance = LivePerformance(self._diagnostics_path,
                                                            configured_retention_seconds())
                    self._error = None
                    self._stop = threading.Event()
                    self._pump = threading.Thread(target=self._observe, name="sentry-observations", daemon=True)
                    self._pump.start()
                if self._selector_path is not None:
                    threading.Thread(target=self._watch_host, args=(self._stop,),
                                     name="nabeeh-host-switch", daemon=True).start()
            except BaseException:
                self.stop()
                raise

    def _watch_host(self, session_stop):
        while not session_stop.wait(0.25):
            host = selected_host(self._selector_path)
            if (host is None and self._camera_lease is None) or (host == "mac" and self._camera_lease is not None):
                continue
            with self._actions:
                # A reconnect may already have replaced the session that started this watcher.
                if session_stop.is_set() or session_stop is not self._stop:
                    return
                if self._camera_lease is None:
                    try:
                        self._camera_lease = acquire_mac_lease(self._selector_path)
                    except (ValueError, OSError):
                        self.stop()
                        return
                elif selected_host(self._selector_path) != "mac":
                    self.stop()
                    return

    def reconcile(self, entries):
        """Stop removed/replaced sources. New camera addresses require a local login."""
        with self._actions:
            with self._lock:
                old = self._nodes.copy()
                credentials = self._credentials.copy()
            if not old:
                return
            same = {}
            for key, previous in old.items():
                if key not in entries or not is_live(entries[key]):
                    continue
                try:
                    spec = camera_spec(key, entries[key])
                except ValueError:
                    continue
                if (spec.camera_id, spec.host, spec.port, spec.channel) == (
                        previous.camera_id, previous.host, previous.port, previous.channel):
                    same[key] = credentials[key]
            if set(same) == set(old):
                return
            if same:
                self.connect(entries, same)
            else:
                self.stop()

    def stop(self):
        with self._actions:
            with self._lock:
                self._stop.set()
                pump, archive = self._pump, self._archive
                videos, self._video_server = self._video_server, None
            if videos:
                videos.close()
            if pump:
                pump.join()
            self.system.stop()
            if archive:
                archive.close()
            if self._performance is not None:
                try:
                    self._performance.write("stopped", {})
                except OSError:
                    pass
            with self._lock:
                self._paths.clear()
                self._recent_feet.clear()
                self._pose_requests.clear()
                self._pose_enabled.clear()
                self._nodes.clear()
                self._credentials.clear()
                self._archive = self._pump = None
                self._performance = None
            if self._camera_lease is not None:
                self._camera_lease.close()
                self._camera_lease = None

    def latest(self, camera):
        return self._latest(camera, video_only=False)

    def latest_video(self, camera):
        """Newest decoded pixels, independent of tracking cadence."""
        return self._latest(camera, video_only=True)

    def _latest(self, camera, *, video_only):
        with self._lock:
            spec = self._nodes.get(camera)
            if not spec:
                return None
            item = (self.system.observation(spec.camera_id, video_only=True) if video_only
                    else self.system.observation(spec.camera_id))
        if item is None:
            return None
        image, mono, seq, connection, generation, rows = item
        return LiveSample(camera, f"{generation}:{connection}", seq, mono + self._offset, mono, image,
                          wall_time_rows(rows, self._offset))

    def status(self, camera):
        with self._lock:
            spec = self._nodes.get(camera)
            if spec is None:
                return {"state": "disconnected", "message": "Connect the camera to see live video."}
            return self.system.status(spec.camera_id)

    def identity_snapshot(self, selected_gid=None):
        return self.system.identity_snapshot(selected_gid)

    def trails(self, camera):
        with self._lock:
            return [(gid, tuple(points)) for gid, points in self._paths.get(camera, {}).values()]

    def last_confirmed(self, camera, sample):
        """A time-stamped camera sighting for the header, separate from labels on people."""
        with self._lock:
            performance = self._performance
            sighting = performance.last_sighting(camera) if performance is not None else None
        if sample is None or sighting is None or sighting[0] != sample.session:
            return ""
        record = sighting[1]
        if not -0.001 <= sample.timestamp - record["utc"] <= 3.0:
            return ""
        ids = ", ".join(record["ids"])
        extra = record["count"] - len(record["ids"])
        if extra:
            ids += f" (+{extra})"
        clock = time.strftime("%H:%M:%S", time.localtime(record["utc"]))
        return f"Last seen {ids} · {clock}"

    def _track_paths(self, sample):
        # Bounded path per logical segment. New camera and tracker sessions start fresh paths.
        current = {}
        if sample.rows is None:
            return
        with self._lock:
            feet = self._recent_feet.setdefault(sample.camera_id, deque(maxlen=300))
            while feet and (feet[0][0] != sample.session or feet[0][1] < sample.timestamp - 5):
                feet.popleft()
            feet.append((sample.session, sample.timestamp, tuple(
                ((r["bbox"][0] + r["bbox"][2]) / 2, r["bbox"][3]) for r in sample.rows)))
            previous = self._paths.get(sample.camera_id, {})
            for row in sample.rows or ():
                gid = row["global_id"]
                if not isinstance(gid, str) or not gid.startswith("P") or not gid[1:].isdigit():
                    continue
                key = sample.session, row["segment"], gid
                _, points = previous.get(key, (gid, None))
                if points is None:
                    points = deque(maxlen=1200)
                x1, _, x2, y2 = row["bbox"]
                points.append((sample.timestamp, (x1+x2)/2, y2))
                current[key] = (int(gid[1:]), points)
            self._paths[sample.camera_id] = current

    def feet_window(self, sample, window_seconds):
        if sample is None:
            return ()
        with self._lock:
            return tuple(points for session, ts, points in self._recent_feet.get(sample.camera_id, ())
                         if session == sample.session and sample.timestamp-window_seconds < ts < sample.timestamp)

    def _observe(self):
        last = {}
        perf = self._performance
        next_config_check = time.monotonic() + 1.0
        while not self._stop.is_set():
            samples = {}
            for camera in self._nodes:
                try:
                    sample = self.latest(camera)
                    if perf is not None:
                        samples[camera] = sample
                    if sample is None:
                        continue
                    prev = last.get(camera)
                    key = (sample.session, sample.sequence, sample.rows is not None)
                    if prev is not None and prev[0] == key[0] and (key[1], key[2]) <= (prev[1], prev[2]):
                        continue
                    self._track_paths(sample)
                    if perf is not None:
                        with self._lock:
                            perf.analyze(sample)
                    self._archive.observe(camera, sample.session, sample.sequence,
                                          sample.timestamp, sample.image, sample.rows)
                    last[camera] = key
                except Exception as exc:
                    self._error = f"Live observations could not be saved ({type(exc).__name__})."
            now = time.monotonic()
            self._apply_pose_requests(now)
            if now >= next_config_check and hasattr(self.system, "request_identity_settings"):
                self._check_identity_config()
                next_config_check = now + 1.0
            if perf is not None and (perf.last_write is None or now - perf.last_write >= 1):
                elapsed = now - perf.last_write if perf.last_write is not None else None
                perf.last_write = now
                try:
                    cameras = {spec.camera_id: perf.camera(camera, self.status(camera), samples.get(camera), elapsed)
                               for camera, spec in self._nodes.items()}
                    state, _ = self.system.identity_health()
                    with self._lock:
                        videos = self._video_server
                    transport = (videos.transport_stats() if videos else
                                 {"routes": 0, "active_routes": 0, "healthy_routes": 0})
                    perf.write("running", cameras, state, transport=transport)
                except (OSError, ValueError):
                    # Diagnostics are optional. Disk failures cannot interrupt live video.
                    pass
            self._stop.wait(0.025)


@st.cache_resource(show_spinner=False)
def runtime():
    selector = None if config.is_demo() else mac_selector_path()
    result = MonitorRuntime(diagnostics_path=config.project_path("data/output/live_performance.json"),
                            selector_path=selector)
    atexit.register(result.stop)
    return result


def _connect(entries):
    cameras = [c for c, x in entries.items() if is_live(x)]
    state = st.session_state
    try:
        first = cameras[0]
        creds = {}
        for cam in cameras:
            key = first if state.get("sentry_same_login", True) else cam
            creds[cam] = Credentials(state.get("sentry_user_" + key, "").strip(), state.get("sentry_pass_" + key, ""))
        runtime().connect(entries, creds)
        state.pop("sentry_connect_message", None)
    except ValueError as exc:
        state["sentry_connect_message"] = str(exc)
    except Exception:
        state["sentry_connect_message"] = "Could not start the cameras. Check the camera settings and local installation."
    finally:
        for key in list(state):
            if key.startswith("sentry_pass_"):
                del state[key]


def connection_controls(entries):
    cameras = [cam for cam, entry in entries.items() if is_live(entry)]
    if not cameras:
        return
    selector = None if config.is_demo() else mac_selector_path()
    host = selected_host(selector)
    if host not in (None, "mac"):
        st.info(host_message(host))
        return
    if selector is not None:
        st.caption(f"Processing host · {local_mac_name()}")
    with st.expander("Camera connection", expanded=False):
        same = st.checkbox("Use the same login for all cameras", value=True, key="sentry_same_login")
        with st.form("sentry_login_form"):
            for cam in (cameras[:1] if same else cameras):
                label = "" if same else " · " + str(entries[cam].get("name", cam))
                st.text_input("Camera username" + label, key="sentry_user_" + cam)
                st.text_input("Camera password" + label, key="sentry_pass_" + cam, type="password")
            st.form_submit_button("Connect cameras", on_click=_connect, args=(entries,))
        if runtime().running:
            for cam in cameras:
                status = runtime().status(cam)
                st.caption(f"{entries[cam].get('name', cam)} · {status.get('message', status['state'])}")
                if status.get("tracking_error"):
                    st.warning(status["tracking_error"])
            state, message = runtime().system.identity_health()
            if state == "unavailable":
                st.warning(message)
            elif state != "ready":
                st.caption(message)
            st.button("Disconnect cameras", on_click=runtime().stop)
        if st.session_state.get("sentry_connect_message"):
            st.error(st.session_state.sentry_connect_message)
        problem = runtime().error
        if problem:
            st.warning(problem)
