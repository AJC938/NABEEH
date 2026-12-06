"""Read-only host and camera health shared by the NABEEH dashboard and PC monitor."""
from __future__ import annotations

import csv
import http.client
import json
import math
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import yaml


# The paired observation tower has these addresses in the two supported configurations.
_TOWER_PEER = ("100.64.0.10", 48753)
_LAN_PEER = "192.168.1.100"
_CAMERA_PORTS = {18554, 18555}
_HEARTBEAT_MAX_AGE = 5.0  # The live worker publishes once per second.
_FRAME_MAX_AGE = 3.0
_MAX_CAMERAS = 128
_GPU_FIELDS = ("name", "util_percent", "memory_used_mib", "memory_total_mib", "temperature_c")
_GPU_LOCK = threading.Lock()
_gpu_sample = None
_gpu_deadline = 0.0


def _number(value):
    if type(value) is int and 0 <= value <= 2**53:
        return value
    if type(value) is float and math.isfinite(value) and value >= 0:
        return value
    return None


def _load(path, parser):
    # Avoid allocating an unbounded status/config file in the monitoring process.
    try:
        with path.open("rb") as stream:
            data = stream.read(512_001)
        if len(data) <= 512_000:
            result = parser(data)
            return result if isinstance(result, dict) else {}
    except (OSError, ValueError, RecursionError, yaml.YAMLError):
        pass
    return {}


def _camera_id(value):
    return (isinstance(value, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,39}", value)
            and not re.fullmatch(r"P[0-9]+", value))


def _configured_cameras(project):
    entries = _load(project / "config/cameras.yaml", yaml.safe_load).get("cameras", {})
    if not isinstance(entries, dict):
        return []
    result = []
    for key, entry in entries.items():
        if not isinstance(entry, dict) or not str(entry.get("source", "")).lower().startswith("rtsp://"):
            continue
        camera = entry.get("sentry_id", key)
        if _camera_id(camera) and camera not in result:
            result.append(camera)
        if len(result) >= _MAX_CAMERAS:
            break
    return result


def _dashboard_health(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.8)
    try:
        # This identity probe never starts a status sampler. A generic Streamlit
        # app can serve a successful health response on exactly the same port.
        conn.request("HEAD", "/nabeeh/status.json")
        identity = conn.getresponse()
        identity.read()
        if identity.getheader("X-NABEEH-Service") != "dashboard":
            return "unknown"
        if identity.status != 204:
            return "unresponsive"
        conn.request("GET", "/_stcore/health", headers={"Connection": "close"})
        reply = conn.getresponse()
        if reply.status == 200 and reply.read(16).strip() == b"ok":
            return "active"
        return "unresponsive"
    except ConnectionRefusedError:
        return "stopped"
    except (OSError, http.client.HTTPException):
        return "unresponsive"
    finally:
        conn.close()


def _connections():
    try:
        return psutil.net_connections(kind="tcp")
    except (psutil.Error, OSError, NotImplementedError):
        return None


def _listening(conn, port):
    return (conn.status == "LISTEN" and conn.laddr and conn.laddr[1] == port
            and conn.laddr[0] in ("127.0.0.1", "0.0.0.0", "::"))


def _listener_pid(connections, port):
    owners = {c.pid for c in connections or () if _listening(c, port) and c.pid}
    return owners.pop() if len(owners) == 1 else None


def _tower(connections, dashboard_pid):
    result = {"state": "unknown", "mode": None}
    if connections is None:
        return result
    established = [c for c in connections if c.status == "ESTABLISHED" and c.raddr]
    ssh = [c for c in established if c.raddr[:2] == _TOWER_PEER]
    uncertain = False
    for conn in ssh:
        if not conn.pid:
            uncertain = True
            continue
        listeners = {c.laddr[1] for c in connections if c.pid == conn.pid and c.status == "LISTEN"
                     and c.laddr and c.laddr[0] == "127.0.0.1"}
        if _CAMERA_PORTS <= listeners:
            try:
                name = psutil.Process(conn.pid).name().lower()
            except (psutil.Error, OSError):
                uncertain = True
                continue
            if name in ("ssh", "ssh.exe"):
                return {"state": "connected", "mode": "Off-site"}

    lan = [c for c in established if c.raddr[0] == _LAN_PEER and c.raddr[1] in _CAMERA_PORTS]
    if lan and dashboard_pid:
        try:
            owners = {dashboard_pid}
            if not all(c.pid == dashboard_pid for c in lan):
                owners.update(p.pid for p in psutil.Process(dashboard_pid).children(recursive=True))
            if any(c.pid in owners for c in lan):
                return {"state": "connected", "mode": "LAN"}
        except (psutil.Error, OSError):
            return result
    if not uncertain and (not lan or (dashboard_pid and all(c.pid for c in lan))):
        result["state"] = "disconnected"
    return result


def _telemetry(record, dashboard, now):
    stamp = _number(record.get("updated_utc"))
    age = now - stamp if stamp is not None else None
    info = {"state": "unverified", "age_seconds": round(age, 1) if age is not None and age >= 0 else None}
    if not record:
        info["state"] = "missing"
        return info
    if age is None or age < -1:
        return info
    if age > _HEARTBEAT_MAX_AGE:
        info["state"] = "stale"
        # A terminal stop from this same server remains valid while cameras are idle.
        if record.get("state") != "stopped":
            return info
    pid = dashboard["pid"]
    if dashboard["state"] != "active" or not pid or type(record.get("pid")) is not int or pid != record["pid"]:
        return info
    try:
        birth = psutil.Process(pid).create_time()
    except psutil.AccessDenied:
        birth = None
    except (psutil.Error, OSError):
        return info
    start = _number(record.get("started_utc"))
    if start is None or start > stamp + 1 or (birth is not None and start < birth - 0.05):
        return info
    if record.get("state") in ("running", "stopped"):
        info["state"] = "fresh" if record["state"] == "running" else "stopped"
    return info


def _camera(camera, row, telemetry):
    data = {"id": camera, "state": "unknown", "ai_state": "unknown", "decode_fps": None,
            "ai_fps": None, "confirmed": None}
    if telemetry["state"] == "stopped":
        data.update(state="disconnected", ai_state="paused")
    if telemetry["state"] != "fresh" or not isinstance(row, dict):
        return data

    age = telemetry["age_seconds"] or 0
    frame = _number(row.get("decoded_frame_age_seconds"))
    analyzed = _number(row.get("analyzed_frame_age_seconds"))
    state = row.get("state")
    if state == "live" and frame is not None and frame + age <= _FRAME_MAX_AGE:
        data.update(state="live", decode_fps=_number(row.get("decode_fps")))
    elif state in ("live", "stalled"):
        data["state"] = "stalled"
    elif state in ("connecting", "reconnecting"):
        data["state"] = "connecting"
    elif state in ("disconnected", "stopping", "stopped", "authentication_failed", "authentication_required", "error"):
        data["state"] = "disconnected"

    if row.get("tracking_error") is True:
        data["ai_state"] = "error"
    elif row.get("tracking_enabled") is False:
        data["ai_state"] = "paused"
    elif row.get("tracking_enabled") is True:
        data["ai_state"] = "waiting"
        fps = _number(row.get("analyzed_updates_fps"))
        if (data["state"] == "live" and analyzed is not None and analyzed + age <= _FRAME_MAX_AGE
                and fps is not None and fps > 0):
            data.update(ai_state="processing", ai_fps=fps)
            if row.get("sample") == "analyzed":
                data["confirmed"] = _number(row.get("confirmed"))
    return data


def _probe_gpu():
    result = dict.fromkeys(_GPU_FIELDS)
    program = shutil.which("nvidia-smi")
    if not program and os.name == "nt":
        standard = (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe",
                    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe")
        program = next((str(path) for path in standard if path.is_file()), None)
    if not program:
        return result
    try:
        completed = subprocess.run([program, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        rows = [r for r in csv.reader(completed.stdout.splitlines(), skipinitialspace=True) if len(r) == 5]
        if rows:
            row = next((r for r in rows if "RTX 5080" in r[0].upper()), rows[0])
            result["name"] = row[0].strip()[:96] or None
            for field, value in zip(_GPU_FIELDS[1:], row[1:]):
                try:
                    result[field] = _number(float(value))
                except ValueError:
                    pass
    except (subprocess.SubprocessError, OSError, UnicodeError, csv.Error):
        pass
    return result


def _gpu():
    global _gpu_sample, _gpu_deadline
    with _GPU_LOCK:
        if _gpu_sample is None or time.monotonic() >= _gpu_deadline:
            _gpu_sample = _probe_gpu()
            _gpu_deadline = time.monotonic() + 5
        return _gpu_sample.copy()


def collect_status(project: Path, *, dashboard_port=8502):
    """Collect one bounded snapshot. Call on a worker thread or from the PC monitor."""
    project = Path(project)
    record = _load(project / "data/output/live_performance.json", json.loads)
    health = _dashboard_health(dashboard_port)
    connections = _connections()
    pid = _listener_pid(connections, dashboard_port)
    # On restricted systems the process can sometimes inspect its own sockets only.
    if pid is None and health == "active" and not any(
            _listening(c, dashboard_port) and c.pid for c in connections or ()):
        for candidate in (os.getpid(), record.get("pid")):
            if type(candidate) is not int or not 0 < candidate <= 2**31 - 1:
                continue
            try:
                process = psutil.Process(candidate)
                query = getattr(process, "net_connections", None) or process.connections
                if any(_listening(c, dashboard_port) for c in query(kind="tcp")):
                    pid = candidate
                    break
            except (psutil.Error, OSError, NotImplementedError):
                pass
    dashboard = {"state": "unresponsive" if pid and health == "stopped" else health, "pid": pid}
    try:
        # A short sample also works for monitors that change threads between refreshes.
        cpu = _number(psutil.cpu_percent(interval=0.1))
        memory = _number(psutil.virtual_memory().percent)
    except (psutil.Error, OSError, NotImplementedError):
        cpu = memory = None
    gpu = _gpu()
    now = time.time()
    telemetry = _telemetry(record, dashboard, now)
    rows = record.get("cameras", {}) if telemetry["state"] == "fresh" else {}
    if not isinstance(rows, dict):
        rows = {}
    cameras = _configured_cameras(project)
    for key in rows:
        if len(cameras) >= _MAX_CAMERAS:
            break
        if _camera_id(key) and key not in cameras:
            cameras.append(key)
    identity = record.get("identity") if telemetry["state"] == "fresh" else None
    return {"sampled_at": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname()[:96], "dashboard": dashboard, "tower": _tower(connections, pid),
            "telemetry": telemetry, "identity_state": identity if identity in ("ready", "loading", "unavailable", "paused") else "unknown",
            "cameras": [_camera(key, rows.get(key), telemetry) for key in cameras],
            "cpu_percent": cpu, "memory_percent": memory, "gpu": gpu}
