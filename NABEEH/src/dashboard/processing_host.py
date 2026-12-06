"""Mac tower camera ownership shared with the local host switch."""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys


def mac_selector_path():
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/NABEEH RTX Viewer/processing-host.json"
    return None


@lru_cache(maxsize=1)
def local_mac_name():
    """Use the computer name shown in macOS System Settings."""
    try:
        name = subprocess.check_output(
            ["/usr/sbin/scutil", "--get", "ComputerName"], text=True,
            stderr=subprocess.DEVNULL, timeout=1,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    return name or "This Mac"


def selected_host(path):
    if path is None:
        return None
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        # A managed installation keeps the lease file between sessions.
        return "unavailable" if path.with_name("mac-camera-ownership.lock").exists() else None
    except (OSError, UnicodeError, ValueError):
        return "unavailable"
    host = value.get("host") if isinstance(value, dict) else None
    return host if host in ("mac", "pc", "switching") else "unavailable"


def host_message(host):
    if host == "pc":
        return "AboHanood is selected. Choose the local Mac in the NABEEH processing switch to run the cameras here."
    if host == "switching":
        return "NABEEH is switching processing machines. Wait for the switch to finish."
    return "The processing selection could not be read. Open the NABEEH processing switch and select a machine."


def acquire_mac_lease(path):
    """Check the selection again after taking the exclusive lease, before opening cameras."""
    host = selected_host(path)
    if host is None:
        return None
    if host != "mac":
        raise ValueError(host_message(host))

    import fcntl  # The production caller only supplies a path on macOS.
    fd = os.open(path.with_name("mac-camera-ownership.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    lease = os.fdopen(fd, "r+b")
    try:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another NABEEH session owns the cameras, or a host switch is in progress.") from None
        host = selected_host(path)
        if host != "mac":
            raise ValueError(host_message(host))
        return lease
    except BaseException:
        lease.close()
        raise
