"""Open the dashboard like a desktop app (the desktop shortcut runs this with pythonw: no console).

- If a dashboard is already running on one of PORTS, it is reused (restart it yourself after code
  changes); otherwise one is started in the background (no window; its output goes to
  data/output/dashboard_app.log). It keeps running after the window closes, so the next open is
  instant; stop it in Task Manager (python.exe) or restart Windows.
- The window is Edge's app mode (no tabs, no address bar), else Chrome's, else the normal browser.

Make the desktop shortcut once:  python -m src.dashboard.launch --make-shortcut
"""
import ctypes
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = Path(sys.executable).with_name("python.exe")      # (this script may run under pythonw.exe)
PORTS = range(8501, 8506)
LOG = ROOT / "data" / "output" / "dashboard_app.log"
ICON = Path(__file__).parent / "assets" / "icon.ico"
BROWSERS = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")]
START_TIMEOUT_S = 120          # first start loads the camera data (~20 s), slower when the PC is busy


def healthy(port: int) -> bool:
    """A Streamlit server answers on this port."""
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1) as r:
            return r.read().strip() == b"ok"
    except OSError:
        return False


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def start_server(port: int) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")
    subprocess.Popen([str(PYTHON), "-m", "src.dashboard.serve", "--port", str(port), "--headless"],
                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     creationflags=subprocess.CREATE_NO_WINDOW)


def server_port() -> int | None:
    """The port of a running dashboard, or of one started now (None if it did not come up)."""
    for port in PORTS:
        if healthy(port):
            return port
    port = next((p for p in PORTS if port_free(p)), None)
    if port is None:
        return None
    start_server(port)
    deadline = time.time() + START_TIMEOUT_S
    while time.time() < deadline:
        if healthy(port):
            return port
        time.sleep(0.5)
    return None


def open_window(url: str) -> None:
    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser:
        subprocess.Popen([str(browser), f"--app={url}"])
    else:
        webbrowser.open(url)


def make_shortcut() -> None:
    """A 'NABEEH' shortcut on the desktop that runs this file with pythonw."""
    desktop = subprocess.run(["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                             capture_output=True, text=True, check=True).stdout.strip()
    lnk = Path(desktop) / "NABEEH.lnk"
    pythonw = PYTHON.with_name("pythonw.exe")
    script = (f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}'); "
              f"$s.TargetPath = '{pythonw}'; $s.Arguments = '-m src.dashboard.launch'; "
              f"$s.WorkingDirectory = '{ROOT}'; $s.IconLocation = '{ICON},0'; "
              f"$s.Description = 'Open the mall CCTV dashboard'; $s.Save()")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
    print(f"made {lnk}")


def main() -> None:
    if "--make-shortcut" in sys.argv:
        make_shortcut()
        return
    port = server_port()
    if port is None:
        ctypes.windll.user32.MessageBoxW(
            None, f"The dashboard did not start. See {LOG} for the reason, or start it by hand:\n"
                  f"{PYTHON} -m src.dashboard.serve", "NABEEH", 0x10)
        return
    open_window(f"http://localhost:{port}")


if __name__ == "__main__":
    main()
