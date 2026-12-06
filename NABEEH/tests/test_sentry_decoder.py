"""Camera decoder selection and recovery, using isolated processes and synthetic video."""
import shutil
import subprocess
import sys
import time
import platform

import pytest

from src.live import capture


def decoder(monkeypatch, system="Darwin", machine="arm64", factory=None):
    monkeypatch.setattr(capture.platform, "system", lambda: system)
    monkeypatch.setattr(capture.platform, "machine", lambda: machine)
    return capture.CameraCapture(capture.CameraSpec("TEST", "Fixture", "127.0.0.1", width=64, height=64),
                                 capture.Credentials("fixture", "fixture-only"), popen_factory=factory)


@pytest.mark.parametrize(("system", "machine", "auto"), [
    ("Darwin", "arm64", True), ("Darwin", "x86_64", False),
    ("Linux", "aarch64", False), ("Windows", "AMD64", False),
])
def test_decoder_option_applies_to_native_mac_input(monkeypatch, system, machine, auto):
    args = decoder(monkeypatch, system, machine)._command()
    if auto:
        i = args.index("-hwaccel")
        assert args[i+1] == "auto" and i < args.index("-i")
    else:
        assert "-hwaccel" not in args


@pytest.mark.parametrize(("events", "preferred", "authenticated", "frames"), [
    (["error", "error", "frame", "held"], [True, False, False, False], True, 2),
    (["frame", "held"], [True, True], True, 2),
    (["denied"], [True], False, 0),
    (["error", "denied"], [True, False], False, 0),
])
def test_decoder_reconnect_and_auth(monkeypatch, events, preferred, authenticated, frames):
    monkeypatch.setattr(capture, "RETRY_INITIAL_SECONDS", 0.01)
    modes = []
    scripts = {
        "error": "import sys; sys.stderr.write('fixture-only: no frames')",
        "denied": "import sys; sys.stderr.write('fixture-only: Server returned 401 Unauthorized')",
        "frame": "import os; os.write(1, bytes(64*64*3))",
        "held": "import os,time; os.write(1, bytes(64*64*3)); time.sleep(10)",
    }
    def factory(args, **kwargs):
        event = events[len(modes)]
        modes.append("-hwaccel" in args)
        return subprocess.Popen([sys.executable, "-c", scripts[event]], **kwargs)
    worker = decoder(monkeypatch, factory=factory).start()
    try:
        until = time.monotonic() + 5
        while time.monotonic() < until:
            status = worker.status()
            if status["state"] == "authentication_failed" or (len(modes) == len(events) and status["frames"] == frames and authenticated):
                break
            time.sleep(0.01)
        assert modes == preferred
        assert status["frames"] == frames
        assert status["state"] == ("live" if authenticated else "authentication_failed")
        assert status["reconnects"] == len(modes)-1
        assert "fixture-only" not in str(status)
    finally:
        worker.stop()


@pytest.mark.parametrize("codec", ["libx264", "libx265"])
@pytest.mark.skipif((platform.system(), platform.machine()) != ("Darwin", "arm64"),
                    reason="Live hardware acceleration is enabled only on native Apple Silicon")
def test_ffmpeg_camera_output_matches_software_on_fixture(tmp_path, monkeypatch, codec):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is unavailable")
    encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"], text=True)
    if codec not in encoders:
        pytest.skip(f"FFmpeg lacks {codec}")
    fixture = tmp_path / "scene.mp4"
    extra = ["-x265-params", "pools=none:frame-threads=1:log-level=error"] if codec == "libx265" else []
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=320x192:rate=10", "-frames:v", "30", "-threads", "1", "-c:v", codec,
                    "-preset", "ultrafast", "-bf", "0", "-g", "3", *extra, str(fixture)], check=True)
    def output(machine):
        cmd = decoder(monkeypatch, machine=machine)._command()
        cmd[0] = ffmpeg
        for flag in ("-rtsp_transport", "-timeout"):
            i = cmd.index(flag)
            del cmd[i:i+2]
        i = cmd.index("-i")
        cmd[i+1] = str(fixture)
        cmd[i:i] = ["-probesize", "32000", "-analyzeduration", "100000"]
        return subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=15)
    standard = output("x86_64")
    assert len(standard) >= 20 * 64 * 64 * 3
    assert output("arm64") == standard
