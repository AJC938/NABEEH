"""Helpers shared by the dashboard pages (no AI libraries here: pages must open fast)."""
from datetime import datetime, timedelta, timezone

import streamlit as st

from src.dashboard import data
from src.dashboard.data import TH, DB_PATH, connect, results_version, db_version
from src.pipeline.video_source import VideoSource


@st.cache_data(ttl=10, show_spinner=False)
def site() -> dict:
    """cameras.yaml as a whole (cameras, groups, people limits, main camera); re-read every 10 s,
    and at once after the Settings page saved it (`settings_saved`)."""
    return data.site()


def cameras() -> dict[str, dict]:
    """cameras.yaml entries (source, start_time, optional name / area / max_people)."""
    return site().get("cameras") or {}


def replay_start() -> datetime:
    """cameras.yaml `replay_start`: the day and time shown for clips without a real clock."""
    return datetime.fromisoformat(str(site().get("replay_start", "2000-01-01 00:00:00")))


def camera_order(camera_ids) -> list[str]:
    """Cameras by id, the main camera (Settings) first: it is the big one in Spotlight."""
    main = site().get("main")
    return sorted(camera_ids, key=lambda c: (c != main, c))


def camera_title(camera_id: str) -> str:
    """'cam01' -> 'CCTV 1' (short: the dashboard lists many of them)."""
    digits = "".join(ch for ch in camera_id if ch.isdigit())
    return f"CCTV {int(digits)}" if digits else camera_id


def camera_label(camera_id: str) -> str:
    """'CCTV 1 - Plaza' (cameras.yaml `name`), for the camera list."""
    name = cameras().get(camera_id, {}).get("name")
    return f"{camera_title(camera_id)} - {name}" if name else camera_title(camera_id)


def camera_area(camera_id: str) -> str:
    """The area a camera belongs to (cameras.yaml `area`), for grouping the camera list."""
    return cameras().get(camera_id, {}).get("area", "Other cameras")


@st.cache_resource
def video(camera_id: str) -> VideoSource:
    return data.open_video(camera_id)


def fmt_time(t: float) -> str:
    """Video time as mm:ss (recorded clips start near 0), real timestamps as UTC clock time."""
    if t < 10**8:
        return f"{int(t // 60):02d}:{t % 60:04.1f}"
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def clock_time(t: float) -> datetime:
    """Video time -> local date and time for the Records page. Clips without a real clock (MOT17,
    start_time 0) are shown as recorded from cameras.yaml `replay_start`."""
    if t >= 10**8:
        return datetime.fromtimestamp(t)
    return replay_start() + timedelta(seconds=t)


def short_date(d: datetime) -> str:
    """'Sat, 26 Sep 2026' (short: it sits in the tab bar)."""
    return f"{d:%a}, {d.day} {d:%b %Y}"
