"""Read-only status of the machine hosting this NABEEH dashboard."""
from datetime import datetime, timezone
from html import escape
from math import isfinite

import streamlit as st

from src import config
from src.dashboard.rtx_status_service import latest_status


STYLE = """
<style>
.st-key-rtx_status_page {
  margin: 0 var(--gap) var(--gap); padding: clamp(14px, 2.3vw, 28px);
  min-height: calc(100vh - var(--header-h) - var(--gap)); box-sizing: border-box;
  color: var(--ink); background: var(--bg-100); border: 1px solid var(--line);
  border-radius: var(--radius-lg); overflow-wrap: anywhere;
}
.st-key-rtx_status_page h1 {font-size: 24px; padding: 0;}
.rtx-report {max-width: 1100px; font-family: var(--font-sans);}
.rtx-report header {display: flex; align-items: baseline; flex-wrap: wrap; gap: 4px 18px; margin: 2px 0 14px;}
.rtx-report header strong {font-weight: 500;}
.rtx-report h2 {font-size: 18px; font-weight: 500; padding: 0; margin: 20px 0 8px;}
.rtx-report .rtx-note, .rtx-report time {font-size: 12px; color: var(--ink-muted);}
.rtx-report time, .rtx-report td, .rtx-report dd {font-family: var(--font-mono); font-variant-numeric: tabular-nums;}
.rtx-report dl {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 150px), 1fr));
  padding: 0; margin: 0; gap: var(--gap);
}
.rtx-report dl > div {padding: 10px 14px; background: var(--bg-200); border-radius: var(--radius-md);}
.rtx-report dt {font-size: 13px; color: var(--ink-muted);}
.rtx-report dd {font-size: 16px; margin: 3px 0 0; line-height: 1.35; font-weight: 500;}
.rtx-report .rtx-card-detail {font-size: 12px; color: var(--ink-muted); display: block; margin-top: 3px;}
.rtx-report .rtx-good {color: var(--sky);}
.rtx-report .rtx-attention {color: var(--yellow);}
.rtx-report .rtx-muted {color: var(--ink-muted);}
.rtx-scroll {overflow-x: auto;}
.rtx-report table {width: 100%; border-collapse: collapse; font-size: 13px;}
.rtx-report th, .rtx-report td {text-align: left; white-space: nowrap; padding: 7px 10px; border: none; border-bottom: 1px solid var(--line);}
.rtx-report th {font-weight: 500; color: var(--ink-muted);}
.rtx-report tbody th {font-family: var(--font-mono); color: var(--ink);}
.rtx-report .rtx-device {font-size: 14px; margin: 0 0 9px;}
</style>
"""


def _number(value, places=0, unit="") -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return f"{value:,.{places}f}{unit}"
    return "Unavailable"


def _state(value) -> str:
    label = str(value or "unknown").replace("_", " ").capitalize()
    tone = "muted"
    if value in {"active", "connected", "live", "processing", "ready", "fresh"}:
        tone = "good"
    elif value in {"stopped", "unresponsive", "disconnected", "stalled", "error", "stale", "unavailable"}:
        tone = "attention"
    return f'<span class="rtx-{tone}">{escape(label)}</span>'


def _card(label: str, html: str, detail="") -> str:
    extra = f'<span class="rtx-card-detail">{escape(detail)}</span>' if detail else ""
    return f'<div><dt>{escape(label)}</dt><dd>{html}{extra}</dd></div>'


def _sample_time(value) -> str:
    try:
        instant = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if instant.tzinfo is None:
            return "Update time unavailable"
        utc = instant.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return "Update time unavailable"
    return f'<time datetime="{utc.isoformat()}">Updated {utc:%Y-%m-%d %H:%M:%S} UTC</time>'


def _camera_table(cameras, current: bool) -> str:
    if not cameras:
        return '<p class="rtx-note">No cameras have reported in this session.</p>'
    rows = []
    for camera in cameras:
        state = camera.get("state") if current else "unknown"
        ai = camera.get("ai_state") if current else "unknown"
        video_fps = _number(camera.get("decode_fps"), 1) if state == "live" else "Unavailable"
        ai_fps = _number(camera.get("ai_fps"), 1) if ai == "processing" else "Unavailable"
        ids = _number(camera.get("confirmed")) if ai == "processing" else "Unavailable"
        rows.append(f'<tr><th scope="row">{escape(str(camera["id"]))}</th><td>{_state(state)}</td>'
                    f'<td>{_state(ai)}</td><td>{video_fps}</td><td>{ai_fps}</td><td>{ids}</td></tr>')
    headings = ("Camera", "Video", "AI", "Video FPS", "AI FPS", "Visible P-numbers")
    columns = "".join(f'<th scope="col">{heading}</th>' for heading in headings)
    return (f'<div class="rtx-scroll"><table aria-label="Camera activity"><thead><tr>{columns}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _report(sample: dict) -> str:
    dashboard = sample.get("dashboard") or {}
    tower = sample.get("tower") or {}
    pulse = sample.get("telemetry") or {}
    current = dashboard.get("state") == "active" and pulse.get("state") in {"fresh", "stopped"}
    fresh = current and pulse.get("state") == "fresh"
    pulse_age = pulse.get("age_seconds")
    age = f'{_number(pulse_age, 0, " s")} ago' if pulse_age is not None else ""
    services = "".join((
        _card("NABEEH program", _state(dashboard.get("state"))),
        _card("Tower connection", _state(tower.get("state")), tower.get("mode")),
        _card("Camera telemetry", _state(pulse.get("state")), age),
        _card("Global ID service", _state(sample.get("identity_state") if fresh else "unknown")),
    ))
    gpu = sample.get("gpu") or {}
    used, total = gpu.get("memory_used_mib"), gpu.get("memory_total_mib")
    vram = (f"{used / 1024:.1f} / {total / 1024:.1f} GiB"
            if isinstance(used, (int, float)) and isinstance(total, (int, float)) and total > 0 else "Unavailable")
    metrics = "".join((
        _card("GPU use", _number(gpu.get("util_percent"), unit="%")),
        _card("GPU memory", vram),
        _card("GPU temperature", _number(gpu.get("temperature_c"), unit=" °C")),
        _card("CPU use", _number(sample.get("cpu_percent"), unit="%")),
        _card("System memory", _number(sample.get("memory_percent"), unit="%")),
    ))
    host = escape(str(sample.get("host") or "Unknown host"))
    gpu_name = escape(str(gpu.get("name") or "GPU information unavailable"))
    return (f'<div class="rtx-report"><header><strong>{host}</strong>{_sample_time(sample.get("sampled_at"))}</header>'
            f'<dl>{services}</dl><h2>Camera activity</h2>{_camera_table(sample.get("cameras") or [], current)}'
            f'<h2>Hardware</h2><p class="rtx-device">{gpu_name}</p><dl>{metrics}</dl></div>')


@st.fragment(run_every=4)
def _refresh() -> None:
    sample = latest_status(config.ROOT, dashboard_port=st.get_option("server.port") or 8502)
    if sample is None:
        st.info("Waiting for a current status update from this host.")
    else:
        st.html(_report(sample))


def page() -> None:
    with st.container(key="rtx_status_page"):
        st.html(STYLE)
        st.title("PC Status", anchor=False)
        _refresh()
