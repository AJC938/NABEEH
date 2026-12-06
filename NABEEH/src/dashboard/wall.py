"""The two camera pages of the dashboard, built the same way: camera list on the left, then either
the grid of all cameras or one camera in focus (big, mode bar under it, the other cameras in a
column on the right). Click a picture (or a name in the list) to focus it; Esc goes back.

- Live Feed uses the latest camera pictures. The bundled demo loops its clips.
- Records: one clock for all cameras with play / pause / time bar / speed, on the chosen day
  (MOT17 has no real date: cameras.yaml `replay_start`).

Live tiles show verified tracking results by default. Focused cameras also offer Normal and
Density; Recordings also offers Search Results. Each connected tile updates independently from
the camera list and controls.
Overlays use only data up to the shown moment.

Smooth switching: every part of the screen keeps a fixed place in every update (both views, all
buttons, all cameras), and the first thing each update sends is a small style sheet (`view_css`)
that hides what the current view does not show. Streamlit keeps old elements on screen until an
update has finished, so without this the big camera stayed visible after "All cameras".
"""
import math
import base64
import secrets
from contextlib import closing
import numpy as np
import time
from datetime import date, datetime
from html import escape

import cv2
import streamlit as st

from src import config as project_config
from src.dashboard.data import alerts as alert_log
from src.dashboard import data, overlays, sentry_live
from src.dashboard.data import recordings
from src.dashboard.common import (TH, camera_area, camera_label, camera_order, camera_title, cameras, clock_time, connect,
                                  db_version, fmt_time, results_version, short_date, site, video)
from src.features import limits
from src.dashboard.data import load_references
from src.dashboard.data import load_clocks
from src.features.view import CameraClock
from src.dashboard.data import load_zones
from src.features.zones import TYPES

TICK_S = 0.25                                     # screen update while playing
LIVE_VIDEO_TICK_S = 0.1
LIVE_CONTROLS_TICK_S = 1.0
JPEG_QUALITY = 80                                 # smaller pictures = quicker updates in the browser
WIDTH = {"spot": 640, "row": 640, "big": 1280, "thumb": 400}   # picture width (pixels)
# Spotlight (like the reference design): the first camera big, the others stacked beside it; it
# fills a wide screen best. "2 per row" was removed (user 2026-10-06: an empty place, no reason
# for it). Icons come from style.css.
LAYOUTS = {"spot": "Spotlight", "row": "Grid"}
# Pictures are never cropped (user 2026-11-14): every card is exactly 16:9 and the wall arranges
# itself for the number of cameras. More cameras than fit at a readable size go to further pages.
GRID_PAGE = 12          # Grid: cameras on one page (4 x 3 on a wide screen)
SPOT_SIDE = {"live": 3, "records": 2}   # Spotlight: cameras beside the big main one on one page (Recordings is lower: its time bar)
AREA_RATIO = {"live": 1.95, "records": 2.4}   # width / height of the camera area on a 16:9 screen (to pick columns)
HEAD_PX, GAP_PX = 42, 10                       # a card's header + border, and the gutter (style.css tokens)
CARD = "(var(--head-h) + 2px)"                    # card height that is not picture: header + border
FREE_H = "(100vh - var(--top) - var(--bottom))"   # screen height left for the cards
SPEEDS = [0.25, 0.5, 1.0, 2.0]
# Modes offered under the camera in focus. Children, hazard, items and all alerts are built
# (overlays.MODES) but hidden until the team brings them back one by one (priorities 2026-10-01).
# Search Results is offered in Recordings only (user 2026-12-05: removed from the Live Feed).
SHOWN_MODES = {"live": ["normal", "tracking", "density"],
               "records": ["normal", "tracking", "density", "search"]}
FOLLOW_FRESH_S = 1.5    # a live picture older than this does not say where the followed person is


@st.cache_data(show_spinner="Preparing the cameras…")
def prepared(version: tuple) -> tuple[dict[str, CameraClock], dict]:
    """Clocks and the child-score timeline (rebuilt whenever a camera is processed again)."""
    con = connect()
    try:
        clocks = load_clocks(con)
        timeline = overlays.child_timeline(con, clocks, TH["child"], load_references(), 0.5) if clocks else {}
        return clocks, timeline
    finally:
        con.close()


@st.cache_data(ttl=10, show_spinner=False)
def settings() -> tuple[dict, dict, dict]:
    """Zones, child/adult reference lines and each density zone's people limit (YAML files, re-read
    every 10 s, not on every update; at once after the Settings page saved)."""
    zones = {k: load_zones(k) for k in TYPES}
    zone_max = {z.name: limits.zone_limits(z, site(), TH["density"]) for zs in zones["density"].values() for z in zs}
    return zones, load_references(), {"window_s": TH["density"]["window_s"], "limits": zone_max}


def people_counts(times: dict[str, float], scene: overlays.Scene,
                  groups: dict[str, list[str]]) -> tuple[dict[str, tuple[int, int | None]], dict[str, tuple[int, int]]]:
    """People in each picture now against the limits of the Settings page: camera -> (people, max
    or None) for every camera that has a limit or is in a group with one, and group -> (people, max)."""
    place = site()
    group_max = {g: limits.group_limit(place, g) if g != limits.NO_GROUP else None for g in groups}
    per_camera = {}
    for group, members in groups.items():
        for cam in members:
            own = limits.camera_limit(place, cam)
            if cam in getattr(scene, "live_samples", {}):
                sample = scene.live_samples[cam]
                if sample is not None and sample.rows is not None:
                    per_camera[cam] = (len(sample.rows), own)
                continue
            if (own or group_max[group]) and overlays.frame_index(scene.clocks[cam], times[cam])[1] == "live":
                people = len(overlays.View(scene.con, scene.clocks, times[cam]).current(cam))
                per_camera[cam] = (people, own)
    per_group = {g: (sum(per_camera[c][0] for c in members if c in per_camera), group_max[g])
                 for g, members in groups.items() if group_max[g] and
                 all(c not in getattr(scene, "live_samples", {}) or c in per_camera for c in members)}
    return per_camera, per_group


# ---------- small state helpers (plain session values survive play / pause restarts) ----------

def set_value(name: str, value) -> None:
    st.session_state[name] = value


def keep(name: str, widget_key: str) -> None:
    """Widget callback: copy the widget's value to a plain session value. Widget values are lost
    when play / pause restarts the page; the plain value survives and seeds the widget again."""
    value = st.session_state[widget_key]
    if value is None:                  # a segmented control can be clicked off: keep the last choice
        st.session_state[widget_key] = st.session_state[name]
    else:
        st.session_state[name] = value


def seed(widget_key: str, name: str) -> None:
    """Give a widget its value from the plain session value (call before creating the widget)."""
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state[name]


# ---------- the address bar (a link opens the same view: ?camera=cam02&mode=density) ----------

def url_view() -> dict[str, str]:
    """What the address bar says: ?group=Hall&page=2&camera=cam02&mode=density. A link opens the
    same view, so each screen of a video wall can show its own page or group."""
    ss, out = st.session_state, {}
    if ss.cam_page == "live":
        if ss.scope:
            out["group"] = ss.scope
        if ss.wall_page:
            out["page"] = str(ss.wall_page + 1)
    if ss.focus:
        out["camera"] = ss.focus
        if ss.mode != camera_default_mode(ss.cam_page, ss.focus):
            out["mode"] = ss.mode
    return out


def open_url_view(clocks: dict[str, CameraClock], page: str) -> None:
    """Take the group, page, camera and mode from the address bar when the page was opened with them."""
    ss, params = st.session_state, st.query_params.to_dict()
    if not params or params == ss.get("url_written"):
        return
    if params.get("group") and page == "live":
        ss.scope = params["group"]                    # (checked against the real groups in `screen`)
    if params.get("page", "").isdigit():
        ss.wall_page = max(int(params["page"]) - 1, 0)
    if params.get("camera") in clocks:
        if page == "records":
            ss.rec_cam, ss.rec_group = params["camera"], None
            ss.rec_gen += 1
        else:
            ss.focus = params["camera"]
    mode = params.get("mode", camera_default_mode(page, params.get("camera")))
    if mode in SHOWN_MODES[page]:
        ss.mode = mode
        ss.pop("mode_bar", None)
    ss.url_written = params


def write_url_view() -> None:
    want = url_view()
    if st.query_params.to_dict() != want:
        st.query_params.from_dict(want)
    st.session_state.url_written = want


def camera_default_mode(page, camera):
    if page == "live":
        entries = cameras()
        candidates = (entries.get(camera, {}),) if camera else entries.values()
        if any(sentry_live.is_live(entry) for entry in candidates):
            return "tracking"
    return "normal"


# ---------- clocks ----------

def live_times(clocks: dict[str, CameraClock]) -> dict[str, float]:
    """CCTV page: each camera loops its own clip, like a live feed."""
    elapsed = time.time() - st.session_state.live_t0
    return {cam: c.start + elapsed % max(c.end - c.start, 1e-6) for cam, c in clocks.items()}


def advance(t_to: float) -> None:
    """Records page: move the shared clock on by the real time since the last update; pause at the end."""
    ss, now = st.session_state, time.time()
    if ss.rec_playing:
        ss.rec_t += (now - ss.rec_last_wall) * ss.rec_speed
        if ss.rec_t >= t_to:
            ss.rec_t, ss.rec_playing = t_to, False
    ss.rec_last_wall = now


def toggle_play(t_from: float, t_to: float) -> None:
    ss = st.session_state
    ss.rec_playing = not ss.rec_playing
    ss.rec_last_wall = time.time()     # don't count the paused time
    if ss.rec_playing and ss.rec_t >= t_to - 0.05:
        ss.rec_t = t_from              # play at the end = watch again
        moved()


def skip(seconds: float, t_from: float, t_to: float) -> None:
    ss = st.session_state
    ss.rec_t = min(max(ss.rec_t + seconds, t_from), t_to)
    moved()


def moved() -> None:
    """The clock was moved by a button, not by the slider: the slider gets a new key, so the
    browser draws it afresh at the new time. (With the same key the browser kept its old position
    and sent it back with the next update, which undid the jump: back 10 s did nothing.)"""
    st.session_state.slider_gen = st.session_state.get("slider_gen", 0) + 1
    st.session_state.slider_fresh = True


def seek(key: str, t_from: float) -> None:
    """Slider callback: the operator clicked or dragged on the timeline. The slider is only an
    input: the server never moves it while playing (the browser's slider often ignored those
    moves, sat at an old time for seconds and sent it back, so playback jumped back: user,
    2026-10-11). The red playhead is drawn by timeline_html instead. After a seek the slider gets
    a new key, so a later click on the same spot still counts. A new slider first reports its
    start in the browser (it ignores the value it was given): that first report is not a click."""
    ss = st.session_state
    if key != f"t_slider_{ss.get('slider_gen', 0)}":
        return                         # the slider from before a jump, sending its old position once more
    fresh, ss.slider_fresh = ss.get("slider_fresh", False), False
    if (fresh and abs(ss[key] - t_from) < 0.05) or abs(ss[key] - ss.rec_t) < 0.05:
        return                         # the browser's default for a new slider / no move at all
    ss.rec_t = ss[key]
    moved()


def jump(t: float, camera_id: str) -> None:
    """Button callback: show a moment (e.g. when a search result was seen) on the Recordings page,
    paused, on that camera."""
    ss = st.session_state
    ss.rec_t, ss.rec_playing = t, False
    ss.rec_cam, ss.rec_group = camera_id, None      # (`screen` finds the camera's group)
    ss.rec_gen = ss.get("rec_gen", 0) + 1
    moved()
    ss.rec_day = clock_time(t).date()
    ss.goto = "records"


def pick_group(box: str) -> None:
    """Recordings, step 1: another group (its main camera is chosen until step 2 says otherwise)."""
    ss = st.session_state
    ss.rec_group, ss.rec_cam = ss[box], None
    ss.rec_gen += 1                                   # (the camera box is built again for the new group)
    rewind()


def pick_camera(box: str) -> None:
    """Recordings, step 2: another camera of the group."""
    st.session_state.rec_cam = st.session_state[box]
    rewind()


def pick_day(day: date) -> None:
    """Recordings, step 3: another day."""
    st.session_state.rec_day = day
    rewind()


def rewind() -> None:
    """A new choice of what to watch starts paused at the beginning."""
    ss = st.session_state
    ss.rec_t, ss.rec_playing = float("-inf"), False     # (`screen` moves it to the clip's start)
    moved()


def go(page: str) -> None:
    """Button callback: open another page. The page changes at the start of the next full run
    (app.main): changing it from inside the auto-updating camera area crashed Streamlit's page."""
    st.session_state.goto = page


# ---------- what the current view hides ----------

def hide(*keys: str) -> str:
    """CSS hiding keyed parts (and the wrapper Streamlit puts around a container) at once."""
    if not keys:
        return ""
    return ", ".join(f".st-key-{k}, [data-testid='stLayoutWrapper']:has(> .st-key-{k})" for k in keys) + \
        " {display: none !important;}"


def area_width() -> str:
    """Width of the camera area: the screen minus the camera list and the gaps (style.css)."""
    return "(100vw - (var(--list-w) + 3 * var(--gap)))"


def wall_pages(order: list[str], spot: bool, side: int) -> list[list[str]]:
    """The cameras of each page. Spotlight: the main camera (first) is on every page with the next
    few (`side`) others beside it; Grid: GRID_PAGE cameras per page."""
    if spot:
        others = order[1:]
        return [[order[0]] + others[i:i + side] for i in range(0, len(others), side)]
    return [order[i:i + GRID_PAGE] for i in range(0, len(order), GRID_PAGE)] or [[]]


def grid_shape(n: int, ratio: float) -> tuple[int, int]:
    """Columns and rows that give n cameras the biggest 16:9 pictures in an area `ratio` times as
    wide as it is high."""
    shapes = [(c, math.ceil(n / c)) for c in range(1, max(n, 1) + 1)]
    return max(shapes, key=lambda cr: min(ratio / cr[0], 16 / 9 / cr[1]))


def grid_css(page: str, on_page: list[str], first: str | None, spot: bool, per_page: int) -> str:
    """The wall as CSS. Every picture is exactly 16:9 (never cropped, never stretched); its width is
    the biggest that fits the camera area both ways, worked out by the browser from the screen size.
    Spotlight: the main camera big, `k` others stacked beside it so that their column is exactly as
    high as the big card. Grid: equal cards, columns chosen for the number of cameras. `per_page` =
    cameras on a full page, so the cards keep their size on a last, emptier page."""
    wide, own = area_width(), ""
    if first:        # the main camera comes first, wherever it is in the (fixed) order of the cards
        own = f".st-key-grid_view > [data-testid='stLayoutWrapper']:has(> .st-key-tile_{first}) {{order: -1;"
    if spot:
        k = max(2, min(SPOT_SIDE[page], per_page - 1))
        less = (k - 1) * (HEAD_PX + GAP_PX) * 16 / (9 * k)      # the side cards' extra headers and gaps, as width
        big = (f"min(({wide} - {GAP_PX + 4}px + {less:.2f}px) / {1 + 1 / k:.5f}, "
               f"({FREE_H} - {HEAD_PX}px) * 16 / 9)")
        return (f".st-key-grid_view {{display: grid !important; --big: {big}; "
                f"--side: calc(var(--big) / {k} - {less:.2f}px); "
                f"grid-template-columns: calc(var(--big) + 2px) calc(var(--side) + 2px);}}\n"
                f"{own} grid-row: span {k};}}\n")
    cols, rows = grid_shape(per_page, AREA_RATIO[page])
    width = (f"min(({wide} - {(cols - 1) * GAP_PX}px) / {cols} - 2px, "
             f"(({FREE_H} - {(rows - 1) * GAP_PX}px) / {rows} - {HEAD_PX}px) * 16 / 9)")
    return (f".st-key-grid_view {{display: grid !important; --w: {width}; "
            f"grid-template-columns: repeat({cols}, calc(var(--w) + 2px));}}\n" + (own + "}\n" if own else ""))





def thumbs_css(page: str) -> str:
    """The big camera exactly 16:9. Live Feed's focus view: as big as fits beside the column of the
    other cameras; that column is as wide as lets three uncropped cards share the height (more = it
    scrolls). Recordings: one camera only, as big as fits above its time bar, which is exactly as
    wide and sits right under it."""
    if page == "records":
        big = f"min({area_width()} - 2px, ({FREE_H} - {HEAD_PX}px - var(--below, 0px)) * 16 / 9)"
        return (f"[data-testid='stLayoutWrapper']:has(> .st-key-focus_main), "
                f"[data-testid='stLayoutWrapper']:has(> .st-key-playback) {{width: calc({big} + 2px) !important; "
                f"flex: 0 0 auto !important;}}")
    thumb = f"clamp(150px, (({FREE_H} - {2 * GAP_PX}px) / 3 - {HEAD_PX}px) * 16 / 9, 300px)"
    big = (f"min({area_width()} - {thumb} - {GAP_PX + 16}px, "
           f"({FREE_H} - {HEAD_PX}px - var(--below, 0px)) * 16 / 9)")
    return (f"[data-testid='stLayoutWrapper']:has(> .st-key-thumbs) {{width: calc({thumb} + 14px) !important; "
            f"flex: 0 0 calc({thumb} + 14px) !important;}} .st-key-thumbs {{width: 100% !important;}}\n"
            f"[data-testid='stLayoutWrapper']:has(> .st-key-focus_main) {{width: calc({big} + 2px) !important; "
            f"flex: 0 0 calc({big} + 2px) !important;}}")


def view_css(page: str, cams: list[str], wall: dict, groups: dict[str, list[str]], has_clips: bool,
             open_alerts: int, states: dict[str, str], group_people: dict[str, tuple[int, int]]) -> str:
    """The screen's state as a style sheet. It is the first thing every update sends, so parts of
    the other view disappear at once instead of when the update has finished. `wall` = what the
    camera area shows now (see `screen`)."""
    ss = st.session_state
    keys = ["grid_view", "layout_bar", "pager"] if ss.focus else ["focus_view"]
    keys += [] if ss.focus or ss.scope else ["back"]
    if page == "records":        # one camera and its time bar: no wall, no other cameras, nothing to go back to
        keys += ["grid_view", "layout_bar", "pager", "back", "thumbs"]
    keys += [] if len(wall["pages"]) > 1 else ["pager"]
    keys += [f"opt_{m}" for m in ("tracking", "search") if m != ss.mode]
    keys += [f"tile_{cam}" for cam in cams if cam not in wall["on_page"]]
    keys += [f"thumb_{cam}" for cam in cams if cam not in wall["thumbs"]]
    keys += [f"pick_{cam}" for cam in cams if cam not in wall["listed"]]
    keys += [f"area_{i}" for i, group in enumerate(groups.values()) if not set(group) & set(wall["listed"])]
    keys += [] if ss.search_open else ["cam_query_box"]
    # folded areas hide their cameras (not while searching: the matches stay visible)
    folded = [i for i, area in enumerate(groups) if area in ss.folded and not ss.cam_query.strip()]
    keys += [f"items_{i}" for i in folded]
    chevrons = " ".join(f".st-key-fold_{i} {{--chev: 'chevron_right';}}" for i in folded)
    # camera list: icon and dot coloured by the camera's state (camera_states)
    chevrons += " " + " ".join(f".st-key-pick_{cam} {{--state: var(--st-{state});}}" for cam, state in states.items())
    # groups with a people limit: "23 / 30" beside the group's name, red when over it
    chevrons += " " + " ".join(
        f".st-key-grp_{i} {{--count: '{group_people[g][0]} / {group_people[g][1]}';"
        f"{' --count-ink: var(--st-alert);' if group_people[g][0] > group_people[g][1] else ''}}}"
        for i, g in enumerate(groups) if g in group_people)
    if not has_clips:
        keys += ["playback"]
    below = 51 if ss.mode == "search" else 0     # under the big picture: the search's row (the mode bar floats)
    bell = ".st-key-bell button::after {display: block;}" if open_alerts else ""   # red dot on the bell
    if ss.scope and not ss.focus:     # a group view adds a back button to the full bar: the date and "Esc" give way
        bell += " .pill-date, .st-key-back kbd, .st-key-back [data-testid='stShortcut'] {display: none !important;}"
    grid = grid_css(page, wall["on_page"], wall["first"], wall["spot"], len(wall["pages"][0]))
    return (f"<style>{hide(*keys)}\n{grid}\n{thumbs_css(page)}\n"
            f".st-key-wall {{--below: {below}px; --live-word: '{'LIVE' if page == 'live' else 'REPLAY'}';}} "
            f"{bell} {chevrons}\n"
            f".st-key-play {{--svg: var(--i-{'pause' if ss.get('rec_playing') else 'play-solid'});}}</style>")


# ---------- pictures ----------

def drawn(cam: str, idx: int, state: str, mode: str, scene: overlays.Scene, width: int,
          key: str) -> tuple[bytes, str, bool] | None:
    """The tile's picture as JPEG + the mode's summary + alert flag. The last one of each tile is
    kept: while Records is paused the same picture is sent again without reading or drawing it."""
    hits = tuple(sorted((k, r["rank"], r["decision"]) for k, r in scene.search_hits.items())) if mode == "search" else ()
    sig = (cam, idx, state, mode, width, scene.follow if mode == "tracking" else None, hits, db_version())
    kept = st.session_state.setdefault("drawn", {})
    if key in kept and kept[key][0] == sig:
        return kept[key][1]
    if isinstance(scene.clocks[cam], recordings.ArchiveClock):
        if idx == -1:
            picture = np.zeros((max(90, round(width * 9 / 16)), width, 3), np.uint8)
            cv2.putText(picture, "No recording at this time", (16, picture.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (210,210,210), 2)
            return cv2.imencode(".jpg", picture)[1].tobytes(), "", False
        image = recordings.frame_image(scene.con, cam, idx)
    else:
        image = video(cam).frame_at(idx)
    if image is None:
        return None
    picture, note, alert_now = overlays.picture(image, idx, state, mode, cam, scene, width)
    jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()   # (OpenCV: faster than PIL)
    kept[key] = (sig, (jpeg, note, alert_now))
    return kept[key][1]


def live_video(cam, mode, scene, width, detailed, last_picture):
    """Only the image reruns at video speed. All controls belong to the slower wall fragment."""
    from src.dashboard.live_picture import render, tracking_sample
    system = sentry_live.runtime()
    raw = system.latest_video(cam)
    sample = (raw if mode == "normal" else
              tracking_sample(raw, system.latest(cam), last_picture.get("sample"), time.monotonic()))
    previous = last_picture.get("signature")
    signature = (sample.session, sample.sequence, sample.rows is not None) if sample else None
    if last_picture.pop("redraw", False) or "signature" not in last_picture or signature != previous:
        message = system.status(cam).get("message", "") if sample is None else ""
        trails = system.trails(cam) if mode == "tracking" and detailed and sample is not None else ()
        feet = system.feet_window(sample, scene.density["window_s"]) if mode == "density" else ()
        picture, note, _ = render(sample, cam, mode, scene, width, message, trails, feet, check_alerts=False)
        ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            st.caption("Waiting for camera video.")
            return ""
        last_picture.update(signature=signature, jpeg=jpeg.tobytes(), note=note,
                            captured_at=sample.captured_at if sample else 0, sample=sample)
    jpeg = last_picture["jpeg"]
    if sample is not None and (previous is None or previous[0] != sample.session):
        # The first real frame travels in the UI message, including when media requests are blocked.
        st.image("data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"), width="stretch")
    else:
        st.image(jpeg, width="stretch")
    return last_picture["note"]


def release_live_video(*, release_pose=True):
    lease = st.session_state.pop("live_video_lease", None)
    if lease:
        hub, owner = lease
        hub.retain(owner, set())
    if release_pose:
        lease = st.session_state.pop("live_pose_lease", None)
        if lease:
            runtime, owner = lease
            runtime.request_pose(owner)


def update_live_pose(camera):
    runtime = sentry_live.runtime()
    if not hasattr(runtime, "request_pose"):
        return
    lease = st.session_state.get("live_pose_lease")
    if lease and lease[0] is not runtime:
        lease[0].request_pose(lease[1])
        lease = None
    if lease is None:
        if camera is None:
            return
        lease = (runtime, secrets.token_urlsafe(18))
        st.session_state.live_pose_lease = lease
    runtime.request_pose(lease[1], camera)


def prepare_live_video(scene):
    from src.dashboard.live_stream import NATIVE_ROUTE_INSTALLED, local_origin
    scene.live_origin = local_origin(st.context.url) or local_origin(st.context.headers.get("Origin"))
    scene.video_lease = None
    if NATIVE_ROUTE_INSTALLED and scene.live_origin and scene.live_samples:
        runtime = sentry_live.runtime()
        if runtime.running and hasattr(runtime, "video_server"):
            try:
                hub = runtime.video_server()
            except OSError:
                hub = None
            if hub:
                lease = st.session_state.get("live_video_lease")
                if not lease or lease[0] is not hub:
                    release_live_video(release_pose=False)
                    lease = (hub, secrets.token_urlsafe(18))
                    st.session_state.live_video_lease = lease
                scene.video_lease = lease
                return
    release_live_video(release_pose=False)


def tile(cam: str, t: float, mode: str, scene: overlays.Scene, width: int, key: str,
         button: str | None = None, active: bool = False, strip: bool = False) -> str:
    """One camera picture with its name on it; `button` = key of an invisible button over the
    whole picture that puts this camera in focus (an expand icon in the header shows it);
    `active` = outlined (the camera in focus); `strip` = the reference's info strip over the
    bottom left of the picture (Spotlight's big camera). Returns the mode's summary ('12 people')."""
    live_camera = cam in getattr(scene, "live_samples", {})
    stream = None
    if live_camera:
        sample = scene.live_samples[cam]
        state = "live" if sample is not None else "off"
        alert_now = sample is not None and bool(scene.active_alerts(cam, sample.timestamp))
        scene.live_tile_keys.add(key)
        if scene.video_lease:
            from src.dashboard.live_stream import VideoView
            hub, owner = scene.video_lease
            view = VideoView(cam, mode, min(960, width), key == "big", scene.follow, scene.trail_s,
                             scene.zones, scene.density, scene.search_hits,
                             show_pose=getattr(scene, "pose_camera", None) == cam)
            stream = hub.register(owner, key, scene.live_origin, view)
    else:
        idx, state = overlays.frame_index(scene.clocks[cam], t)
        result = drawn(cam, idx, state, mode, scene, width, key)
    with st.container(key=key):
        if not live_camera:
            if result is None:
                st.warning(f"{camera_title(cam)}: could not read frame {idx}. Check that its video files "
                           f"are still in the folder set in config/cameras.yaml.")
                return ""
            jpeg, note, alert_now = result
        status = "no picture" if state != "live" else "alert" if alert_now else "live"
        dot = {"no picture": "off", "alert": "alert", "live": "live"}[status]
        expand = '<span class="ms expand" aria-hidden="true">fullscreen</span>' if button and not active else ""
        count = ""
        if state == "live" and scene.counts.get(cam, (0, None))[1]:      # the camera has a people limit
            people, most = scene.counts[cam]
            count = (f'<span class="count{" over" if people > most else ""}" title="People in the picture now / '
                     f'the limit of this camera">{people} / {most}</span>')
        recent = stream[2] if stream else ""
        if live_camera and not recent:
            last_confirmed = getattr(sentry_live.runtime(), "last_confirmed", None)
            if last_confirmed:
                recent = last_confirmed(cam, sample)
        if recent:
            count += f'<span class="recent-id" title="{escape(recent)}">{escape(recent)}</span>'
        native_class = " video-ready" if stream and stream[3] else ""
        # the state's word (LIVE / REPLAY / ALERT / NO VIDEO) comes from style.css + view_css
        st.html(f'<div class="tile-head{native_class}{" active" if active else ""}"><span class="ms" aria-hidden="true">videocam</span>'
                f'<span class="name" translate="no">{camera_title(cam)}</span>'
                f'<span class="area">{escape(camera_area(cam))}</span>'
                f'<span class="end">{count}<span class="state {dot}" aria-hidden="true"></span>{expand}</span>'
                f'<span class="sr-only">, {status}</span></div>')
        if live_camera:
            displays = st.session_state.setdefault("live_wall_displays", {})
            view = (cam, mode, width, scene.follow, getattr(scene, "pose_camera", None) == cam)
            if key not in displays or displays[key]["view"] != view:
                displays[key] = {"view": view}
            displays[key]["redraw"] = True  # follow, search and zones can change on control updates
            tick = LIVE_VIDEO_TICK_S if sentry_live.runtime().running and not (stream and stream[3]) else None
            with st.container(key=f"video_canvas_{key}", gap=None):
                if tick is None:
                    # Re-registering the child with run_every=None leaves its browser timer alive.
                    # Omit the child when native video is healthy so parent cleanup stops its timer.
                    note = live_video(cam, mode, scene, width, key == "big", displays[key])
                else:
                    note = st.fragment(run_every=tick)(live_video)(cam, mode, scene, width, key == "big", displays[key])
                if stream:
                    url, stream_note, _, _ = stream
                    st.html(f'<img class="native-camera" src="{escape(url)}" alt="" loading="eager">')
                    note = stream_note or note
        else:
            st.image(jpeg, width="stretch")
        if strip:
            st.html(f'<div class="strip" aria-hidden="true"><span class="state {dot}"></span>'
                    f'<span translate="no">{camera_title(cam)}</span><span>{escape(camera_area(cam))}</span></div>')
        if button:
            st.button(f"Open {camera_title(cam)}", key=button, on_click=set_value, args=("focus", cam))
    return note


def grid(cams: list[str], wall: dict, times: dict[str, float], scene: overlays.Scene) -> None:
    """The cameras of the current page. Every camera keeps its (empty, hidden) place in every
    update; the main camera is put first by CSS (`grid_css`), not by moving it."""
    layout = st.session_state.layout
    with st.container(horizontal=True, wrap=True, gap=None, key="grid_view"):
        if st.session_state.focus:
            return                                   # (hidden; emptied after this update)
        big = wall["first"] if wall["spot"] else None                     # Spotlight: the main one big
        for cam in cams:
            if cam in wall["on_page"]:
                width = WIDTH["big" if cam == big else layout]
                mode = "tracking" if cam in getattr(scene, "live_samples", {}) else "normal"
                tile(cam, times[cam], mode, scene, width, f"tile_{cam}", button=f"open_{cam}", strip=cam == big)
            else:
                st.container(key=f"tile_{cam}")
        ready()


def focus_view(focus: str | None, cams: list[str], thumbs: list[str], times: dict[str, float],
               scene: overlays.Scene, con) -> None:
    ss = st.session_state
    with st.container(horizontal=True, gap="small", wrap=False, key="focus_view"):
        if not focus:
            return                                   # (hidden; emptied after this update)
        with st.container(key="focus_main"):
            seed("mode_bar", "mode")
            mode = ss.mode
            # the mode bar floats over the bottom of the big picture, like the reference's name strip
            with st.container(key="big_wrap"):
                big = st.container()           # drawn last: the mode's options fill the scene first
                mode_row = st.container(horizontal=True, vertical_alignment="center", key="mode_row")
            with mode_row:
                st.segmented_control("Mode", SHOWN_MODES[ss.cam_page], format_func=lambda m: overlays.MODES[m][0],
                                     key="mode_bar", on_change=keep, args=("mode", "mode_bar"),
                                     label_visibility="collapsed")
                # tracking's person box sits in the mode bar's row: no extra row, a bigger camera
                with st.container(horizontal=True, vertical_alignment="center", key="opt_tracking"):
                    if mode == "tracking":
                        tracking_options(focus, scene)
            with st.container(horizontal=True, vertical_alignment="center", key="opt_search"):
                if mode == "search":
                    search_options(con, scene)
            with big:
                note = tile(focus, times[focus], mode, scene, WIDTH["big"], "big")
            with mode_row:                     # what the mode sees now, e.g. '12 people'
                st.space("stretch")
                if note:
                    st.html(f'<span class="mode-note" title="{escape(note)}">{escape(note)}</span>', width="content")
        with st.container(width=300, key="thumbs"):
            for cam in cams:                    # (the cameras of the group in view; the others keep an empty place)
                if cam in thumbs:
                    thumb_mode = "tracking" if cam in getattr(scene, "live_samples", {}) and mode != "normal" else "normal"
                    tile(cam, times[cam], thumb_mode, scene, WIDTH["thumb"], f"thumb_{cam}", button=f"switch_{cam}",
                         active=cam == focus)
                else:
                    st.container(key=f"thumb_{cam}")
        ready()


def ready() -> None:
    """Last element of a view: the view is shown (faded in) only once everything before it has arrived."""
    st.html('<span class="view-ready" aria-hidden="true"></span>', width="content")


def follow_camera(focus: str | None, person: int | None, samples: dict, now: float) -> str | None:
    """Live Feed while a person is followed: the camera to show big. A live number is the same
    person on every camera, so the big picture goes with them: it stays on the camera in focus
    while that one shows the person, and moves once only another camera shows them (their biggest
    box wins). While no camera shows them it stays where it is."""
    if person is None or focus not in samples:
        return focus
    from src.dashboard.live_picture import followed_row
    seen = {}
    for cam in sorted(samples):
        sample = samples[cam]
        if sample is None or sample.rows is None or not 0 <= now - sample.captured_at <= FOLLOW_FRESH_S:
            continue
        sizes = [(row["bbox"][2] - row["bbox"][0]) * (row["bbox"][3] - row["bbox"][1]) for row in sample.rows
                 if followed_row(row, person)]
        if sizes:
            seen[cam] = max(sizes)
    return focus if focus in seen or not seen else max(seen, key=seen.get)


def tracking_options(focus: str, scene: overlays.Scene) -> None:
    """Follow one person (their whole path so far). A live number is followed on every camera
    (`follow_camera` moves the big picture with them); a recorded one belongs to its own camera.
    Reverse tracking comes back in Phase 5 (a button that does nothing yet was removed: user)."""
    pid = st.number_input("Follow person", min_value=0, step=1, value=None, placeholder="Person ID…",
                          key="follow_pid", label_visibility="collapsed", width=150)
    live = focus in getattr(scene, "live_samples", {})
    scene.follow = (None if live else focus, int(pid)) if pid is not None else None
    if live:
        st.session_state.setdefault("pose_visible", False)
        seed("show_pose", "pose_visible")
        visible = st.toggle("Show pose", key="show_pose", on_change=keep, args=("pose_visible", "show_pose"),
                            help="Show body joints on this live camera. Fall detection continues when hidden.")
        if visible:
            scene.pose_camera = focus
            pose = sentry_live.runtime().status(focus)
            if pose.get("pose_state") == "unavailable":
                st.caption(pose.get("pose_message") or "Pose is unavailable.")


def search_options(con, scene: overlays.Scene) -> None:
    rows = data.recent_search_choices(con)
    if not rows:
        st.caption("No searches yet. Make one on the Search page.")
        return
    labels = {sid: f"#{sid} · {kind} · {(q_en or q or '')[:50]}" for sid, kind, q, q_en in rows}
    sid = st.selectbox("Search to show", list(labels), format_func=labels.get, key="wall_search",
                       label_visibility="collapsed", width=320)
    results = [r for r in data.search.results(con, sid) if r["decision"] != "rejected"]
    scene.search_hits = {(r["camera_id"], r["person_id"]): r for r in results}
    for r in results:
        st.button(f"#{r['rank']} · {camera_title(r['camera_id'])} · P{r['person_id']}", key=f"jump_{sid}_{r['rank']}",
                  help=f"Watch this person in Records (seen {fmt_time(r['t_start'])} – {fmt_time(r['t_end'])})",
                  on_click=jump, args=((r["t_start"] + r["t_end"]) / 2, r["camera_id"]))


# ---------- bars ----------

def camera_panel(page: str, groups: dict[str, list[str]]) -> None:
    """Left column, like the reference design's list: a title with a search button (opens the search
    box), then a tree in its own box: each area a folder row that folds its cameras in and out,
    the cameras indented under it. Click a camera to open it, click it again for all cameras. The
    page's name (the open tab at the top) is its hidden heading. Every row is always drawn;
    view_css hides the closed search box and folded areas (fixed places = smooth updates)."""
    with st.container(width=225, gap="xxsmall", key="cam_panel"):
        st.html(f'<h1 class="sr-only">{"Live Feed" if page == "live" else "Recordings"}</h1>')
        with st.container(horizontal=True, vertical_alignment="center", key="panel_head"):
            st.header("Cameras", anchor=False)
            st.space("stretch")
            st.button("Search Cameras", key="panel_search", type="tertiary", help="Search the cameras",
                      on_click=toggle_search)
        entries = cameras()
        if page == "live" and any(sentry_live.is_live(v) for v in entries.values()):
            sentry_live.connection_controls(entries)
        seed("cam_query_box", "cam_query")
        st.text_input("Search camera", key="cam_query_box", placeholder="Search camera…", autocomplete="off",
                      label_visibility="collapsed", on_change=keep, args=("cam_query", "cam_query_box"))
        with st.container(gap="xxsmall", key="cam_tree"):
            for i, (area, group) in enumerate(groups.items()):
                with st.container(gap="xxsmall", key=f"area_{i}"):
                    # the group's name shows only that group on the wall (again = all cameras);
                    # the arrow beside it folds its cameras in the list
                    with st.container(horizontal=True, gap=None, vertical_alignment="center", key=f"ghead_{i}"):
                        st.button(area, key=f"grp_{i}", width="stretch", on_click=set_scope, args=(area,),
                                  type="secondary" if st.session_state.scope == area else "tertiary")
                        st.button(f"Fold {area}", key=f"fold_{i}", type="tertiary", on_click=fold, args=(area,))
                    with st.container(gap="xxsmall", key=f"items_{i}"):
                        for cam in group:
                            item(camera_label(cam), cam)


def record_panel(groups: dict[str, list[str]], days: list[date]) -> None:
    """Recordings' left column: choose what to watch in three steps: the group, a camera of it,
    then one of the days that camera has a recording (newest first; other days are not listed)."""
    ss = st.session_state
    with st.container(width=225, gap="xxsmall", key="cam_panel"):
        st.html('<h1 class="sr-only">Recordings</h1>')
        with st.container(horizontal=True, vertical_alignment="center", key="panel_head"):
            st.header("Recordings", anchor=False)
        with st.container(gap="xsmall", key="rec_pick"):
            st.html('<span class="step"><b>1</b>Group</span>')
            # The boxes get a new key whenever the choice was made elsewhere (a link, a search result,
            # another group): a box whose value is set from here reports its first option back.
            box = f"rec_group_box_{ss.rec_gen}"
            st.selectbox("Group", list(groups), index=list(groups).index(ss.rec_group), key=box, on_change=pick_group,
                         args=(box,), label_visibility="collapsed")
            st.html('<span class="step"><b>2</b>Camera</span>')
            box, members = f"rec_cam_box_{ss.rec_gen}", groups[ss.rec_group]
            st.selectbox("Camera", members, index=members.index(ss.rec_cam), key=box, format_func=camera_label,
                         on_change=pick_camera, args=(box,), label_visibility="collapsed")
            st.html(f'<span class="step"><b>3</b>Date<i>{len(days)} day{"" if len(days) == 1 else "s"} recorded</i></span>')
            with st.container(gap="xxsmall", key="rec_days"):
                for day in reversed(days[-90:]):
                    st.button(short_date(day), key=f"day_{day:%Y%m%d}", width="stretch", on_click=pick_day, args=(day,),
                              type="secondary" if day == ss.rec_day else "tertiary")


def camera_states(cams: list[str], times: dict[str, float], scene: overlays.Scene, con) -> dict[str, str]:
    """Each camera's state for the list: alert (an alert on it now), check (undecided alerts),
    live (picture, nothing to check) or off (no picture at this time)."""
    undecided = data.undecided_by_camera(con)
    states = {}
    for cam in cams:
        if cam in getattr(scene, "live_samples", {}):
            available = scene.live_samples[cam] is not None
        else:
            available = overlays.frame_index(scene.clocks[cam], times[cam])[1] == "live"
        if not available:
            states[cam] = "off"
        elif scene.active_alerts(cam, times[cam]):
            states[cam] = "alert"
        else:
            states[cam] = "check" if undecided.get(cam) else "live"
    return states


def toggle_search() -> None:
    """Search button: open the search box, or close it and show every camera again."""
    ss = st.session_state
    ss.search_open = not ss.search_open
    if not ss.search_open:
        ss.cam_query = ss.cam_query_box = ""


def set_scope(area: str) -> None:
    """Group row: show only this group's cameras on the wall; the open group, clicked again = all."""
    ss = st.session_state
    ss.scope = None if ss.scope == area else area
    ss.focus, ss.wall_page = None, 0


def go_back() -> None:
    """Back button / Esc: from one camera to the wall, then from a group to all cameras."""
    ss = st.session_state
    if ss.focus:
        ss.focus = None
    else:
        ss.scope, ss.wall_page = None, 0


def turn(step: int, n_pages: int) -> None:
    """Page arrows of the wall."""
    ss = st.session_state
    ss.wall_page = min(max(ss.wall_page + step, 0), n_pages - 1)


def fold(area: str) -> None:
    """Area row: fold its cameras in or out."""
    folded = st.session_state.folded
    st.session_state.folded = [a for a in folded if a != area] if area in folded else folded + [area]


def item(label: str, cam: str) -> None:
    """A camera row: opens the camera; the open one, clicked again, goes back to all cameras."""
    chosen = st.session_state.focus == cam
    st.button(label, key=f"pick_{cam}", width="stretch", type="secondary" if chosen else "tertiary",
              on_click=set_value, args=("focus", None if chosen else cam))


def top_bar(page: str, open_alerts: int, n_pages: int) -> None:
    """The page's buttons, shown at the right end of the tab bar at the top (style.css places them
    there, so the cameras lose no height). Every control is always there (in the same place);
    view_css hides the ones not used now. Records' clock is in its time bar."""
    with st.container(horizontal=True, vertical_alignment="center", key="top_bar"):
        ss = st.session_state
        back = ss.scope if ss.focus and ss.scope else "All Cameras"       # (one step back: see go_back)
        st.button(back, key="back", shortcut="Escape", help=f"Back to {back} (Esc)", on_click=go_back)
        with st.container(horizontal=True, vertical_alignment="center", gap=None, key="pager"):
            st.button("Previous Page", key="page_prev", help="Previous page of cameras", on_click=turn,
                      args=(-1, n_pages), disabled=ss.wall_page <= 0)
            st.html(f'<span class="page-no" aria-live="polite">{ss.wall_page + 1} / {n_pages}</span>', width="content")
            st.button("Next Page", key="page_next", help="Next page of cameras", on_click=turn,
                      args=(1, n_pages), disabled=ss.wall_page >= n_pages - 1)
        if page == "live":
            now = datetime.now()
            st.html(f'<div class="pill"><span class="pill-date"><span class="ms" aria-hidden="true">calendar_month</span>'
                    f'{short_date(now)}<span class="sep" aria-hidden="true">|</span></span><b>{now:%H:%M:%S}</b>'
                    f'<span class="live-tag"><span class="live-dot" aria-hidden="true"></span>LIVE</span></div>',
                    width="content")
        st.button(f"{open_alerts} **undecided alerts**", key="bell", help="Undecided alerts: open the Alerts page",
                  on_click=go, args=("alerts",))
        seed("layout_bar", "layout")
        st.segmented_control("Layout", list(LAYOUTS), format_func=LAYOUTS.get, key="layout_bar",
                             on_change=keep, args=("layout", "layout_bar"), label_visibility="collapsed")


def playback_bar(span: tuple[float, float], main: str, clock: CameraClock) -> None:
    """Records: one time bar at the bottom, like the user's reference. Top row: the camera the
    timeline follows, the transport (start / back 10 s / play / forward 10 s / end) in the middle,
    the clock and speed on the right. Below: the timeline of that one camera (the camera in focus,
    else the first one shown; one bar, however many cameras there are) with a time ruler and a
    red playhead (= the slider)."""
    ss = st.session_state
    t_from, t_to = span
    with st.container(key="playback"):
        with st.container(horizontal=True, vertical_alignment="center", key="pb_row"):
            with st.container(horizontal=True, vertical_alignment="center", key="pb_left"):
                st.html(f'<span class="pb-cam"><span class="ms" aria-hidden="true">videocam</span>'
                        f'<b translate="no">{camera_title(main)}</b><span>{escape(camera_area(main))}</span></span>',
                        width="content")
            with st.container(horizontal=True, vertical_alignment="center", gap="xxsmall", key="transport"):
                st.button("Go to Start", key="to_start", help="Go to the start", on_click=skip,
                          args=(-math.inf, t_from, t_to))
                st.button("Back 10 Seconds", key="back10", help="Back 10 seconds", on_click=skip,
                          args=(-10, t_from, t_to))
                st.button("Pause" if ss.rec_playing else "Play", key="play", on_click=toggle_play,
                          args=(t_from, t_to), help="Pause" if ss.rec_playing else "Play")
                st.button("Forward 10 Seconds", key="fwd10", help="Forward 10 seconds", on_click=skip,
                          args=(10, t_from, t_to))
                st.button("Go to End", key="to_end", help="Go to the end", on_click=skip,
                          args=(math.inf, t_from, t_to))
            with st.container(horizontal=True, vertical_alignment="center", key="pb_right"):
                st.html(f'<span class="clock">{clock_time(ss.rec_t):%H:%M:%S}</span>', width="content")
                # default = the chosen speed (not seeded): if the box ever falls back to its default, it
                # still shows the speed in use (it once showed 0.25x, the first option, while playing at 1x)
                st.selectbox("Speed", SPEEDS, index=SPEEDS.index(ss.rec_speed), key="speed_box", on_change=keep,
                             args=("rec_speed", "speed_box"), format_func=lambda v: f"{v:g}x",
                             label_visibility="collapsed", width=80)
        with st.container(key="timeline"):
            st.html(timeline_html(t_from, max(t_to, t_from + 0.1), clock, ss.rec_t))
            key = f"t_slider_{ss.get('slider_gen', 0)}"     # (new key after a jump: see `moved`, `seek`)
            if key not in ss:                                # set once: the server never moves it (see `seek`)
                ss[key] = min(max(round(ss.rec_t, 1), t_from), max(t_to, t_from))
            st.slider("Time", t_from, max(t_to, t_from + 0.1), key=key, step=0.1, on_change=seek, args=(key, t_from),
                      format="%.1f\u00a0s", label_visibility="collapsed")


def timeline_html(t_from: float, t_to: float, clock: CameraClock, now: float) -> str:
    """The ruler (at most 8 labels on round times, 5 small ticks between them), the bar where the
    camera has video, and the red playhead at `now`. Positions are % of the slider's range (inset
    by half its handle, style.css), so a click on the slider lands where the operator points."""
    span = t_to - t_from
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200) if span / s <= 8), 14400)
    fmt = "%H:%M:%S" if step < 60 else "%H:%M"
    pos = lambda t: f"{(t - t_from) / span * 100:.3f}%"
    first, minor = math.ceil(t_from / step) * step, step / 5
    labels = "".join(f'<span class="tick" style="left: {pos(t)}">{clock_time(t):{fmt}}</span>'
                     for t in (first + i * step for i in range(int(span // step) + 1)) if t_from <= t <= t_to)
    marks = "".join(f'<i class="{"major" if k % 5 == 0 else ""}" style="left: {pos(k * minor)}"></i>'
                    for k in range(math.ceil(t_from / minor), int(t_to // minor) + 1))
    start, end = max(clock.start, t_from), min(clock.end, t_to)
    bar = f'<span style="left: {pos(start)}; width: {(end - start) / span * 100:.3f}%"></span>' if end > start else ""
    if isinstance(clock, recordings.ArchiveClock):
        bar = "".join(f'<span style="left: {pos(first)}; width: {max(0.05,(last-first)/span*100):.3f}%"></span>'
                      for first,last in clock.intervals)
    frac = min(max((now - t_from) / span, 0.0), 1.0)
    return (f'<div class="ruler" aria-hidden="true">{labels}</div><div class="marks" aria-hidden="true">{marks}</div>'
            f'<div class="cover" aria-hidden="true">{bar}</div>'
            f'<div class="playhead" aria-hidden="true" style="left: calc(5.5px + (100% - 11px) * {frac:.5f})"></div>')


def notify(open_alerts: int) -> None:
    """A short message when new alerts come in (a toast is also read out by screen readers)."""
    ss = st.session_state
    new = open_alerts - ss.get("alerts_seen", open_alerts)
    if new > 0:
        st.toast(f"{new} new alert{'s' if new > 1 else ''} to check: open the bell at the top right.")
    ss.alerts_seen = open_alerts


# ---------- the page ----------

def screen(page: str, clocks: dict[str, CameraClock], timeline: dict) -> None:
    if page == "records" and not project_config.is_demo():
        with closing(connect()) as archive_connection:
            _screen(page, clocks, timeline, archive_connection)
    else:
        _screen(page, clocks, timeline, None)


def _screen(page: str, clocks: dict[str, CameraClock], timeline: dict, archive_connection) -> None:
    ss = st.session_state
    if ss.get("goto"):
        st.rerun(scope="app")            # another page was asked for: app.main opens it
    clocks = {c: k for c, k in clocks.items() if c in cameras()}   # a camera removed in Settings is not shown
    samples = {}
    days, span, by_group = [], (0.0, 0.0), {}
    if page == "records":
        # Recordings shows one camera: the group's and camera's choice (left column), then a day
        # that camera has a recording (recordings.days). The stored clip plays for any such day.
        for cam in camera_order(clocks):
            by_group.setdefault(camera_area(cam), []).append(cam)
        if ss.rec_group not in by_group:
            ss.rec_group = camera_area(ss.rec_cam) if ss.rec_cam in clocks else next(iter(by_group))
        if ss.rec_cam not in by_group[ss.rec_group]:
            ss.rec_cam = limits.group_main(site(), ss.rec_group, by_group[ss.rec_group])
        clock = clocks[ss.rec_cam]
        days = (recordings.recorded_days(archive_connection, ss.rec_cam)
                if archive_connection is not None else
                recordings.days(cameras()[ss.rec_cam], date.today(), clock_time(clock.start).date()))
        if ss.rec_day not in days:
            ss.rec_day = days[-1] if days else None
        if archive_connection is not None:
            clocks = {cam: recordings.ArchiveClock(archive_connection, cam, ss.rec_day) for cam in clocks}
            clock = clocks[ss.rec_cam]
        span = (clock.start, clock.end)
        ss.rec_t = min(max(ss.rec_t, span[0]), span[1])
        advance(span[1])
        times = {cam: ss.rec_t for cam in clocks}
        ss.focus = ss.rec_cam if ss.rec_day else None
    else:
        entries = cameras()
        live = [c for c in clocks if sentry_live.is_live(entries[c])]
        times = live_times({cam:c for cam,c in clocks.items() if cam not in live})
        if live:
            system = sentry_live.runtime()
            samples = {cam: system.latest(cam) for cam in live}
            if ss.mode == "tracking":     # the big picture goes with the followed person
                ss.focus = follow_camera(ss.focus, ss.get("follow_pid"), samples, time.monotonic())
            now = time.time()
            times.update({cam: sample.timestamp if sample is not None else now
                          for cam, sample in samples.items()})
    cams = sorted(clocks)                # (fixed order of the cards and list rows: fixed places)
    query = ss.cam_query.strip().lower()
    listed = [c for c in cams if query in f"{camera_label(c)} {camera_area(c)} {c}".lower()]
    groups: dict[str, list[str]] = {}
    for cam in camera_order(clocks):     # (the main camera's group first in the list)
        groups.setdefault(camera_area(cam), []).append(cam)
    if ss.focus not in clocks:
        ss.focus = None
    # the wall shows all cameras, or one group (click its name in the list); a camera opened from
    # another group ends the group view
    if page == "live" and (ss.scope not in groups or (ss.focus and ss.focus not in groups[ss.scope])):
        ss.scope = None
    scoped = groups[ss.scope] if ss.scope in groups and page == "live" else cams
    shown = [c for c in scoped if c in listed]
    first = limits.group_main(site(), ss.scope, shown)           # big in Spotlight, first in Grid
    order = ([first] if first else []) + sorted(c for c in shown if c != first)
    if ss.layout not in LAYOUTS:         # a layout that was removed ("2 per row")
        ss.layout = "spot"
        ss.pop("layout_bar", None)
    con = connect()
    try:
        open_alerts = data.undecided_count(con)
        zones, refs, density = settings()
        scene = overlays.Scene(con, clocks, zones, density, overlays.ChildTimeline(timeline),
                               alert_log.list_alerts(con), refs)
        scene.live_samples = samples
        scene.pose_camera = None
        scene.live_tile_keys = set()
        prepare_live_video(scene)
        scene.counts, group_people = people_counts(times, scene, groups)
        states = camera_states(cams, times, scene, con)
        spot = ss.layout == "spot" and len(order) > 1
        pages = wall_pages(order, spot, SPOT_SIDE[page])
        ss.wall_page = min(ss.wall_page, len(pages) - 1)
        wall = {"pages": pages, "on_page": pages[ss.wall_page], "first": first, "spot": spot, "listed": listed,
                "thumbs": shown + ([ss.focus] if ss.focus and ss.focus not in shown else [])}
        if page == "records":
            wall["thumbs"] = []                       # (one camera only: the others are not drawn at all)
        st.markdown(view_css(page, cams, wall, groups, page == "live" or bool(ss.focus), open_alerts, states,
                             group_people),
                    unsafe_allow_html=True)   # first!
        if project_config.is_demo():
            notify(open_alerts)
        with st.container(horizontal=True, gap=None, wrap=False, key="screen"):
            if page == "records":
                record_panel(by_group, days)
            else:
                camera_panel(page, groups)
            with st.container(key="wall"):
                top_bar(page, open_alerts, len(pages))
                with st.container(key="notice"):
                    if page == "live" and samples:
                        runtime = sentry_live.runtime()
                        if runtime.running:
                            pending = [camera_label(cam) for cam in samples
                                       if runtime.status(cam).get("state") == "authentication_failed"]
                            if pending:
                                st.warning(f"Camera login rejected for {', '.join(pending)}. Open Camera connection.")
                            identity_state, identity_message = runtime.system.identity_health()
                            if identity_state == "unavailable":
                                st.warning(identity_message)
                            fall_unavailable = [camera_label(cam) for cam in samples
                                                if runtime.status(cam).get("fall_state") == "unavailable"]
                            if fall_unavailable:
                                st.warning("Fall detection is unavailable on " + ", ".join(fall_unavailable)
                                           + ". Check the local pose model and fall settings.")
                        else:
                            st.caption("Open Camera connection to sign in and view the live feeds.")
                    if page == "records" and not ss.focus:
                        st.info(f"{camera_title(ss.rec_cam)} has no recordings yet. Switch Recording on for it in "
                                f"Settings, or choose another camera.")
                    elif page == "live" and not shown and not ss.focus:
                        st.info("No camera matches the search. Clear the search box to see all cameras.")
                grid(cams, wall, times, scene)
                focus_view(ss.focus, cams, wall["thumbs"], times, scene, con)
                update_live_pose(scene.pose_camera if page == "live" else None)
                displays = ss.get("live_wall_displays", {})
                for key in displays.keys() - scene.live_tile_keys:
                    del displays[key]
                if scene.video_lease:
                    hub, owner = scene.video_lease
                    hub.retain(owner, scene.live_tile_keys)
                if page == "records":
                    if ss.focus:               # (no recording: no time bar)
                        playback_bar(span, ss.focus, clocks[ss.focus])
        write_url_view()
    finally:
        con.close()


def camera_page(page: str) -> None:
    entries = cameras()
    live = {cam: CameraClock(0., 1., 1, 960, 540) for cam, entry in entries.items()
            if sentry_live.is_live(entry)}
    if live and len(live) == len(entries):
        clocks, timeline = live, {}
    else:
        clocks, timeline = prepared(results_version())
        if page == "live":
            clocks = {**clocks, **live}
    if not any(c in cameras() for c in clocks):
        with st.container(key="screen"):
            if project_config.is_demo():
                st.info("No processed video yet. Run: python -m src.pipeline.run all")
            else:
                st.info("Add a camera in Settings to see its feed here.")
        return
    ss = st.session_state
    initial_mode = "tracking" if page == "live" and live else "normal"
    for name, value in {"focus": None, "mode": initial_mode, "layout": "spot", "cam_query": "",
                        "search_open": False, "folded": [], "scope": None, "wall_page": 0,
                        "live_t0": time.time(), "rec_t": min(c.start for c in clocks.values()),
                        "rec_playing": False, "rec_speed": 1.0, "rec_last_wall": time.time(),
                        "rec_day": None, "rec_cam": None, "rec_group": None, "rec_gen": 0, "cam_page": None}.items():
        ss.setdefault(name, value)
    if ss.cam_page != page:              # Live Feed keeps its own open camera: Recordings always has one open
        if ss.cam_page == "live":
            ss.live_focus = ss.focus
        ss.focus = ss.get("live_focus") if page == "live" else None
        ss.cam_page = page
    if ss.mode not in SHOWN_MODES[page]:     # Search Results, chosen in Recordings: not on the Live Feed
        ss.mode = camera_default_mode(page, ss.focus)
        ss.pop("mode_bar", None)
    open_url_view(clocks, page)
    # Updates run all the time, also while Records is paused (then each picture is reused, see
    # `drawn`): switching updates on/off needs a full page restart, which rebuilt the whole screen.
    controls_tick = LIVE_CONTROLS_TICK_S if page == "live" and live and len(live) == len(clocks) else TICK_S
    st.fragment(run_every=controls_tick)(screen)(page, clocks, timeline)


def live_page() -> None:
    camera_page("live")


def records_page() -> None:
    camera_page("records")
