"""The Settings page: cameras, camera groups, capacity zones and people limits.

- Cameras: add, remove, name, put in a group, pick the main camera (big in Spotlight), people limit.
- Groups (e.g. a room seen by two cameras): add, rename, remove, people limit for the whole group.
- Capacity zones (user's name, 2026-11-15; "counting areas" before): draw a rectangle or polygon on a camera's picture, name it, set its limit.
- Default limits: used by every area / camera / group that has no limit of its own.

Everything is saved as it is changed, to config/cameras.yaml and config/zones.yaml (the files the
features read). Alerts come from replaying the stored video against the people limits (areas,
cameras, groups): that replay runs by itself after every save (under a second), so the bell, the
Alerts page and the red ALERT on a camera card follow the limits at once. "Re-check Recordings"
runs it by hand. Only when alerts already carry the operator's Confirm / Reject does it ask first.

Every widget's key ends in a number that grows with each save (`key`), so after a save all
widgets are built again from the files and can never show an older value.
"""
import base64
import hashlib
from datetime import date, datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src import config
from src.dashboard.data import alerts as alert_log
from src.dashboard import common, data
from src.dashboard.data import recordings
from src.dashboard.common import camera_title, connect
from src.features import limits
from src.features.zones import parse_name

HERE = Path(__file__).parent
LIMIT_FEATURES = ["density", "occupancy"]            # what "Re-check Recordings" replays
NO_GROUP = "No group"
DRAW_HTML = """
<div class="draw" tabindex="0">
  <div class="bar">
    <button type="button" data-tool="rect">Rectangle</button>
    <button type="button" data-tool="poly">Polygon</button>
    <span class="hint" aria-live="polite"></span>
    <button type="button" data-act="clear">Clear</button>
  </div>
  <div class="stage"><img alt="Camera picture to draw on" draggable="false"><svg preserveAspectRatio="none"></svg></div>
</div>
"""
DRAW_CSS = """
.draw {display: flex; flex-direction: column; gap: 8px; outline: none; font: 13px/1.3 "IBM Plex Sans Arabic", "Segoe UI", Tahoma, system-ui, sans-serif;}
.bar {display: flex; align-items: center; gap: 6px; min-height: 35px;}
.bar button {
  height: 35px; padding: 0 14px; border-radius: 8px; border: 1px solid #6b7588; cursor: pointer;
  background: #1e232b; color: #9aa4b4; font: inherit; font-weight: 500;
  transition: background .15s, color .15s, transform .15s, border-color .15s;
}
.bar button:hover:not(:disabled) {background: #262c36; color: #f2f4f7; border-color: #6ccaff; transform: translateY(-1px);}
.bar button:active:not(:disabled) {transform: translateY(1px);}
.bar button:focus-visible {outline: 2px solid #6ccaff; outline-offset: 2px;}
.bar button:disabled {opacity: .4; cursor: default;}
.bar button.on {background: #12344d; color: #6ccaff; border-color: #12344d;}
.hint {flex: 1; min-width: 0; padding: 0 8px; color: #9aa4b4; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.stage {position: relative; border-radius: 14px; overflow: hidden; border: 1px solid #2a303a; background: #0a0b0d; line-height: 0;}
.stage img {display: block; width: 100%; height: auto; user-select: none; -webkit-user-drag: none;}
.stage svg {position: absolute; inset: 0; width: 100%; height: 100%; cursor: crosshair; touch-action: none;}
.zone {fill: rgba(108, 202, 255, .16); stroke: #6ccaff; stroke-width: 2; vector-effect: non-scaling-stroke; pointer-events: none;}
.zone.old {fill: none; stroke-dasharray: 6 6; opacity: .6;}
.zone-name {fill: #f2f4f7; font-weight: 500; paint-order: stroke; stroke: rgba(10, 11, 13, .85); stroke-width: 3px; vector-effect: non-scaling-stroke; pointer-events: none;}
.draft {fill: rgba(255, 255, 255, .14); stroke: #fff; stroke-width: 2; vector-effect: non-scaling-stroke; pointer-events: none;}
polyline.draft {fill: none; stroke-dasharray: 6 5;}
.handle {fill: #6ccaff; stroke: #fff; stroke-width: 2; vector-effect: non-scaling-stroke; pointer-events: none; transition: fill .15s;}
svg.adjust .handle {pointer-events: auto; cursor: grab;}
svg.adjust .handle:hover {fill: #fff;}
.handle.close {fill: #ffd43b;}
@media (prefers-reduced-motion: reduce) {* {transition: none !important;}}
"""
draw_area = st.components.v2.component("area_draw", html=DRAW_HTML, css=DRAW_CSS,
                                       js=(HERE / "draw.js").read_text(encoding="utf-8"))


# ---------- saving ----------

def key(name: str) -> str:
    """A widget key that changes after every save (see the module text)."""
    return f"{name}_v{st.session_state.setdefault('set_rev', 0)}"


def saved(message: str, *, clear_capacity_drawing: bool = True) -> None:
    """After a file was written: say so, rebuild the widgets, and let the other pages re-read."""
    from src.dashboard import wall
    ss = st.session_state
    ss.set_rev = ss.get("set_rev", 0) + 1
    ss.set_msg = message
    if clear_capacity_drawing:
        ss.pop("redraw", None)
    common.site.clear()
    common.video.clear()
    wall.settings.clear()
    if not config.is_demo():
        data.runtime().reconcile(data.site().get("cameras", {}))
        return
    recheck(after=message)             # the alerts follow the new limits at once


def problem(message: str) -> None:
    st.session_state.set_error = message
    st.session_state.set_rev = st.session_state.get("set_rev", 0) + 1     # the widget shows the stored value again


def edit_site(change, message: str) -> None:
    """Read cameras.yaml, change it, write it."""
    data.edit_site(change)
    saved(message)


def edit_zones(change, message: str) -> None:
    data.edit_zones(change)
    saved(message)


def put(d: dict, name: str, value) -> None:
    """Set a value, or remove it when it is empty."""
    if value in (None, "", 0):
        d.pop(name, None)
    else:
        d[name] = value


# ---------- cameras ----------

def rename_camera(cam: str, widget: str) -> None:
    name = st.session_state[widget].strip()
    edit_site(lambda s: put(s["cameras"][cam], "name", name), f"{camera_title(cam)} renamed.")


def move_camera(cam: str, widget: str) -> None:
    group = st.session_state[widget]
    edit_site(lambda s: put(s["cameras"][cam], "area", None if group == NO_GROUP else group),
              f"{camera_title(cam)} moved to {group}.")


def camera_max(cam: str, widget: str) -> None:
    value = st.session_state[widget]
    edit_site(lambda s: put(s["cameras"][cam], "max_people", value), f"Limit of {camera_title(cam)} saved.")


def set_main(cam: str) -> None:
    edit_site(lambda s: s.update(main=cam), f"{camera_title(cam)} is now the main camera.")


def set_recording(cams: list[str], what: str, widget: str) -> None:
    """Recording switch of one camera, of a group's cameras, or of all cameras."""
    on = st.session_state[widget]

    def change(site: dict) -> None:
        for cam in cams:
            if cam in site["cameras"]:
                recordings.switch(site["cameras"][cam], on, date.today())
    edit_site(change, f"Recording switched {'on' if on else 'off'} for {what}.")


def record_switch(cams: list[str], what: str, entries: dict, widget: str, label: str = "Recording",
                  visible: bool = False) -> None:
    """A Recording switch for these cameras: on when every one of them is recording."""
    st.toggle(label, value=bool(cams) and all(recordings.is_on(entries[c]) for c in cams), key=widget,
              on_change=set_recording, args=(cams, what, widget), disabled=not cams,
              label_visibility="visible" if visible else "collapsed")


def remove_camera(cam: str) -> None:
    def change(site: dict) -> None:
        site["cameras"].pop(cam, None)
        if site.get("main") == cam:
            site.pop("main")
    edit_zones(lambda zones: [zones.pop(z) for z in list(zones) if parse_name(z)[0] == cam], "")
    edit_site(change, f"{camera_title(cam)} removed.")


def next_camera_id(site: dict) -> str:
    numbers = [int(c[3:]) for c in site.get("cameras") or {} if c.startswith("cam") and c[3:].isdigit()]
    return f"cam{max(site.get('next_camera_number', 1), max(numbers, default=0) + 1):02d}"


def add_camera(name: str, group: str, source: str) -> None:
    source = source.strip().strip('"')
    if not source:
        return problem("Enter a video source.")
    if config.is_demo() and "://" not in source and not config.project_path(source).exists():
        return problem(f"Nothing found at {source}. Check the path (it can be relative to the project folder).")
    entry = {"source": source.replace(chr(92), "/"), "start_time": 0.0}
    if not config.is_demo():
        try:
            data.check_live_source("candidate", entry)
        except ValueError as exc:
            return problem(str(exc))
        entry["recording"] = False
    elif "://" in source:
        return problem("Use the live dashboard to add an RTSP camera.")
    put(entry, "name", name.strip())
    put(entry, "area", None if group == NO_GROUP else group)

    def insert(site):
        def source_key(camera):
            return camera["source"] if config.is_demo() else data.check_live_source("candidate", camera)
        if any(source_key(c) == source_key(entry) for c in site["cameras"].values()):
            raise ValueError("This camera source is already configured.")
        cam = next_camera_id(site)
        site["cameras"][cam] = entry
        site["next_camera_number"] = int(cam[3:]) + 1
    try:
        edit_site(insert, "Camera added.")
    except ValueError as exc:
        problem(str(exc))



def add_group(name: str) -> None:
    name = name.strip()
    site = data.site()
    if not name:
        return problem("Give the new group a name.")
    if name in limits.groups(site) or name in (NO_GROUP, limits.NO_GROUP):
        return problem(f"There is already a group called {name}.")
    edit_site(lambda s: s.setdefault("groups", {}).update({name: {}}), f"Group {name} added.")


def rename_group(old: str, widget: str) -> None:
    new = st.session_state[widget].strip()
    if not new or new == old:
        return problem("") if not new else None
    if new in limits.groups(data.site()) or new in (NO_GROUP, limits.NO_GROUP):
        return problem(f"There is already a group called {new}.")

    def change(site: dict) -> None:
        groups = site.get("groups") or {}
        site["groups"] = {(new if g == old else g): v for g, v in groups.items()}     # (keeps the order)
        site["groups"].setdefault(new, {})
        for cam in site["cameras"].values():
            if cam.get("area") == old:
                cam["area"] = new
    edit_site(change, f"Group renamed to {new}.")


def group_max(group: str, widget: str) -> None:
    value = st.session_state[widget]
    edit_site(lambda s: put(s.setdefault("groups", {}).setdefault(group, {}), "max_people", value),
              f"Limit of {group} saved.")


def group_main(group: str, widget: str) -> None:
    cam = st.session_state[widget]
    edit_site(lambda s: put(s.setdefault("groups", {}).setdefault(group, {}), "main", cam),
              f"{camera_title(cam)} is now the main camera of {group}.")


def remove_group(group: str) -> None:
    def change(site: dict) -> None:
        (site.get("groups") or {}).pop(group, None)
        for cam in site["cameras"].values():
            if cam.get("area") == group:
                cam.pop("area")
    edit_site(change, f"Group {group} removed. Its cameras now have no group.")


def default_max(level: str, widget: str) -> None:
    value = st.session_state[widget]
    edit_site(lambda s: put(s.setdefault("default_limits", {}), level, value), "Default limit saved.")


# ---------- counting areas ----------

def area_points(shape) -> list[list[int]] | None:
    """The corners sent by the drawing (picture pixels), or None if there is no finished shape."""
    try:
        points = [[int(round(float(x))), int(round(float(y)))] for x, y in shape]
    except (TypeError, ValueError, OverflowError):
        return None
    return points if len(points) >= 3 else None


def save_area(cam: str, points: list[list[int]], name_key: str, max_key: str, replace: str | None) -> None:
    ss = st.session_state

    def change(zones: dict) -> None:
        if replace in zones:
            zones[replace]["points"] = points
            return
        numbers = [int(z.rsplit("_", 1)[1]) for z in zones if z.startswith(f"{cam}_density_")]
        zone = {"label": ss[name_key].strip() or f"Zone {max(numbers, default=0) + 1}"}
        put(zone, "max_people", ss[max_key])
        zones[f"{cam}_density_{max(numbers, default=0) + 1}"] = zone | {"points": points}
    edit_zones(change, "Shape saved." if replace else "Capacity zone saved.")


def rename_area(zone: str, widget: str) -> None:
    label = st.session_state[widget].strip()
    edit_zones(lambda zones: put(zones[zone], "label", label), "Zone renamed.")


def area_max(zone: str, widget: str) -> None:
    value = st.session_state[widget]
    edit_zones(lambda zones: put(zones[zone], "max_people", value), "Limit of the zone saved.")


def remove_area(zone: str) -> None:
    edit_zones(lambda zones: zones.pop(zone, None), "Capacity zone removed.")


def discard() -> None:
    """Forget the shape being drawn (the drawing is built again, empty)."""
    st.session_state.set_rev = st.session_state.get("set_rev", 0) + 1
    st.session_state.pop("redraw", None)


def redraw(zone: str) -> None:
    st.session_state.redraw = zone


def still(cam: str, source: str) -> tuple[str, int, int] | None:
    """The camera's first frame for drawing on: (JPEG as a data address, real width, real height)."""
    try:
        image = data.settings_image(cam, source)
    except Exception:          # the source cannot be opened (moved file, stream not reachable)
        image = None
    if image is None:
        return None
    h, w = image.shape[:2]
    small = cv2.resize(image, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA) if w > 960 else image
    jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode(), w, h


# ---------- alerts for the limits ----------

def recheck(force: bool = False, after: str | None = None) -> None:
    """Replay the stored video against the people limits (areas, cameras, groups): new alerts.
    `after`: it runs by itself after a save with this message (else: the button was pressed)."""
    ss = st.session_state
    try:
        raised = data.recheck_limits(LIMIT_FEATURES)
    except SystemExit as e:        # nothing processed yet, or a pipeline run is writing the database
        if after is None:
            ss.set_error = str(e)
        return
    n = len(raised)
    ss.set_msg = ((after or "Recordings re-checked.") + " "
                  + (f"{n} alert{'' if n == 1 else 's'}: something is over its limit in the recordings."
                     if n else "Nothing is over its limit."))


def open_alerts() -> None:
    """Button callback: go to the Alerts page (app.main changes the page at the next run)."""
    st.session_state.goto = "alerts"


# ---------- the page ----------

def limit_hint(default: int | None) -> str:
    return f"Default ({default})" if default else "No limit"


def number(label: str, value, widget: str, placeholder: str, on_change, args: tuple, visible: bool = False) -> None:
    st.number_input(label, min_value=1, step=1, value=int(value) if value else None, placeholder=placeholder,
                    key=widget, on_change=on_change, args=args + (widget,),
                    label_visibility="visible" if visible else "collapsed")


def head(*titles: str, spec: list[float]) -> None:
    """The column titles of a list (same columns as its rows)."""
    for col, title in zip(st.columns(spec, vertical_alignment="center"), titles):
        col.html(f'<span class="col-title">{escape(title)}</span>')


def confirm_remove(what: str, note: str, on_click, args: tuple, widget: str) -> None:
    """Remove asks once more (in a small pop-up): it cannot be undone."""
    with st.popover("Remove", width="stretch"):
        st.markdown(f"**Remove {escape(what)}?**")
        st.caption(note)
        st.button("Yes, Remove", key=widget, type="primary", on_click=on_click, args=args, width="stretch")


def defaults_section(site: dict) -> None:
    with st.container(key="sec_defaults"):
        st.header("Default People Limits", anchor=False)
        st.caption("Used by every capacity zone, camera and group that has no limit of its own. "
                   "Leave a box empty for no limit.")
        defaults = site.get("default_limits") or {}
        for col, (level, label) in zip(st.columns(4), (("area", "Each capacity zone"), ("camera", "Each camera"),
                                                        ("group", "Each group"))):
            with col:
                number(label, defaults.get(level), key(f"def_{level}"), "No limit", default_max, (level,), visible=True)


def groups_section(site: dict) -> None:
    spec = [3, 2, 3, 1.5, 2.2, 1.6]
    groups = {g: cams for g, cams in limits.groups(site).items() if g != limits.NO_GROUP}
    with st.container(key="sec_groups"):
        st.header("Groups", anchor=False)
        st.caption("A group is a place seen by one or more cameras, for example a room or the arena. "
                   "Its limit counts the people of all its cameras together. Click a group's name in the camera "
                   "list to see only its cameras; its main camera is the big one there.")
        if groups:
            head("Name", "Max people", "Main camera", "Recording", "Cameras", "", spec=spec)
        for i, (group, cams) in enumerate(groups.items()):
            with st.container(key=key(f"row_group_{i}")):
                c = st.columns(spec, vertical_alignment="center")
                w = key(f"group_name_{i}")
                c[0].text_input("Group name", value=group, key=w, on_change=rename_group, args=(group, w),
                                label_visibility="collapsed", max_chars=40)
                with c[1]:
                    own = ((site.get("groups") or {}).get(group) or {}).get("max_people")
                    number("Max people", own, key(f"group_max_{i}"), limit_hint(limits.default_limit(site, "group")),
                           group_max, (group,))
                if cams:
                    w = key(f"group_main_{i}")
                    c[2].selectbox("Main camera", cams, index=cams.index(limits.group_main(site, group, cams)), key=w,
                                   format_func=common.camera_label, on_change=group_main, args=(group, w),
                                   label_visibility="collapsed")
                with c[3]:
                    record_switch(cams, group, site["cameras"], key(f"group_rec_{i}"))
                c[4].html('<span class="row-note">' + (escape(", ".join(camera_title(x) for x in cams)) or "No cameras yet")
                          + "</span>")
                with c[5]:
                    confirm_remove(group, "Its cameras stay, without a group.", remove_group, (group,),
                                   key(f"group_rm_{i}"))
        with st.form("add_group", clear_on_submit=True, border=False):
            c = st.columns(spec, vertical_alignment="bottom")
            name = c[0].text_input("New group", placeholder="New group name…", label_visibility="collapsed", max_chars=40)
            if c[1].form_submit_button("Add Group", width="stretch"):
                add_group(name)
                st.rerun()


def cameras_section(site: dict, processed: set[str]) -> None:
    spec = [1.4, 2.6, 2.6, 1.8, 1.5, 1.8, 1.9, 1.5]
    cams = site.get("cameras") or {}
    main = limits.main_camera(site) or min(cams, default=None)
    choices = [g for g in limits.groups(site) if g != limits.NO_GROUP] + [NO_GROUP]
    with st.container(key="sec_cameras"):
        st.header("Cameras", anchor=False)
        st.caption("The main camera is the big picture in the Spotlight layout. "
                   "A camera's limit counts everyone in its picture. Recordings lists the days a camera's "
                   "Recording switch was on.")
        if cams:
            record_switch(list(cams), "all cameras", cams, key("all_rec"), "Record all cameras", visible=True)
            head("Camera", "Name", "Group", "Max people", "Recording", "Video", "", "", spec=spec)
        for cam, entry in cams.items():
            with st.container(key=key(f"row_cam_{cam}")):
                c = st.columns(spec, vertical_alignment="center")
                c[0].html(f'<span class="cam-id" translate="no">{camera_title(cam)}</span>')
                w = key(f"cam_name_{cam}")
                c[1].text_input("Camera name", value=entry.get("name", ""), key=w, placeholder="Name…",
                                on_change=rename_camera, args=(cam, w), label_visibility="collapsed", max_chars=40)
                w = key(f"cam_group_{cam}")
                group = entry.get("area")
                if group not in choices:
                    group = NO_GROUP
                c[2].selectbox("Group", choices, index=choices.index(group), key=w, on_change=move_camera,
                               args=(cam, w), label_visibility="collapsed")
                with c[3]:
                    number("Max people", entry.get("max_people"), key(f"cam_max_{cam}"),
                           limit_hint(limits.default_limit(site, "camera")), camera_max, (cam,))
                with c[4]:
                    record_switch([cam], camera_title(cam), cams, key(f"cam_rec_{cam}"))
                status = ("Ready" if cam in processed else "Not processed") if config.is_demo() else data.runtime().status(cam)["state"].replace("_", " ").title()
                ready = status in {"Ready", "Live"}
                c[5].html(f'<span class="status {"ok" if ready else "todo"}" title="{escape(str(entry.get("source", "")))}">'
                          f'{escape(status)}</span>')
                if cam == main:
                    c[6].html('<span class="tag-main">Main Camera</span>')
                else:
                    c[6].button("Set as Main", key=key(f"cam_main_{cam}"), on_click=set_main, args=(cam,), width="stretch")
                with c[7]:
                    confirm_remove(camera_title(cam), "Its settings and capacity zones are deleted. "
                                   "Its recorded results stay in the database.", remove_camera, (cam,),
                                   key(f"cam_rm_{cam}"))
        todo = [cam for cam in cams if cam not in processed]
        if todo and config.is_demo():
            st.caption(f"Not processed yet: {', '.join(camera_title(c) for c in todo)}. A camera appears on Live Feed "
                       f"once its video has been processed: `python -m src.pipeline.run {todo[0]}`")
        with st.form("add_camera", clear_on_submit=True, border=False):
            st.html('<span class="col-title">Add a camera</span>')
            c = st.columns([3, 3, 5, 2], vertical_alignment="bottom")
            name = c[0].text_input("Name", placeholder="Name…", label_visibility="collapsed", max_chars=40)
            group = c[1].selectbox("Group", choices, index=len(choices) - 1, label_visibility="collapsed")
            source = c[2].text_input("Video source", placeholder="Video file or picture folder" if config.is_demo() else "rtsp://camera-IP:554/Streaming/Channels/101",
                                     label_visibility="collapsed")
            if c[3].form_submit_button("Add Camera", type="primary", width="stretch"):
                add_camera(name, group, source)
                st.rerun()


def areas_tab(site: dict) -> None:
    ss = st.session_state
    cams = common.camera_order(site.get("cameras") or {})
    if not cams:
        st.info("Add a camera first (Cameras and Groups).")
        return
    top = st.columns([3, 5], vertical_alignment="bottom")
    cam = top[0].selectbox("Camera", cams, format_func=common.camera_label, key="area_cam")
    top[1].caption("A capacity zone is a part of the picture with its own limit, for example no more than 10 people "
                   "at an entrance. A person counts when their feet are inside it.")
    zones = {z: v for z, v in data.zones().items() if parse_name(z) == (cam, "density")}
    if ss.get("redraw") not in zones:
        ss.pop("redraw", None)
    replacing = ss.get("redraw")
    left, right = st.columns([5, 3])
    with left:
        picture = still(cam, str(site["cameras"][cam].get("source")))
        if picture is None:
            st.warning(f"Could not read a picture from {camera_title(cam)}. Check its video source "
                       f"({site['cameras'][cam].get('source')}).")
            return
        image, w, h = picture
        shown = [{"name": z, "label": v.get("label") or z, "max": v.get("max_people"), "points": v["points"]}
                 for z, v in zones.items()]
        result = draw_area(key=key(f"draw_{cam}"), data={"image": image, "w": w, "h": h, "zones": shown,
                                                         "replacing": replacing}, on_shape_change=lambda: None)
        points = area_points(getattr(result, "shape", None))
    with right:
        default = limits.default_limit(site, "area")
        with st.container(key="sec_new_area"):
            if replacing:
                st.header(f"New Shape for {zones[replacing].get('label') or replacing}", anchor=False)
            else:
                st.header("New Zone", anchor=False)
            if not points:
                st.caption("Draw the new shape on the picture." if replacing else
                           "Draw a rectangle or a polygon on the picture, then name it and set its limit here.")
                if replacing:
                    st.button("Cancel", key=key("redraw_cancel"), on_click=discard)
            else:
                name_key, max_key = key("new_name"), key("new_max")
                if not replacing:
                    st.text_input("Name", key=name_key, placeholder="For example: Main entrance", max_chars=40)
                    st.number_input("Max people", min_value=1, step=1, value=None, key=max_key,
                                    placeholder=limit_hint(default))
                b = st.columns(2)
                b[0].button("Save Shape" if replacing else "Save Zone", key=key("area_save"), type="primary",
                            width="stretch", on_click=save_area, args=(cam, points, name_key, max_key, replacing))
                b[1].button("Discard", key=key("area_discard"), width="stretch", on_click=discard)
        with st.container(key="sec_areas"):
            st.header(f"Zones on {camera_title(cam)}", anchor=False)
            if not zones:
                st.caption("No capacity zones on this camera yet.")
            older = common.TH["density"].get("limits") or {}
            for zone, v in zones.items():
                with st.container(key=key(f"row_area_{zone}")):
                    c = st.columns([5, 3], vertical_alignment="center")
                    w = key(f"area_name_{zone}")
                    c[0].text_input("Zone name", value=v.get("label", ""), key=w, placeholder=zone,
                                    on_change=rename_area, args=(zone, w), label_visibility="collapsed", max_chars=40)
                    with c[1]:
                        hint = f"{older[zone]['medium']} / {older[zone]['high']}" if zone in older else limit_hint(default)
                        number("Max people", v.get("max_people"), key(f"area_max_{zone}"), hint, area_max, (zone,))
                    c = st.columns(2)
                    c[0].button("Redraw", key=key(f"area_redraw_{zone}"), width="stretch", on_click=redraw, args=(zone,))
                    with c[1]:
                        confirm_remove(v.get("label") or zone, "The zone and its limit are deleted.", remove_area,
                                       (zone,), key(f"area_rm_{zone}"))


# ---------- restricted zones ----------

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def save_restricted_zone(cam: str, rule: dict, replacing: str | None = None) -> str:
    """Validate and save one complete rule without changing other zones or decisions."""
    from copy import deepcopy
    from src.features.restricted import parse_restricted_zone

    if config.is_demo():
        raise ValueError("Restricted zones are available with live cameras.")
    if cam not in data.site().get("cameras", {}):
        raise ValueError("This camera is no longer configured.")
    selected = []

    def change(zones):
        if replacing is not None:
            if replacing not in zones or parse_name(replacing) != (cam, "restricted"):
                raise ValueError("This restricted zone is no longer available.")
            name = replacing
        else:
            numbers = [int(z.rsplit("_", 1)[1]) for z in zones
                       if parse_name(z) == (cam, "restricted")]
            name = f"{cam}_restricted_{max(numbers, default=0) + 1}"
        candidate = deepcopy(rule)
        candidate["label"] = str(candidate.get("label", "")).strip() or "Restricted zone"
        parse_restricted_zone(name, candidate)
        zones[name] = candidate
        selected.append(name)

    data.edit_zones(change)
    st.session_state.pop("restricted_redraw", None)
    saved("Restricted zone saved.", clear_capacity_drawing=False)
    return selected[0]


def remove_restricted_zone(zone: str) -> None:
    if parse_name(zone)[1] != "restricted":
        raise ValueError("Select a restricted zone.")
    data.edit_zones(lambda zones: zones.pop(zone, None))
    st.session_state.pop("restricted_redraw", None)
    st.session_state.restricted_next_zone = None
    saved("Restricted zone removed. Earlier alerts are kept.", clear_capacity_drawing=False)


def redraw_restricted(zone: str | None) -> None:
    st.session_state.restricted_redraw = zone
    st.session_state.restricted_draw_rev = st.session_state.get("restricted_draw_rev", 0) + 1


def _restricted_time(value, default):
    try:
        return datetime.strptime(str(value), "%H:%M").time()
    except ValueError:
        return datetime.strptime(default, "%H:%M").time()


def _restricted_preview(image, zones):
    """Show saved geometry in the same reference coordinates used by live alerts."""
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(image.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    height, width = decoded.shape[:2]
    for entry in zones.values():
        reference = entry.get("reference_size")
        if not reference or len(reference) != 2 or min(reference) <= 0:
            continue
        points = np.asarray(entry["points"], dtype=float) * [width / reference[0], height / reference[1]]
        cv2.polylines(decoded, [np.rint(points).astype(np.int32)], True, (255, 202, 108), 2, cv2.LINE_AA)
    return decoded


def restricted_tab(site: dict) -> None:
    if config.is_demo():
        st.info("Restricted zones use live camera observations. Open the live dashboard to set them up.")
        return
    cams = common.camera_order(site.get("cameras") or {})
    if not cams:
        st.info("Add a camera first (Cameras and Groups).")
        return
    ss = st.session_state
    st.caption("Entry alerts fire as soon as any part of a tracked person’s box touches the zone. "
               "The stay timer counts time with their feet inside. Changes apply after Save.")
    choices = st.columns(2)
    cam = choices[0].selectbox("Camera", cams, format_func=common.camera_label, key="restricted_cam")
    zones = {name: value for name, value in data.zones().items() if parse_name(name) == (cam, "restricted")}
    if "restricted_next_zone" in ss:
        ss.restricted_zone = ss.pop("restricted_next_zone")
    if ss.get("restricted_zone") not in zones:
        ss.restricted_zone = None
    selected = choices[1].selectbox("Restricted zone", [None, *zones], key="restricted_zone",
        format_func=lambda name: "New zone" if name is None else zones[name].get("label") or name)
    existing = zones.get(selected, {})
    drawing = selected is None or ss.get("restricted_redraw") == selected
    picture = still(cam, str(site["cameras"][cam].get("source", "")))
    points = existing.get("points") if not drawing else None
    reference = existing.get("reference_size")
    left, right = st.columns([5, 3])
    with left:
        if picture is None:
            st.warning(f"No current picture from {camera_title(cam)}. Connect the camera to draw a zone.")
        else:
            image, width, height = picture
            if drawing:
                reference = [width, height]
                shown = []
                for name, entry in zones.items():
                    size = entry.get("reference_size") or reference
                    scaled = (np.asarray(entry["points"], dtype=float) * [width / size[0], height / size[1]]).tolist()
                    shown.append({"name": name, "label": entry.get("label") or name, "points": scaled})
                draw_key = key(f"restricted_draw_{cam}_{selected or 'new'}_{ss.get('restricted_draw_rev', 0)}")
                result = draw_area(key=draw_key, data={"image": image, "w": width, "h": height,
                    "zones": shown, "replacing": selected}, on_shape_change=lambda: None)
                points = area_points(getattr(result, "shape", None))
                st.caption("Draw a rectangle or polygon. The new shape applies after Save." if selected else
                           "Draw a rectangle or polygon. The zone is inactive until you save it.")
            else:
                st.image(_restricted_preview(image, zones), channels="BGR", width="stretch")
        if selected is not None:
            buttons = st.columns(2)
            if drawing:
                buttons[0].button("Cancel Redraw", key=key("restricted_cancel"),
                                  on_click=redraw_restricted, args=(None,))
            else:
                buttons[0].button("Redraw", key=key("restricted_redraw_button"), disabled=picture is None,
                                  on_click=redraw_restricted, args=(selected,))
            with buttons[1]:
                confirm_remove(existing.get("label") or selected, "Earlier alerts and decisions are kept.",
                               remove_restricted_zone, (selected,), key("restricted_remove"))
    with right, st.container(key="sec_restricted_rule"):
        st.header("New Restricted Zone" if selected is None else "Zone Rule", anchor=False)
        schedule = existing.get("schedule") or {}
        def field(name):
            return key(f"restricted_{name}_{cam}_{selected or 'new'}")
        with st.form(key(f"restricted_rule_{cam}_{selected or 'new'}")):
            label = st.text_input("Name", value=existing.get("label", ""), max_chars=40,
                                  key=field("name"), placeholder="For example: Staff entrance")
            enabled = st.toggle("Enabled", value=existing.get("enabled", True), key=field("enabled"))
            mode = st.radio("Active", ["always", "scheduled"], horizontal=True,
                            index=int(schedule.get("mode") == "scheduled"),
                            format_func=lambda value: "Always" if value == "always" else "Scheduled",
                            key=field("mode"))
            timezone = st.text_input("Time zone", value=existing.get("timezone", "Asia/Riyadh"),
                                     key=field("timezone"))
            days = st.multiselect("Days", list(range(7)), default=schedule.get("days", list(range(7))),
                                  format_func=lambda day: WEEKDAYS[day], key=field("days"))
            times = st.columns(2)
            start = times[0].time_input("From", value=_restricted_time(schedule.get("start"), "22:00"),
                                       step=60, key=field("start"))
            end = times[1].time_input("Until", value=_restricted_time(schedule.get("end"), "06:00"),
                                     step=60, key=field("end"))
            st.caption("Days and times apply to Scheduled only, in the time zone above. "
                       "An end before the start runs into the next day; select the day it starts.")
            entry = st.toggle("Alert on entry", value=existing.get("entry_alert", True), key=field("entry"))
            dwell = st.number_input("Stay limit (seconds)", min_value=1.0, step=1.0,
                value=float(existing["dwell_seconds"]) if existing.get("dwell_seconds") is not None else None,
                placeholder="No stay limit", key=field("dwell"))
            st.caption("The schedule applies to both alerts. Leave the stay limit empty to use entry alerts only.")
            submit = st.form_submit_button("Save Zone" if selected is None else "Save Rule", type="primary",
                                           disabled=not points or not reference, width="stretch")
        if submit:
            rule = {"label": label, "points": points, "reference_size": reference, "enabled": enabled,
                    "timezone": timezone.strip(), "schedule": {"mode": mode, "days": days,
                    "start": start.strftime("%H:%M") if start is not None else "",
                    "end": end.strftime("%H:%M") if end is not None else ""},
                    "entry_alert": entry, "dwell_seconds": dwell}
            try:
                ss.restricted_next_zone = save_restricted_zone(cam, rule, selected)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()


def page() -> None:
    ss = st.session_state
    if ss.get("set_msg"):
        st.toast(ss.pop("set_msg"))
    else:
        ss.pop("set_msg", None)
    site = data.site()                       # (read fresh: this page changes it)
    site.setdefault("cameras", {})
    con = connect()
    processed = data.processed_cameras(con) if config.is_demo() else set()
    waiting = [a for a in alert_log.list_alerts(con, None, LIMIT_FEATURES) if not a["decision"]]
    con.close()
    with st.container(horizontal=True, vertical_alignment="bottom", key="set_head"):
        with st.container(gap="xxsmall", key="set_title"):
            st.title("Settings", anchor=False)
            st.caption("Cameras, groups, recording, zones and people limits. Restricted zone rules apply after Save.")
        if waiting:                 # over a limit somewhere: say so here too, not only on the bell
            n = len(waiting)
            st.button(f"{n} Over-Limit Alert{'' if n == 1 else 's'}", key="set_alerts", type="primary",
                      on_click=open_alerts, help="Open the Alerts page")
        st.button("Re-check Recordings", key="recheck", on_click=recheck,
                  help="Replays the stored video against the people limits and updates the Alerts page")
    if ss.get("set_error"):
        st.error(ss.pop("set_error"))
    else:
        ss.pop("set_error", None)
    tab_cams, tab_areas, tab_restricted = st.tabs(["Cameras and Groups", "Capacity Zones", "Restricted Zones"])
    with tab_cams:
        defaults_section(site)
        groups_section(site)
        cameras_section(site, processed)
    with tab_areas:
        areas_tab(site)
    with tab_restricted:
        restricted_tab(site)
