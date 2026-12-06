"""Operator dashboard. A tab bar at the top (like the reference design) switches between the pages:
- Live Feed (src/dashboard/wall.py, the main page): all cameras looping like a live feed; click
  one to focus it (big, with a mode bar: normal, tracking, density, search results).
- Recordings (wall.py): the same, played on one clock with a time bar, on a chosen day.
- Search: a person by photo, Arabic text or Arabic voice; confirm / reject each result; see the
  person in the video.
- Alerts (opened from the bell): the safety features' alerts (crowd density, child in hazard zone,
  child alone); confirm / reject each one (gives the false-alarm numbers); see it in the video.
- Settings (src/dashboard/settings.py): cameras, groups, counting areas and people limits.

Run from the project root:
    python -m streamlit run src/dashboard/app.py
then open http://localhost:8501
It reads stored results: process the videos first (python -m src.pipeline.run all), and replay
them through the safety features for alerts (python -m src.features.runner).
"""
import base64
import hashlib
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Streamlit runs this file directly

import cv2
import numpy as np
import streamlit as st

from src import config
from src.dashboard.data import alerts as alert_log
from src.dashboard import data, overlays, recordings, settings, wall
from src.dashboard.alert_picture import snapshot_jpeg
from src.dashboard.processing_host import mac_selector_path
from src.dashboard.fall_display import (FALL_LABELS, FALL_RED, describe_fall, fall_alert_person,
                                        fall_evidence_start, fall_label)
from src.dashboard.restricted_display import (describe_restricted, restricted_alert_person,
                                               restricted_alert_zone, restricted_evidence_start)
from src.dashboard.common import TH, camera_label, camera_title, connect, fmt_time, video
from src.dashboard.data import load_references
from src.dashboard.data import load_clocks
from src.dashboard.data import load_zones
from src.features.zones import TYPES, Zone, draw_zones
from src.search import photo, text, voice   # light: no AI libraries at import

KIND_LABEL = {"photo": "photo", "text": "Arabic text", "voice": "Arabic voice"}
FEATURE_LABEL = {"density": "Crowd density", "occupancy": "People limit", "hazard": "Child in hazard zone",
                 "unaccompanied": "Child alone", "restricted_entry": "Restricted zone entry",
                 "restricted_dwell": "Zone stay limit", **FALL_LABELS}
SEVERITY_COLOR = {"high": "red", "medium": "orange", "low": "gray"}
STYLE = Path(__file__).with_name("style.css")
ICON = Path(__file__).parent / "assets" / "icon.png"      # (made by make_icon.py from the NABEEH app icon)
# the design system's primary logo for dark backgrounds (its own SVG file: never retype the name in a font)
# (as an <img>: st.html removes inline SVG)
LOGO = ('<img alt="NABEEH" src="data:image/svg+xml;base64,'
        + base64.b64encode((Path(__file__).parent / "assets" / "nabeeh-lockup-dark.svg").read_bytes()).decode() + '">')


# ---------- models (loaded once, only when first needed) ----------
# The AI libraries (torch, ultralytics, transformers) take 10+ s to import, so they are imported
# here rather than at the top: the page opens at once and each model loads on first use.

@st.cache_resource(show_spinner="Loading the appearance model (first time only)…")
def photo_models():
    from src.models.reid import ReID
    from src.models.yolo import PersonDetector
    r, p = TH["reid"], TH["pipeline"]
    return (ReID(r["model"], str(config.project_path(r["weights"])), r["batch_size"]),
            PersonDetector(p["model"], p["imgsz"], TH["search"]["person_conf"]))


@st.cache_resource(show_spinner="Loading translation and CLIP (first time only)…")
def text_models():
    from src.models.clip import CLIP
    from src.models.translate import Translator
    return Translator(TH["translation"]["model"]), CLIP(TH["clip"]["model"], TH["clip"]["batch_size"])


@st.cache_resource(show_spinner="Loading speech recognition (first time only)…")
def whisper_model():
    from src.models.whisper import Whisper
    w = TH["whisper"]
    return Whisper(w["model"], w["language"], w["min_rms"])


@st.cache_data(max_entries=20, show_spinner="Looking for people in the photo…")
def find_people(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    return photo_models()[1].boxes(image)


@st.cache_data(max_entries=20, show_spinner="Listening…")
def transcribe(wav: bytes) -> str:
    return voice.transcribe(whisper_model(), wav)


# ---------- small helpers ----------

def fit(image: np.ndarray, w: int = 160, h: int = 320) -> np.ndarray:
    """Place a crop in a fixed-size frame (keeping its shape) so the result cards line up."""
    s = min(w / image.shape[1], h / image.shape[0])
    im = cv2.resize(image, (max(int(image.shape[1] * s), 1), max(int(image.shape[0] * s), 1)))
    canvas = np.full((h, w, 3), 38, np.uint8)   # dark, like the dashboard theme
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
    return canvas


def finish_search(con, kind: str, query: str, vec: np.ndarray, column: str, cameras: list[str],
                  query_en: str | None = None) -> int:
    """Rank, store the search and its results, and show them on this page."""
    encoder = photo_models()[0] if column == "reid_vector" else text_models()[1]
    sid = data.search.run(con, kind, query, vec, column, cameras, TH["search"]["top_k"], encoder, query_en)
    st.session_state.search_id = sid
    st.session_state.view = None
    return sid


# ---------- which cameras to search ----------

def search_cameras(con) -> list[str]:
    """Processed cameras, as pills (all chosen at first)."""
    rows = data.search.cameras(con)
    if not rows:
        message = ("No processed video yet. Run: python -m src.pipeline.run all" if config.is_demo()
                   else "No searchable people yet. Enable recording and wait for a person to receive a confirmed ID.")
        st.info(message)
        return []
    info = {cam: (f"{seconds:.0f} s of video · " if seconds is not None else "") + f"{people} people"
            for cam, seconds, people in rows}
    return st.pills("Search in", list(info), selection_mode="multi", default=list(info), format_func=camera_title,
                    help=" · ".join(f"{camera_title(c)}: {i}" for c, i in info.items()), key="search_cams") or []


# ---------- photo search ----------

def photo_tab(con, cameras: list[str]) -> None:
    """Upload a photo of the person; the person found in it is shown beside the Search button.
    (The "example from MOT17" choice was removed, user 2026-11-15: fixed examples only exist for
    the test videos. The eval still writes its example photos to data/queries/mot17/.)"""
    left, right = st.columns([3, 2])
    with left:
        image = None
        f = st.file_uploader("Photo of the person", type=["jpg", "jpeg", "png"])
        if f is not None:
            image = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                st.error("Could not read this image. Use a JPG or PNG photo.")
        if image is None:
            st.caption("A clear photo of the whole person works best. Only the person is kept, not the whole photo.")
            return
        crop = choose_person(image)
    with right:
        st.image(crop, channels="BGR", caption="Searching for this person", width=180)
        if st.button("Search", type="primary", disabled=not cameras, key="photo_search"):
            with st.spinner("Searching…"):
                vec = photo.query_vector(photo_models()[0], crop)
                sid = finish_search(con, "photo", "", vec, "reid_vector", cameras)
                data.search.save_query_crop(con, sid, crop)


def choose_person(image: np.ndarray) -> np.ndarray:
    """Find the people in the photo and let the operator pick one."""
    boxes = find_people(image)
    if not boxes:
        st.info("No person detected, so the whole photo is used "
                "(fine if the photo is already cropped to the person).")
        return image
    crops = [photo.crop_box(image, b) for b in boxes[:6]]
    if len(crops) == 1:
        return crops[0]
    for i, (col, crop) in enumerate(zip(st.columns(6), crops)):
        col.image(fit(crop, 80, 160), channels="BGR", caption=f"Person {i + 1}", width=80)
    i = st.radio("Which person are you looking for?", range(len(crops)),
                 format_func=lambda i: f"Person {i + 1}", horizontal=True)
    return crops[i]


# ---------- text and voice search ----------

def search_arabic(con, arabic: str, cameras: list[str], kind: str) -> None:
    """Arabic description -> English -> CLIP -> top-5 (shared by text and voice)."""
    translator, clip = text_models()
    with st.spinner("Translating and searching…"):
        english, vec = text.query(translator, clip, arabic, TH["clip"]["prompt"])
        finish_search(con, kind, arabic, vec, "clip_vector", cameras, english)


def text_tab(con, cameras: list[str]) -> None:
    # (no worked example in the box, user 2026-11-15: it read like a fixed demo; "write the description here…")
    arabic = st.text_area("Describe the person in Arabic (clothes, colours, bag, age)", height=100,
                          placeholder="اكتب الوصف هنا…")
    if st.button("Search", type="primary", disabled=not cameras, key="text_search"):
        if arabic.strip():
            search_arabic(con, arabic.strip(), cameras, "text")
        else:
            st.warning("Write a description first.")
    st.caption("The description is translated to English and compared with the pictures. "
               "Check the translation shown with the results.")


def voice_tab(con, cameras: list[str]) -> None:
    rec = st.audio_input("Record the description in Arabic")
    up = st.file_uploader("Or upload a WAV recording", type=["wav"], key="wav_upload")
    audio = rec or up
    if audio is None:
        st.caption("The recording itself is not stored, only the text.")
        return
    wav = audio.getvalue()
    try:
        heard = transcribe(wav)
    except Exception as e:   # e.g. a WAV format we cannot read
        st.error(f"Could not read this recording ({e}). Record again, or upload a WAV file.")
        return
    if not heard:
        st.warning("No speech heard (the recording is almost silent). Try again closer to the microphone.")
    key = hashlib.sha1(wav).hexdigest()[:12]   # new recording -> fresh transcript box
    arabic = st.text_area("What was heard (Arabic): correct it if needed before searching",
                          value=heard, height=100, key=f"transcript_{key}")
    if st.button("Search", type="primary", disabled=not cameras, key="voice_search"):
        if arabic.strip():
            search_arabic(con, arabic.strip(), cameras, "voice")
        else:
            st.warning("There is no text to search with.")


# ---------- results ----------

def decide(search_id: int, rank: int, decision: str, current: str | None) -> None:
    """Button callback: record the decision (clicking the same one again undoes it)."""
    con = connect()
    data.search.decide(con, search_id, rank, None if decision == current else decision)
    con.close()


def show_results(con, search_id: int) -> None:
    s = data.search.get(con, search_id)
    res = data.search.results(con, search_id)
    if s is None:
        return
    st.header(f"Top {len(res)} Candidates · Search #{search_id} · {KIND_LABEL.get(s['kind'], s['kind']).title()}",
              anchor=False)
    if s["kind"] in ("text", "voice"):
        st.markdown(f"Searched for: **{s['query']}**  \nUnderstood as: *{s['query_en']}*")
        st.caption("Text scores are lower than photo scores by nature (words vs pictures); "
                   "compare them only with each other.")
    if not res:
        st.info("Nothing to compare with on the selected cameras.")
        return
    st.caption("Ranked by similarity. Confirm or reject each one.")
    for col, r in zip(st.columns(len(res)), res):
        crop = data.search.crop(con, r)
        with col, st.container(key=f"card_res_{search_id}_{r['rank']}"):
            if crop is not None:
                st.image(fit(crop), channels="BGR", width=160)
            st.markdown(f"**#{r['rank']} · {camera_title(r['camera_id'])} · P{r['person_id']}**")
            st.caption(f"similarity {r['score']:.2f}  \nseen {fmt_time(r['t_start'])} – {fmt_time(r['t_end'])}")
            if r["decision"] == "confirmed":
                st.markdown(":green-badge[Confirmed]")
            elif r["decision"] == "rejected":
                st.markdown(":red-badge[Rejected]")
            key = f"{search_id}_{r['rank']}"
            st.button("Confirm", key=f"c{key}", width="stretch", on_click=decide,
                      args=(search_id, r["rank"], "confirmed", r["decision"]))
            st.button("Reject", key=f"r{key}", width="stretch", on_click=decide,
                      args=(search_id, r["rank"], "rejected", r["decision"]))
            if config.is_demo():
                if st.button("View in Video", key=f"v{key}", width="stretch", type="primary"):
                    st.session_state.view = (r["camera_id"], r["person_id"])
            else:
                st.button("View in Video", key=f"v{key}", width="stretch", type="primary",
                          on_click=wall.jump, args=(r["t_start"], r["camera_id"]))


def show_in_video(con, camera_id: str, person_id: int) -> None:
    """Step through the frames where this person was seen, with their box drawn."""
    rows = data.search.result_frames(con, camera_id, person_id)
    st.header(f"{camera_title(camera_id)} · P{person_id} in the Video", anchor=False)
    if not rows:
        st.info("No stored boxes for this person.")
        return
    i = 0 if len(rows) == 1 else st.slider(
        "Move through the moments this person was seen", 0, len(rows) - 1, len(rows) // 2)
    frame, t, x1, y1, x2, y2 = rows[i]
    image = video(camera_id).frame_at(frame)
    if image is None:
        st.error("Could not read this frame from the video. Check that the camera's video files are still in the "
                 "folder set in config/cameras.yaml.")
        return
    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (59, 212, 255), 4)   # NABEEH yellow: the match
    st.image(image, channels="BGR", width="stretch",
             caption=f"{camera_title(camera_id)} · frame {frame} · {fmt_time(t)} · seen in {len(rows)} frames "
                     f"from {fmt_time(rows[0][1])} to {fmt_time(rows[-1][1])}")


def open_search(search_id: int) -> None:
    """Button callback: show an earlier search's results again."""
    st.session_state.search_id = search_id
    st.session_state.view = None


def recent_searches(con) -> None:
    """The operator's latest searches, each with what was searched and what was decided; Open shows
    its results again. (Replaces the raw log table, user 2026-11-15: rows of cam01 / person ids
    read like test data.)"""
    rows = data.search.log(con)
    today = datetime.now().date()
    with st.container(key="sec_recent"):
        st.header("Recent Searches", anchor=False)
        if not rows:
            st.caption("Your searches are listed here. Open one to see its results again.")
        with st.container(gap="xxsmall", key="recent_list"):
            for sid, kind, ts, query, n, confirmed, rejected in rows:
                made = datetime.fromtimestamp(ts)
                when = f"{made:%H:%M}" if made.date() == today else f"{made.day} {made:%b}, {made:%H:%M}"
                what = "Photo of a person" if kind == "photo" else (query or "")
                decided = " · ".join(t for t in (f"{confirmed} confirmed" if confirmed else "",
                                                  f"{rejected} rejected" if rejected else "") if t)
                current = st.session_state.get("search_id") == sid
                with st.container(horizontal=True, vertical_alignment="center", key=f"past_{sid}"):
                    st.html(f'<div class="rs{" open" if current else ""}"><span class="rs-kind">{escape(kind.title())}</span>'
                            f'<span class="rs-text" dir="auto">{escape(what)}</span>'
                            f'<span class="rs-meta">{when} · {n} result{"" if n == 1 else "s"}'
                            f'{" · " + decided if decided else ""}</span></div>')
                    st.button("Open", key=f"past_open_{sid}", on_click=open_search, args=(sid,), disabled=current)


# ---------- alerts ----------

def all_zones() -> dict[str, Zone]:
    return {z.name: z for kind in TYPES for zs in load_zones(kind).values() for z in zs}


def describe(a: dict, zones: dict[str, Zone]) -> str:
    """One line saying what the alert is about."""
    d = a["details"]
    zone = zones.get(d.get("zone") or a["subject"])
    where = f"{zone.name} ({zone.label})" if zone and zone.label else (zone.name if zone else "")
    if a["feature"] in FALL_LABELS:
        return describe_fall(d, a["feature"])
    if a["feature"] in {"restricted_entry", "restricted_dwell"}:
        return describe_restricted(a["feature"], d, where)
    if a["feature"] == "density":
        limit = f"max {d['max']}" if "max" in d else f"limits {d['medium']} / {d['high']}"
        return f"{where}: **{d['people']} people** ({limit})"
    if a["feature"] == "occupancy" and d.get("scope") == "group":
        parts = ", ".join(f"{camera_title(c)}: {n}" for c, n in d.get("cameras", {}).items())
        return f"group {d['group']}: **{d['people']} people** (max {d['max']}) · {parts}"
    if a["feature"] == "occupancy":
        return f"whole picture: **{d['people']} people** (max {d['max']})"
    if a["feature"] == "hazard":
        return f"**person {d['person']}** in {where} · child score {d['child_score']:.2f}"
    if a["feature"] == "unaccompanied":
        near = d.get("nearest_adult_heights")
        company = f"nearest adult {near} adult heights away" if near is not None else "no adult in view"
        return f"**person {d['person']}** · child score {d['child_score']:.2f} · {company}"
    return f"{a['subject']} · {d}"


def decide_alert(alert_id: int, decision: str, current: str | None) -> None:
    """Button callback: record the decision (clicking the same one again undoes it)."""
    con = connect()
    alert_log.set_decision(con, alert_id, None if decision == current else decision)
    con.close()


def alert_tiles(rows: list[dict]) -> None:
    """The numbers at a glance: what waits for a decision, and what the operator decided so far."""
    c = Counter(a["decision"] or "waiting" for a in rows)
    decided = c["confirmed"] + c["rejected"]
    rate = f"{c['rejected'] / decided:.0%}" if decided else "n/a"
    tiles = [("wait", c["waiting"], "Waiting for You"), ("ok", c["confirmed"], "Confirmed"),
             ("no", c["rejected"], "False Alarms"), ("", rate, "False-Alarm Rate")]
    st.html('<div class="tiles">' + "".join(
        f'<div class="tile {kind}"><b>{value}</b><span>{label}</span></div>' for kind, value, label in tiles) + "</div>")


def decision_summary(rows: list[dict]) -> None:
    """Per alert type: how many alerts, and what the operator decided (the false-alarm numbers)."""
    by: dict[str, Counter] = {}
    for a in rows:
        c = by.setdefault(a["feature"], Counter())
        c["alerts"] += 1
        c[a["decision"] or "undecided"] += 1
    st.dataframe([{"Alert type": FEATURE_LABEL.get(f, f), "Alerts": c["alerts"], "Waiting": c["undecided"],
                   "Confirmed": c["confirmed"], "False alarms": c["rejected"],
                   "False-alarm rate": (f"{c['rejected'] / (c['confirmed'] + c['rejected']):.0%}"
                                        if c["confirmed"] + c["rejected"] else "n/a")}
                  for f, c in sorted(by.items())], hide_index=True)


def delete_screenshot(snapshot: dict, control: str) -> None:
    if st.session_state.get("pending_screenshot_delete") != control:
        return
    aid = snapshot["alert_id"]
    try:
        deleted = data.delete_alert_snapshot(aid)
    except (sqlite3.Error, OSError):
        st.toast("Could not delete the screenshot. Please try again.")
        return
    st.session_state.pop("pending_screenshot_delete", None)
    snapshot_jpeg.clear(snapshot, 180)
    snapshot_jpeg.clear(snapshot)
    st.toast(f"Screenshot for alert #{aid} deleted." if deleted else f"Alert #{aid} has no saved screenshot.")


def screenshot_delete_control(snapshot: dict, location: str) -> None:
    aid = snapshot["alert_id"]
    control = f"delete_screenshot_{location}_{aid}"
    pending = "pending_screenshot_delete"
    if st.session_state.get(pending) != control:
        st.button("Delete screenshot", key=control, type="tertiary", icon=":material/delete:",
                  on_click=st.session_state.__setitem__, args=(pending, control))
        return
    st.caption(f"Permanently delete the screenshot for alert #{aid}?")
    with st.container(horizontal=True):
        st.button("Cancel", key=f"{control}_cancel", on_click=st.session_state.pop, args=(pending, None))
        st.button("Delete permanently", key=f"{control}_confirm",
                  on_click=delete_screenshot, args=(snapshot, control))


def alert_card(a: dict, zones: dict[str, Zone], shown: bool, snapshot: dict | None = None) -> None:
    """One alert: what and where, when, the decision, and its buttons. `shown` = its evidence is open
    on the right (blue edge). A coloured edge on the left tells the severity."""
    aid, sev, decision = a["alert_id"], a["severity"], a["decision"]
    with st.container(key=f"card_alert_{aid}"):
        state = {"confirmed": '<span class="dec ok">Confirmed</span>',
                 "rejected": '<span class="dec no">False alarm</span>'}.get(decision, '<span class="dec wait">Waiting</span>')
        st.html(f'<div class="al-top{" shown" if shown else ""} sev-{escape(sev)}"><span class="sev">{escape(sev.upper())}</span>'
                f'<b>{escape(FEATURE_LABEL.get(a["feature"], a["feature"]))}</b>'
                f'<span class="al-cam" translate="no">{camera_title(a["camera_id"])} · #{aid}</span>{state}</div>')
        st.markdown(describe(a, zones))
        st.caption(f"{fmt_time(a['t_start'])} to {fmt_time(a['t_end'])} · raised at {fmt_time(a['t_raised'])}")
        thumbnail = snapshot_jpeg(snapshot, 180) if snapshot is not None else None
        if thumbnail is not None:
            st.image(thumbnail, width=180, caption="Saved event screenshot")
        else:
            st.caption("No saved screenshot." if snapshot is None else "Saved screenshot could not be read.")
        if snapshot is not None:
            screenshot_delete_control(snapshot, "card")
        b1, b2, b3 = st.columns(3)
        b1.button("Undo Confirm" if decision == "confirmed" else "Confirm", key=f"ac{aid}", width="stretch",
                  on_click=decide_alert, args=(aid, "confirmed", decision))
        b2.button("Undo Reject" if decision == "rejected" else "Reject", key=f"ar{aid}", width="stretch",
                  on_click=decide_alert, args=(aid, "rejected", decision))
        if b3.button("Review", key=f"av{aid}", width="stretch", type="primary", disabled=shown):
            st.session_state.alert_view = aid
            st.rerun()


def show_alert_snapshot(a: dict, snapshot: dict | None) -> None:
    """Show the alert's saved evidence even when its camera was not recording."""
    st.header(f"Alert #{a['alert_id']} Screenshot", anchor=False)
    if snapshot is None:
        st.info("No saved screenshot for this alert.")
        return
    image = snapshot_jpeg(snapshot)
    if image is None:
        st.warning("The saved screenshot could not be read.")
    else:
        st.image(image, width="stretch", caption=f"{camera_title(snapshot['camera_id'])} · "
                 f"captured {fmt_time(snapshot['captured_at'])}")
    screenshot_delete_control(snapshot, "review")


def show_alert_in_video(con, a: dict, zones: dict[str, Zone]) -> None:
    """Step through the alert's frames: its zone, the person it is about (yellow, or red for a
    possible fall/person down), people counted in the zone (sky), everyone else (grey); the 'nearby' circle (a circle in
    pixels, not on the floor: a rough guide only)."""
    cam, d = a["camera_id"], a["details"]
    restricted = a["feature"] in {"restricted_entry", "restricted_dwell"}
    fall = a["feature"] in FALL_LABELS
    encounter_rows = None
    evidence_start = (fall_evidence_start(a) if fall else
                      restricted_evidence_start(a) if restricted else a["t_start"])
    window = TH.get(a["feature"], {}).get("window_s", 1.0)
    st.header(f"Alert #{a['alert_id']} in the Video", anchor=False)
    if not config.is_demo():
        moments = recordings.alert_frames(con, cam, evidence_start - window, a["t_end"])
        if not moments:
            st.info("No frames were recorded for this alert.")
            return
        default = min(range(len(moments)), key=lambda i: abs(moments[i][1] - a["t_raised"]))
        selected = 0 if len(moments) == 1 else st.slider(
            "Move through the alert (frame)", 0, len(moments) - 1, default, key=f"slide{a['alert_id']}")
        idx, timestamp = moments[selected]
        image = recordings.frame_image(con, cam, idx)
        alert_people = recordings.alert_boxes(con, cam, idx)
        if restricted or fall:
            encounter_rows = recordings.alert_rows(con, cam, idx)
    else:
        clock = load_clocks(con, [cam]).get(cam)
        if clock is None:
            st.info("This camera is not processed any more.")
            return
        frames = clock.frames_between(evidence_start - window, a["t_end"])
        if not frames:
            st.info("No frames for this alert.")
            return
        default = min(max(clock.frame_at(a["t_raised"]) or frames[0], frames[0]), frames[-1])
        idx = frames[0] if len(frames) == 1 else st.slider(
            "Move through the alert (frame)", frames[0], frames[-1], default, key=f"slide{a['alert_id']}")
        timestamp = clock.time_of(idx)
        image = video(cam).frame_at(idx)
        alert_people = recordings.demo_alert_boxes(con, cam, idx)
    if image is None:
        st.error("Could not read this frame from the video. Check that the camera's video files are still in the "
                 "folder set in config/cameras.yaml.")
        return
    zone = zones.get(d.get("zone") or a["subject"])
    if restricted:
        zone = restricted_alert_zone(d, cam, image.shape[1], image.shape[0]) or zone
    if zone is not None:
        image = draw_zones(image, [zone], names=False)   # the alert card names the zone
    person, inside, seen = d.get("person"), 0, False
    for i, (pid, x1, y1, x2, y2) in enumerate(alert_people):
        foot = ((x1 + x2) / 2, y2)
        target = (bool(encounter_rows is not None and i < len(encounter_rows)
                       and fall_alert_person(encounter_rows[i], d, cam)) if fall else
                  restricted_alert_person(encounter_rows[i], d) if encounter_rows is not None
                  else person is not None and pid == person)
        if target:
            color, thick, seen = (FALL_RED if fall else (59, 212, 255)), 4, True
            refs = load_references() if a["feature"] == "unaccompanied" else {}
            if a["feature"] == "unaccompanied" and cam in refs:
                ra, rb = refs[cam]
                limit = d.get("max_distance_heights", TH["unaccompanied"]["max_distance_heights"])
                radius = limit * (ra * y2 + rb)
                cv2.circle(image, (int(foot[0]), int(foot[1])), int(radius), (59, 212, 255), 2)
        elif a["feature"] == "occupancy" or (a["feature"] == "density" and zone is not None and zone.contains(*foot)):
            color, thick = (255, 202, 108), 3              # sky: people counted in the zone
            inside += 1
        else:
            color, thick = (180, 164, 154), 1
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
        if fall and target:
            overlays.tag(image, fall_label(d.get("global_id"), a["feature"]), x1, y1, FALL_RED)
    note = ""
    if fall:
        note = f" · {FALL_LABELS[a['feature']]} encounter {'in red' if seen else 'not detected in this frame'}"
    elif restricted:
        label = d.get("global_id") or "Alert's person"
        note = f" · {label} {'in yellow' if seen else 'not detected in this frame'}"
    elif person is not None:
        note = f" · person {person} {'in yellow' if seen else 'not detected in this frame'}"
    elif a["feature"] in ("density", "occupancy"):
        where = "in the zone" if a["feature"] == "density" else "on this camera"
        note = f" · {inside} people detected {where} in this frame (yellow)"
    st.image(image, channels="BGR", width="stretch",
             caption=f"{camera_title(cam)} · frame {idx} · {fmt_time(timestamp)}{note}")


def alerts_page() -> None:
    page_css("alerts_page")
    with st.container(key="alerts_page"):
        if config.is_demo():
            alerts_body()
        else:
            st.fragment(run_every=1.0)(alerts_body)()


STATUS = {"waiting": "Waiting", "confirmed": "Confirmed", "rejected": "False Alarms", "all": "All"}
ALERTS_PER_PAGE = 10


def sync_alert_filter(key, options):
    """Include newly observed types/cameras when the operator was displaying all of them."""
    state = st.session_state
    previous = state.get(key + "_options")
    selected = state.get(key)
    if selected is None or (previous != options and previous is not None and set(selected) == set(previous)):
        state[key] = options
    elif previous != options and any(value not in options for value in selected):
        state[key] = [value for value in selected if value in options]
    state[key + "_options"] = options


def alerts_body() -> None:
    """Numbers on top, then the filters, then two columns: the alerts (waiting ones first) and the
    video of the chosen alert, which stays in view while the list scrolls. The first alert's video
    is open from the start, so the right side is never empty."""
    ss = st.session_state
    st.title("Alerts", anchor=False)
    st.caption("Every alert is a suggestion from the system. Review its screenshot or video, then confirm it or reject it "
               "as a false alarm.")
    con = connect()
    rows = alert_log.list_alerts(con)
    if not rows:
        st.info("No alerts. Alerts appear here for people limits, restricted zones, possible falls, people down and other safety rules.")
        con.close()
        return
    zones = all_zones()
    alert_tiles(rows)
    waiting = sum(not a["decision"] for a in rows)
    feats = sorted({a["feature"] for a in rows})
    cams = sorted({a["camera_id"] for a in rows})
    sync_alert_filter("alert_types", feats)
    sync_alert_filter("alert_cams", cams)
    with st.container(key="alert_filters"):
        c1, c2, c3 = st.columns([4, 5, 3], vertical_alignment="bottom")
        status = c1.segmented_control("Show", list(STATUS), format_func=STATUS.get, key="alert_status",
                                      default="waiting" if waiting else "all") or "all"
        feats = c2.pills("Alert type", feats, selection_mode="multi", key="alert_types",
                         format_func=lambda f: FEATURE_LABEL.get(f, f)) or feats
        cams = c3.multiselect("Camera", cams, format_func=camera_title, key="alert_cams") or cams
    shown = [a for a in rows if a["feature"] in feats and a["camera_id"] in cams
             and status in ("all", a["decision"] or "waiting")]
    shown.sort(key=lambda a: (bool(a["decision"]), -a["t_raised"]))          # waiting first, then newest
    left, right = st.columns([2, 3])
    with left:
        st.caption(f"{len(shown)} of {len(rows)} alerts · waiting ones first")
        filters = (status, tuple(sorted(feats)), tuple(sorted(cams)))
        if ss.get("alert_page_filters") != filters:
            ss.alert_page_filters = filters
            ss.alert_page = 1
        pages = max(1, (len(shown) + ALERTS_PER_PAGE - 1) // ALERTS_PER_PAGE)
        ss.alert_page = min(pages, max(1, ss.get("alert_page", 1)))
        page = st.number_input("Page", min_value=1, max_value=pages, step=1,
                               key="alert_page", disabled=pages == 1, width=150)
        start = (int(page) - 1) * ALERTS_PER_PAGE
        visible = shown[start:start + ALERTS_PER_PAGE]
        if visible:
            st.caption(f"{start + 1}–{start + len(visible)} · page {page} of {pages}")
        selected = next((a for a in shown if a["alert_id"] == ss.get("alert_view")),
                        visible[0] if visible else None)
        # JPEGs dominate memory and UI traffic. Read only this page and the review
        # the operator left open, even as new alerts arrive on another page.
        evidence_ids = {a["alert_id"] for a in visible}
        if selected is not None:
            evidence_ids.add(selected["alert_id"])
        snapshots = {aid: data.alert_snapshot(con, aid) for aid in evidence_ids}
        if not shown:
            st.info("No alert matches these filters. Choose All, or more alert types and cameras.")
        for a in visible:
            alert_card(a, zones, selected is not None and a["alert_id"] == selected["alert_id"],
                       snapshots[a["alert_id"]])
    with right, st.container(key="alert_video"):
        if selected is not None:
            show_alert_snapshot(selected, snapshots[selected["alert_id"]])
            show_alert_in_video(con, selected, zones)
    with st.expander("Numbers by Alert Type"):
        decision_summary(rows)
        if config.is_demo():
            st.caption("People-limit alerts update whenever something is saved in Settings. The other alert types come "
                       "from replaying the recordings: python -m src.features.runner")
        else:
            st.caption("Camera, group and zone limits apply to live observations. Re-check Recordings in Settings "
                       "applies the current limits to saved observations.")
    con.close()


# ---------- pages ----------

def search_page() -> None:
    page_css("search_page")
    with st.container(key="search_page"):
        search_body()


def search_body() -> None:
    st.markdown("<style>textarea {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)
    con = connect()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        with st.container(gap="xxsmall", key="search_head"):
            st.title("Person Search", anchor=False)
            st.caption("Finds a person by clothing and body shape in the recorded CCTV (no face recognition). "
                       "Results are suggestions: confirm or reject every one.")
        cameras = search_cameras(con)

    # the search on the left, the earlier searches beside it (one click back to their results)
    left, right = st.columns([5, 3])
    with left, st.container(key="sec_query"):
        tab_photo, tab_text, tab_voice = st.tabs(["Photo", "Text (Arabic)", "Voice (Arabic)"])
        with tab_photo:
            photo_tab(con, cameras)
        with tab_text:
            text_tab(con, cameras)
        with tab_voice:
            voice_tab(con, cameras)
    with right:
        recent_searches(con)

    if st.session_state.get("search_id"):
        st.divider()
        show_results(con, st.session_state.search_id)
    if st.session_state.get("view"):
        st.divider()
        show_in_video(con, *st.session_state.view)
    con.close()


def settings_page() -> None:
    page_css("settings_page")
    with st.container(key="settings_page"):
        settings.page()


def system_status_page() -> None:
    from src.dashboard.rtx_status_view import page
    page_css("rtx_status_page")
    page()


PAGE_KEYS = ["screen", "search_page", "alerts_page", "settings_page", "rtx_status_page"]   # the outer container of each page


def page_css(current: str) -> None:
    """First element of every page: hides the other pages' parts at once when the page changes
    (Streamlit keeps them on screen until the new page has been drawn)."""
    others = ", ".join(f".st-key-{k}" for k in PAGE_KEYS if k != current)
    st.markdown(f"<style>{others} {{display: none !important;}}</style>", unsafe_allow_html=True)


def camera_page(page: str):
    def run() -> None:
        page_css("screen")
        (wall.live_page if page == "live" else wall.records_page)()
    return run


NAV = {"Live Feed": "nav_live", "Recordings": "nav_records", "Search": "nav_search", "Settings": "nav_settings",
       "Alerts": "nav_alerts", "PC Status": "nav_rtx_status"}


def nav_css(title: str) -> str:
    """The open page's tab: a blue wash, blue text (for Alerts: its bell link at the right end)."""
    key = NAV.get(title)
    if key is None:
        return "<style></style>"     # (an empty element would push the page down: style blocks are hidden)
    return (f"<style>.st-key-header .st-key-{key} a {{background: var(--chosen-fill); color: var(--chosen-ink);}} "
            f".st-key-header .st-key-{key} a::before, .st-key-header .st-key-{key} a :is(span, p) "
            f"{{color: var(--chosen-ink);}}</style>")


@st.fragment(run_every=0.5)
def live_alert_notifications() -> None:
    """Poll only the alert index so the operator can stay on any live dashboard page."""
    with closing(data.connect()) as con:
        cursor, rows = data.new_alert_notifications(con, st.session_state.get("live_alert_cursor"))
    st.session_state.live_alert_cursor = cursor
    intrusions = Counter()
    others = 0
    for _, feature, camera, details in rows:
        if feature == "restricted_entry":
            info = json.loads(details or "{}")
            zone = info.get("zone_label") or info.get("zone") or "Restricted zone"
            intrusions[(camera, zone)] += 1
        else:
            others += 1
    for (camera, zone), count in intrusions.items():
        heading = "Intrusion" if count == 1 else f"{count} intrusions"
        # A camera or zone label may contain Markdown punctuation.
        location = re.sub(r"([\\`*_\[\]()!<>])", r"\\\1", f"{zone} · {camera_label(camera)}")
        st.toast(f"{heading} in {location}", icon=":material/warning:", duration="long")
    if others:
        st.toast(f"{others} new alert{'s' if others > 1 else ''} to review.")


def alerts_link(alerts_page_) -> None:
    """The bell at the right end of the tab bar on Search, Settings and Alerts (the camera pages
    have their own, which updates live): the way to the alerts is in the same place on every page."""
    con = connect()
    waiting = data.undecided_count(con)
    con.close()
    st.space("stretch")
    with st.container(key="nav_alerts", width="content"):
        st.page_link(alerts_page_, label=f"{waiting} Alerts" if waiting else "Alerts",
                     help="Alerts waiting for a decision" if waiting else None)
    if waiting:
        st.markdown("<style>.st-key-nav_alerts a::after {display: block;}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="NABEEH", page_icon=str(ICON), layout="wide")
    live = st.Page(camera_page("live"), title="Live Feed", url_path="cctv", default=True)
    records = st.Page(camera_page("records"), title="Recordings", url_path="records")
    search = st.Page(search_page, title="Search", url_path="search")
    settings_tab = st.Page(settings_page, title="Settings", url_path="settings")
    alerts = st.Page(alerts_page, title="Alerts", url_path="alerts")
    tabs = [live, records, search, settings_tab]
    if not config.is_demo() and mac_selector_path() is None:
        tabs.append(st.Page(system_status_page, title="PC Status", url_path="system-status"))
    page = st.navigation([*tabs, alerts], position="hidden")
    goto = st.session_state.pop("goto", None)                 # asked for by a button on a camera page
    if goto:
        st.switch_page({"records": records, "search": search, "alerts": alerts}[goto])
    st.markdown(f"<style>{STYLE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    if page.title != "Live Feed":
        wall.release_live_video()
    st.markdown(nav_css(page.title), unsafe_allow_html=True)
    st.markdown('<a class="skip-link" href="#main-content">Skip to main content</a>', unsafe_allow_html=True)
    with st.container(gap=None, key="shell"):
        if not config.is_demo():
            live_alert_notifications()
        # the tab bar: name (as wide as the camera list below it, so the tabs start where the
        # cameras start) + the pages; a camera page puts its buttons at its right end (style.css)
        with st.container(horizontal=True, vertical_alignment="center", key="header"):
            st.html(f'<div class="brand">{LOGO}</div>', width="content")   # NABEEH lockup (design system, 2026-11-18)
            for p in tabs:                                            # Alerts: the bell
                with st.container(key=NAV[p.title], width="content"):
                    st.page_link(p, label=p.title)
            if page.title not in ("Live Feed", "Recordings"):          # (a camera page draws its own bell)
                alerts_link(alerts)
        with st.container(key="body"):
            st.markdown('<div id="main-content" tabindex="-1"></div>', unsafe_allow_html=True)
            page.run()


if __name__ == "__main__":
    main()
