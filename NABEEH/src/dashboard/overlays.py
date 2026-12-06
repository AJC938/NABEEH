"""Pictures for the monitoring wall: one camera frame with the overlay of a mode.

Plain OpenCV drawing on the stored results (no Streamlit here, so it can be checked on its own).
Every overlay only uses data up to the shown frame's time (the replay View), like the features:
child scores as they were known then, alerts only once raised.
"""
import bisect
import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from src.features.child import ChildScorer
from src.features.density import count_in_zone, severity
from src.features.runner import steps
from src.features.view import Box, CameraClock, View
from src.features.zones import Zone

MODES = {   # key -> (label for the mode bar, what the operator sees); icons: dashboard style.css
    "normal": ("Normal", "The plain camera picture, no AI."),
    "tracking": ("Tracking", "Everyone gets an ID (P = person); the line behind each "
                 "person is where they walked in the last seconds. Follow one person to see their whole path."),
    "density": ("Density", "People counted inside each density zone (average over the "
                "last second); the zone turns orange / red at its limits."),
    "children": ("Children", "Only people the system thinks are children (from box "
                 "height), with their child score. ALONE = no adult nearby (unaccompanied-child alert)."),
    "hazard": ("Hazard", "Hazard zones (red). A child inside one is marked IN HAZARD."),
    "items": ("Items", "Only bags, backpacks and suitcases (B = bag), with how long "
              "each has been seen."),
    "search": ("Search Results", "The people found by a search (photo, text or voice): "
               "rank and similarity; green = confirmed by the operator."),
    "alerts": ("All Alerts", "Every alert that is active now, from all "
               "safety features."),
}
FEATURE_SHORT = {"density": "CROWD", "occupancy": "OVER LIMIT", "hazard": "HAZARD", "unaccompanied": "CHILD ALONE"}

FONT = cv2.FONT_HERSHEY_SIMPLEX
# NABEEH design system colours (BGR): tracking boxes are sky blue; yellow = attention only (the
# followed / searched-for person, a match, a zone over its limit, an alert); others grey.
SKY, YELLOW, GREY = (255, 202, 108), (59, 212, 255), (180, 164, 154)      # #6ccaff, #ffd43b, #9aa4b4
WHITE, BLACK = (247, 244, 242), (13, 11, 10)                              # ink #f2f4f7, bg-000 #0a0b0d
ORANGE = RED = YELLOW                    # (older names: attention)
GREEN = CYAN = SKY                       # (older names: normal)
LEVEL_COLOR = {None: SKY, "medium": YELLOW, "high": YELLOW}
PALETTE = [SKY]                          # one colour for every tracked person (the design system's tracking box)
ALERT_HOLD_S = 1.0     # alerts are reported once per replay step: keep showing them until the next one


class ChildTimeline:
    """Each person's child score as it was known at each replay step (never later knowledge)."""

    def __init__(self, scores: dict[tuple[str, int], list[tuple[float, float]]]):
        self.scores = scores
        self.times = {k: [t for t, _ in v] for k, v in scores.items()}

    def score(self, cam: str, person_id: int, t: float) -> float | None:
        i = bisect.bisect_right(self.times.get((cam, person_id), []), t) - 1
        return None if i < 0 else self.scores[(cam, person_id)][i][1]


def child_timeline(con: sqlite3.Connection, clocks: dict[str, CameraClock], cfg: dict,
                   refs: dict, step_s: float) -> dict[tuple[str, int], list[tuple[float, float]]]:
    """Replay the child scorer and note every person's score at every step."""
    scorer, out = ChildScorer(cfg, refs), defaultdict(list)
    t_from, t_to = min(c.start for c in clocks.values()), max(c.end for c in clocks.values())
    for now in steps(t_from, t_to, step_s):
        view, prev = View(con, clocks, now), dict(scorer.last)
        scorer.update(view)
        for cam in view.cameras:
            for pid in {b.person_id for b in view.boxes(cam, prev.get(cam, -math.inf))}:
                s = scorer.score(cam, pid)
                if s is not None:
                    out[(cam, pid)].append((now, s))
    return dict(out)


@dataclass
class Scene:
    """Everything the overlays need besides the frame (shared by all cameras in one update)."""
    con: sqlite3.Connection
    clocks: dict[str, CameraClock]
    zones: dict[str, dict[str, list[Zone]]]     # zone type -> camera -> zones
    density: dict                               # `window_s` + `limits`: zone -> its limit (limits.zone_limits)
    children: ChildTimeline
    alerts: list[dict]                          # stored alerts (all cameras)
    refs: dict = field(default_factory=dict)    # child/adult reference line per camera
    search_hits: dict[tuple[str, int], dict] = field(default_factory=dict)   # (camera, person) -> result
    follow: tuple[str | None, int] | None = None   # tracking: (camera, person) to follow; camera None = every camera
    counts: dict[str, tuple[int, int | None]] = field(default_factory=dict)   # camera -> (people now, its limit)
    trail_s: float = 3.0

    def active_alerts(self, cam: str, t: float) -> list[dict]:
        """Alerts on this camera that are raised and not over at time t (rejected ones = false alarms: hidden)."""
        return [a for a in self.alerts if a["camera_id"] == cam and a["decision"] != "rejected"
                and a["t_raised"] <= t <= a["t_end"] + ALERT_HOLD_S]


def followed(scene, cam: str) -> int | None:
    """The person followed on this camera. A live number is the same person on every camera
    (camera None); a recorded one belongs to its own camera."""
    return scene.follow[1] if scene.follow and scene.follow[0] in (None, cam) else None


# ---------- drawing helpers ----------

def _p(x: float, y: float, s: float) -> tuple[int, int]:
    return int(x * s), int(y * s)


def ascii_text(text: str) -> str:
    """OpenCV's built-in font only draws ASCII."""
    return text.replace("·", "|").encode("ascii", "replace").decode()


def tag(img: np.ndarray, text: str, x: float, y: float, color, scale: float = 0.5) -> None:
    """A filled label with its bottom-left corner at (x, y), kept inside the image."""
    text = ascii_text(text)
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = int(min(max(x, 0), img.shape[1] - w - 8))
    y = int(min(max(y, h + 8), img.shape[0]))
    cv2.rectangle(img, (x, y - h - 8), (x + w + 8, y), color, -1)
    fg = BLACK if sum(color) > 450 else WHITE
    cv2.putText(img, text, (x + 4, y - 5), FONT, scale, fg, 1, cv2.LINE_AA)


def draw_box(img: np.ndarray, b: Box, s: float, color, thick: int = 2, text: str | None = None) -> None:
    cv2.rectangle(img, _p(b.x1, b.y1, s), _p(b.x2, b.y2, s), color, thick, cv2.LINE_AA)
    if text:
        tag(img, text, b.x1 * s, b.y1 * s, color)


def fill_zone(img: np.ndarray, zone: Zone, s: float, color, alpha: float = 0.25) -> None:
    pts = (zone.points * s).astype(np.int32)
    over = img.copy()
    cv2.fillPoly(over, [pts], color)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)
    cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)


def id_color(pid: int):
    return PALETTE[pid % len(PALETTE)]


# ---------- one function per mode: draws on img, returns a short summary ----------

def draw_normal(img, s, view: View, cam, scene: Scene) -> str:
    return ""


def draw_tracking(img, s, view: View, cam, scene: Scene) -> str:
    people = view.current(cam)
    trails: dict[int, list] = defaultdict(list)
    for b in view.boxes(cam, view.now - scene.trail_s):
        trails[b.person_id].append(_p(*b.foot, s))
    follow = followed(scene, cam)
    if follow is not None:   # the followed person's whole path on this camera so far
        path = [_p(*b.foot, s) for b in view.boxes(cam, -math.inf) if b.person_id == follow]
        if len(path) > 1:
            cv2.polylines(img, [np.array(path, np.int32)], False, ORANGE, 3, cv2.LINE_AA)
    for b in people:
        if b.person_id < 0:
            draw_box(img, b, s, SKY, 2, "Identifying")
            continue
        c = id_color(b.person_id)
        if follow is not None and b.person_id != follow:
            draw_box(img, b, s, GREY, 1)
            continue
        if len(trails[b.person_id]) > 1:
            cv2.polylines(img, [np.array(trails[b.person_id], np.int32)], False, c, 2, cv2.LINE_AA)
        draw_box(img, b, s, ORANGE if b.person_id == follow else c, 3 if b.person_id == follow else 2,
                 f"P{b.person_id}")
    return f"{len(people)} people" + (f" · following P{follow}" if follow is not None else "")


def draw_density(img, s, view: View, cam, scene: Scene) -> str:
    notes = []
    for zone in scene.zones.get("density", {}).get(cam, []):
        count = count_in_zone(view, zone, scene.density["window_s"])
        if count is None:
            continue
        limits = scene.density["limits"].get(zone.name)     # {'max': N} | {'medium', 'high'} | None
        limit = (limits or {}).get("max", (limits or {}).get("medium"))
        color = LEVEL_COLOR[severity(count, limits) if limits else None]
        fill_zone(img, zone, s, color)
        for b in view.current(cam):
            if zone.contains(*b.foot):
                cv2.rectangle(img, _p(b.x1, b.y1, s), _p(b.x2, b.y2, s), color, 1, cv2.LINE_AA)
        x, y = zone.points.min(axis=0)
        of = f" / {limit:g}" if limit else ""
        tag(img, f"{count:.1f}{of} people", x * s + 4, y * s + 28, color, 0.6)
        notes.append(f"{count:.1f}{of} in {zone.label or zone.name}")
    return " · ".join(notes) or "no density zone on this camera"


def child_boxes(img, s, view: View, cam, scene: Scene, hazard: bool = False) -> int:
    """Draw every person who counts as a child now; returns how many."""
    alone = {a["details"].get("person"): a["details"] for a in scene.active_alerts(cam, view.now)
             if a["feature"] == "unaccompanied"}
    zones = scene.zones.get("hazard", {}).get(cam, []) if hazard else []
    n = 0
    for b in view.current(cam):
        score = scene.children.score(cam, b.person_id, view.now)
        if score is None or score < 0.5:
            continue
        n += 1
        in_hazard = any(z.contains(*b.foot) for z in zones)
        if in_hazard:
            draw_box(img, b, s, RED, 3, f"IN HAZARD · child {score:.2f}")
        elif b.person_id in alone and not hazard:
            draw_box(img, b, s, RED, 3, f"ALONE · child {score:.2f}")
            if cam in scene.refs and "max_distance_heights" in alone[b.person_id]:   # the 'nearby' limit
                a, c = scene.refs[cam]
                radius = alone[b.person_id]["max_distance_heights"] * (a * b.y2 + c) * s
                cv2.circle(img, _p(*b.foot, s), int(radius), RED, 1, cv2.LINE_AA)
        else:
            draw_box(img, b, s, ORANGE, 2, f"child {score:.2f}")
    return n


def draw_children(img, s, view: View, cam, scene: Scene) -> str:
    n = child_boxes(img, s, view, cam, scene)
    return f"{n} child{'ren' if n != 1 else ''}"


def draw_hazard(img, s, view: View, cam, scene: Scene) -> str:
    zones = scene.zones.get("hazard", {}).get(cam, [])
    for zone in zones:
        fill_zone(img, zone, s, RED, 0.2)
        x, y = zone.points.min(axis=0)
        tag(img, zone.label or zone.name, x * s + 4, y * s + 28, RED)
    n = child_boxes(img, s, view, cam, scene, hazard=True)
    return f"{len(zones)} hazard zone{'s' if len(zones) != 1 else ''} · {n} child{'ren' if n != 1 else ''}"


def draw_items(img, s, view: View, cam, scene: Scene) -> str:
    bags = view.current(cam, "bag")
    from src.dashboard import data
    since = data.bag_starts(scene.con, cam)
    for b in bags:
        draw_box(img, b, s, CYAN, 2, f"B{b.track_id} · {view.now - since.get(b.track_id, view.now):.0f} s")
    return f"{len(bags)} item{'s' if len(bags) != 1 else ''}"


def draw_search(img, s, view: View, cam, scene: Scene) -> str:
    n = 0
    for b in view.current(cam):
        hit = scene.search_hits.get((cam, b.person_id))
        if hit is None or hit["decision"] == "rejected":
            continue
        n += 1
        color = YELLOW                   # a match is yellow; a confirmed one is drawn thicker
        if hit["decision"] == "confirmed":
            draw_box(img, b, s, color, 5, f"FOUND · #{hit['rank']} · {hit['score']:.2f}")
            continue
        draw_box(img, b, s, color, 3, f"#{hit['rank']} · {hit['score']:.2f}")
    return f"{n} search match{'es' if n != 1 else ''} in view"


def draw_alerts(img, s, view: View, cam, scene: Scene) -> str:
    active = scene.active_alerts(cam, view.now)
    zones = {z.name: z for kind in scene.zones.values() for z in kind.get(cam, [])}
    people = {b.person_id: b for b in view.current(cam)}
    for a in active:
        zone = zones.get(a["details"].get("zone") or a["subject"])
        if zone is not None:
            fill_zone(img, zone, s, RED, 0.2)
        b = people.get(a["details"].get("person"))
        if b is not None:
            draw_box(img, b, s, RED, 3, FEATURE_SHORT.get(a["feature"], a["feature"]))
    for i, a in enumerate(active[:4]):
        tag(img, f"! {FEATURE_SHORT.get(a['feature'], a['feature'])} · {a['subject']} · {a['severity']}",
            8, 62 + 26 * i, RED)
    return f"{len(active)} active alert{'s' if len(active) != 1 else ''}"


DRAW = {"normal": draw_normal, "tracking": draw_tracking, "density": draw_density, "children": draw_children,
        "hazard": draw_hazard, "items": draw_items, "search": draw_search, "alerts": draw_alerts}


# ---------- one tile ----------

def frame_index(clock: CameraClock, t: float) -> tuple[int, str]:
    """Frame to show at time t and the camera's state: live | ended | not started."""
    idx = clock.frame_at(t)
    if idx is not None:
        return idx, "live"
    if hasattr(clock, "rows_between"):
        return -1, "no recording"
    return (clock.frames - 1, "ended") if t > clock.end else (0, "not started")


def picture(image: np.ndarray, idx: int, state: str, mode: str, cam: str, scene: Scene,
            width: int) -> tuple[np.ndarray, str, bool]:
    """The frame scaled to `width` with the mode's overlay (dimmed with a message if the camera has
    no frame now). Returns the picture, the mode's short summary and whether an alert is active."""
    s = width / image.shape[1]
    img = cv2.resize(image, (width, int(image.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if state != "live":
        img[:] = (img * 0.35).astype(np.uint8)
        text = "Recording ended" if state == "ended" else "Not started yet"
        (tw, _), _ = cv2.getTextSize(text, FONT, 0.9, 2)
        cv2.putText(img, text, ((width - tw) // 2, img.shape[0] // 2), FONT, 0.9, WHITE, 2, cv2.LINE_AA)
        return img, "", False
    view = View(scene.con, scene.clocks, scene.clocks[cam].time_of(idx))
    note = DRAW[mode](img, s, view, cam, scene)
    return img, note, bool(scene.active_alerts(cam, view.now))


def render(image: np.ndarray, idx: int, state: str, mode: str, cam: str, title: str,
           scene: Scene, width: int) -> np.ndarray:
    """`picture` with its summary written on it and a camera label bar (for a plain image)."""
    img, note, alert_now = picture(image, idx, state, mode, cam, scene, width)
    h = img.shape[0]
    if note:
        tag(img, note, 8, 30, (40, 40, 40))
    bar = img[h - 30:h].astype(np.float32) * 0.35
    img[h - 30:h] = bar.astype(np.uint8)
    dot = YELLOW if alert_now else (SKY if state == "live" else GREY)
    cv2.circle(img, (16, h - 15), 5, dot, -1, cv2.LINE_AA)
    cv2.putText(img, ascii_text(title), (28, h - 10), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    return img
