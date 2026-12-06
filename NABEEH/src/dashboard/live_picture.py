"""Draw live modes using only observations aligned to the displayed pixels."""
import cv2
import numpy as np

from src.dashboard import overlays
from src.dashboard.fall_display import FALL_RED, confirmed_fall, fall_label
from src.features.density import severity
from src.features.view import Box
from src.live.tracking import TRACK_ID_STATES, _compact_label, _label_position, published_global_id


def tracking_sample(raw, analyzed, previous, now):
    """Hold an aligned tracking picture until its replacement or freshness deadline."""
    if raw is None:
        return None
    if previous is not None and previous.session != raw.session:
        previous = None
    usable = (analyzed is not None and analyzed.session == raw.session
              and analyzed.rows is not None and 0 <= now - analyzed.captured_at <= 0.5)
    if usable:
        if previous is None or analyzed.sequence >= previous.sequence:
            return analyzed
        # A raw fallback can run ahead of inference. Allow the next analyzed
        # picture to catch up without drawing its boxes on newer camera pixels.
        if 0 <= now - previous.captured_at <= 0.5:
            return previous
    elif (previous is not None and previous.rows is not None
          and 0 <= now - previous.captured_at <= 0.5):
        return previous
    return raw


def _person_number(value):
    if isinstance(value, str) and value.startswith("P") and value[1:].isdigit():
        return int(value[1:])
    return None


_QUALITY_HINT = {
    "low_confidence": "waiting for a confident detection",
    "too_small": "person is too small in this view",
    "border": "person is at the edge of the picture",
    "overlap": "waiting for people to separate",
    "blur": "person image is blurred",
    "exposure": "person image is too dark or bright",
    "contrast": "person image has low contrast",
    "pose_missing": "waiting for a clear full-body view",
    "pose_not_matched": "waiting for a clear full-body view",
    "keypoints": "waiting for a clear full-body view",
}


def _pending_reason(row):
    state = row["state"]
    if state == "RECOVERING":
        return "checking for the previous tracking ID"
    if state == "OCCLUDED":
        return _QUALITY_HINT["overlap"]
    if state == "LOW_CONFIDENCE":
        return _QUALITY_HINT["low_confidence"]
    progress = row.get("progress", {})
    if progress.get("expired_encodings"):
        return "appearance check took too long, retrying with fresh views"
    if progress.get("phase") == "encoding":
        if "encoded_views" in progress:
            return f"checking appearance ({progress['encoded_views']}/{progress['required_crops']} views ready)"
        return "checking appearance"
    if progress.get("quality_reason") in _QUALITY_HINT:
        return _QUALITY_HINT[progress["quality_reason"]]
    if row.get("recovery_only"):
        return "rechecking the previous identity"
    if state.startswith("UNRESOLVED") or state in {"QUARANTINED", "WAITING_SOURCE"}:
        return "waiting for a unique match"
    if "encoded_views" in progress:
        return f"{progress['encoded_views']}/{progress['required_crops']} appearance views checked"
    if progress.get("phase") == "queued":
        return "ready for appearance check"
    if "clean_crops" in progress:
        return f"{progress['clean_crops']}/{progress['required_crops']} clean views"
    return "collecting clean views"


def followed_row(row, follow):
    """Whether this live row shows the followed person (only a number the picture shows counts)."""
    return follow is not None and _person_number(published_global_id(row)) == follow


def _tracking_note(rows, follow):
    count = len(rows)
    details = [f"{count} {'person' if count == 1 else 'people'}"]
    if follow is not None:
        here = any(followed_row(row, follow) for row in rows)
        details.append(f"following P{follow:03d}" + ("" if here else " (not on this camera now)"))
    if count:
        assigned = sum(_person_number(row["global_id"]) is not None for row in rows)
        if any(row.get("state") in TRACK_ID_STATES or row.get("state") == "RECOVERING" for row in rows):
            details.append(f"{assigned} with tracking IDs")
        else:
            details.append(f"{assigned} identified")
        pending = next((row for row in rows if _person_number(row["global_id"]) is None), None)
        if pending is not None:
            details.append(_pending_reason(pending))
    return " · ".join(details)


_BODY_BONES = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
               (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def _body_pose(image, points, scale, color):
    """Render confident body joints only; uncertain or off-picture joints stay hidden."""
    try:
        joints = np.asarray(points, dtype=float)
    except (ValueError, TypeError):
        return
    if joints.shape != (17, 3):
        return
    height, width = image.shape[:2]
    xy = joints[:, :2] * scale
    valid = (np.isfinite(joints).all(axis=1) & (joints[:, 2] >= .5)
             & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    for a, b in _BODY_BONES:
        if valid[a] and valid[b]:
            cv2.line(image, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), color, 2, cv2.LINE_AA)
    for i in range(5, 17):
        if valid[i]:
            cv2.circle(image, tuple(xy[i].astype(int)), 3, color, -1, cv2.LINE_AA)


def _tracking_overlay(image, rows, scale, follow=None, *, zone_context=None, show_pose=False,
                      falls_only=False, timestamp=None):
    """NABEEH colours with the backend's verified labels and collision placement."""
    out = image.copy()
    if zone_context is not None:
        _restricted_outlines(out, *zone_context, scale)
    height, width = out.shape[:2]
    labels = []
    for row in rows:
        fallen = confirmed_fall(row, timestamp)
        if falls_only and not fallen:
            continue
        box = np.asarray(row["bbox"], dtype=float) * scale
        if len(box) != 4 or not np.isfinite(box).all():
            continue
        x1, y1, x2, y2 = map(int, box)
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        gid = published_global_id(row)
        followed = followed_row(row, follow)
        if follow is not None and not followed and not fallen:
            cv2.rectangle(out, (x1, y1), (x2, y2), overlays.GREY, 1)
            if show_pose:
                _body_pose(out, row.get("keypoints"), scale, overlays.GREY)
            continue
        color = FALL_RED if fallen else overlays.YELLOW if followed else overlays.SKY
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3 if fallen else 2)
        if show_pose:
            _body_pose(out, row.get("keypoints"), scale, color)
        labels.append((fall_label(gid, row["fall"].get("kind", "fall")) if fallen
                       else _compact_label(row, gid), color, (x1, y1, x2, y2)))
    occupied = []
    for label, color, box in labels:
        (text_width, text_height), _ = cv2.getTextSize(label, overlays.FONT, .5, 1)
        left, top, right, bottom = _label_position(box, (text_width + 4, text_height + 6),
                                                  (width, height), occupied)
        occupied.append((left, top, right, bottom))
        cv2.rectangle(out, (left, top), (right - 1, bottom - 1), color, -1)
        cv2.putText(out, label, (left + 2, bottom - 4), overlays.FONT, .5,
                    overlays.WHITE if color == FALL_RED else overlays.BLACK, 1, cv2.LINE_AA)
    out.setflags(write=False)
    return out


def _restricted_outlines(image, sample, cam, scene, scale):
    """Draw boundaries into the owned overlay buffer, without assigning identities."""
    zones = getattr(scene, "zones", {}).get("restricted", {}).get(cam, ())
    if not zones:
        return image
    out = image
    height, width = sample.image.shape[:2]
    for zone in zones:
        rule = zone.restriction
        active = rule is not None and rule.active(sample.timestamp)
        points = (zone.scaled_points(width, height) * scale).astype(np.int32)
        color = overlays.SKY if active else overlays.GREY
        cv2.polylines(out, [points], True, color, 2, cv2.LINE_AA)
        x, y = points.min(axis=0)
        label = zone.label or zone.name
        overlays.tag(out, f"{label} | {'Restricted' if active else 'Inactive'}", x, y, color, .4)
    return out


def render(sample, cam, mode, scene, width, message="", trails=(), previous_feet=(), *, check_alerts=True):
    if sample is None:
        img = np.full((int(width * 9 / 16), width, 3), 34, np.uint8)
        cv2.putText(img, "NO VIDEO", (width // 2 - 45, img.shape[0] // 2),
                    overlays.FONT, 0.65, overlays.GREY, 1, cv2.LINE_AA)
        return img, message, False
    width = min(width, sample.image.shape[1])
    s = width / sample.image.shape[1]
    img = sample.image
    if width != img.shape[1]:
        img = cv2.resize(img, (width, round(img.shape[0] * s)), interpolation=cv2.INTER_LINEAR)
    alert = check_alerts and bool(scene.active_alerts(cam, sample.timestamp))
    if mode == "normal":
        return img, "", alert
    if sample.rows is None:
        return img, "Waiting for tracking", False
    if img is sample.image and (mode != "tracking" or trails or scene.follow):
        img = img.copy()  # overlays may draw before the tracking renderer makes its own copy
    rows = sample.rows
    boxes = [Box(cam, r["track_id"], _person_number(r["global_id"]), "person", sample.sequence,
                 sample.timestamp, *r["bbox"], r["confidence"]) for r in rows]
    note = ""
    if mode == "tracking":
        follow = overlays.followed(scene, cam)
        visible_people = {b.person_id for b in boxes}
        for (pid, points) in trails:
            if pid not in visible_people:
                continue
            points = [overlays._p(x, y, s) for t, x, y in points
                      if t <= sample.timestamp and (pid == follow or t >= sample.timestamp - scene.trail_s)]
            if len(points) > 1:
                cv2.polylines(img, [np.array(points, np.int32)], False,
                              overlays.ORANGE if pid == follow else overlays.id_color(pid), 2, cv2.LINE_AA)
        show_pose = getattr(scene, "show_pose", False) or getattr(scene, "pose_camera", None) == cam
        img = _tracking_overlay(img, rows, s, follow, zone_context=(sample, cam, scene),
                                show_pose=show_pose, timestamp=sample.timestamp)
        note = _tracking_note(rows, follow)
        if show_pose:
            visible = sum(bool(row.get("keypoints")) for row in rows)
            note += f" · Pose: {visible}" if visible else " · Waiting for visible body joints"
    elif mode == "density":
        notes = []
        for zone in scene.zones.get("density", {}).get(cam, []):
            inside = [b for b in boxes if zone.contains(*b.foot)]
            observations = [sum(zone.contains(x, y) for x, y in feet) for feet in previous_feet]
            observations.append(len(inside))
            observed_count = sum(observations)/len(observations)
            limit = scene.density["limits"].get(zone.name) or {}
            color = overlays.LEVEL_COLOR[severity(observed_count,limit) if limit else None]
            overlays.fill_zone(img, zone, s, color)
            for b in inside:
                overlays.draw_box(img, b, s, color, 1)
            x, y = zone.points.min(axis=0)
            threshold = limit.get("max", limit.get("medium"))
            count = f"{observed_count:.1f} / {threshold}" if threshold is not None else f"{observed_count:.1f}"
            overlays.tag(img, count, x*s + 4, y*s + 28, color)
            notes.append(f"{count} in {zone.label or zone.name}")
        note = " · ".join(notes) or "no density zone on this camera"
    elif mode == "search":
        n = 0
        for box in boxes:
            hit = scene.search_hits.get((cam, box.person_id))
            if hit and hit["decision"] != "rejected":
                confirmed = hit["decision"] == "confirmed"
                label = ("FOUND · " if confirmed else "") + f"#{hit['rank']} · {hit['score']:.2f}"
                overlays.draw_box(img, box, s, overlays.YELLOW, 5 if confirmed else 3, label)
                n += 1
        note = f"{n} search matches in view"
    confirmed = [row for row in rows if confirmed_fall(row, sample.timestamp)]
    if mode != "tracking" and confirmed:
        img = _tracking_overlay(img, rows, s, falls_only=True, timestamp=sample.timestamp)
    down = sum(row["fall"].get("kind") == "person_down" for row in confirmed)
    falls = len(confirmed) - down
    if falls:
        note += f" · {falls} possible {'fall' if falls == 1 else 'falls'}"
    if down:
        note += f" · {down} {'person' if down == 1 else 'people'} down"
    return img, note, alert
