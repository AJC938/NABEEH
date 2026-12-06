"""Fall presentation uses the event's local encounter, never a guessed identity."""
import math


# User-requested exception to NABEEH's palette, reserved for falls and people down.
FALL_RED = (72, 72, 235)  # BGR, #eb4848
FALL_LABELS = {"fall": "Possible fall", "person_down": "Person down"}


def confirmed_fall(row: dict, timestamp: float | None = None) -> bool:
    fall = row.get("fall")
    if (not isinstance(fall, dict) or fall.get("state") != "confirmed"
            or fall.get("kind", "fall") not in FALL_LABELS):
        return False
    if timestamp is not None:
        try:
            observed = float(fall["observed_at"])
            return math.isfinite(observed) and abs(observed - timestamp) <= .001
        except (KeyError, TypeError, ValueError):
            return False
    return True


def fall_label(global_id=None, kind="fall") -> str:
    known = (isinstance(global_id, str) and global_id.startswith("P")
             and global_id[1:].isdigit() and int(global_id[1:]) > 0)
    label = FALL_LABELS.get(kind, FALL_LABELS["fall"])
    return f"{global_id} | {label}" if known else label


def describe_fall(details: dict, kind=None) -> str:
    kind = details.get("kind", "fall") if kind is None else kind
    label = fall_label(details.get("global_id"), kind)
    person = label.split(" | ")[0] if " | " in label else "Unidentified person"
    if kind == "person_down":
        return f"**{person}** was observed lying down. Review the saved evidence."
    return f"Possible fall involving **{person}**. Review the saved evidence."


def fall_alert_person(row: dict, details: dict, camera: str) -> bool:
    """Only the camera and local encounter frozen when this alert was raised."""
    if details.get("camera_id", camera) != camera:
        return False
    if row.get("camera_id", camera) != camera:
        return False
    if any(details.get(key) in (None, "") for key in ("session", "segment", "track_id")):
        return False
    return (row.get("track_id") == details["track_id"]
            and row.get("session") == details["session"]
            and str(row.get("segment")) == str(details["segment"]))


def fall_evidence_start(alert: dict) -> float:
    start = float(alert["t_start"])
    try:
        onset = float(alert["details"].get("onset_at", start))
    except (TypeError, ValueError):
        return start
    return onset if math.isfinite(onset) and 0 <= onset <= start else start
