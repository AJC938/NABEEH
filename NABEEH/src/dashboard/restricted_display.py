"""Restricted-alert presentation, preserving the encounter and boundary at event time."""
import math

import numpy as np

from src.features.zones import Zone


def describe_restricted(feature: str, details: dict, fallback_zone: str = "") -> str:
    where = details.get("zone_label") or fallback_zone or details.get("zone", "restricted zone")
    person = details.get("global_id") or f"Unidentified person (track {details.get('track_id', '?')})"
    if feature == "restricted_entry":
        return f"**{person}** entered **{where}** during restricted hours."
    duration = float(details.get("duration_seconds", 0))
    limit = float(details.get("dwell_seconds") or 0)
    return f"**{person}** in **{where}** for {duration:.1f} s (limit {limit:g} s)."


def restricted_alert_person(row: dict, details: dict) -> bool:
    """An alert belongs to its local encounter even before a P-number is available."""
    return (row.get("track_id") == details.get("track_id")
            and row.get("session") == details.get("session")
            and str(row.get("segment") or "") == str(details.get("segment") or ""))


def restricted_evidence_start(alert: dict) -> float:
    """A stay-limit review includes entry, not only the threshold-crossing frame."""
    start = float(alert["t_start"])
    try:
        entered = float(alert["details"].get("entered_at", start))
    except (TypeError, ValueError):
        return start
    return entered if math.isfinite(entered) and 0 <= entered <= start else start


def restricted_alert_zone(details: dict, camera: str, width: int, height: int):
    """Use the boundary saved with the event, including after an operator edits it."""
    points = np.asarray(details.get("points", []), dtype=np.float32)
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3 or not np.isfinite(points).all():
        return None
    reference = details.get("reference_size")
    if reference and len(reference) == 2 and all(float(v) > 0 for v in reference):
        points = points * np.array([width / reference[0], height / reference[1]], np.float32)
    return Zone(details.get("zone", "restricted"), camera, "restricted", points,
                details.get("zone_label", ""))
