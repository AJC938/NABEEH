"""Render saved alert evidence using only facts frozen with that picture."""
import math

import cv2
import numpy as np
import streamlit as st

from src.dashboard.restricted_display import restricted_alert_person, restricted_alert_zone
from src.dashboard.fall_display import FALL_LABELS, FALL_RED, fall_alert_person, fall_label


@st.cache_data(max_entries=128, show_spinner=False)
def snapshot_jpeg(snapshot: dict, width: int = 960) -> bytes | None:
    """Cache immutable event previews; never fetch a current frame or current zone."""
    try:
        image = cv2.imdecode(np.frombuffer(snapshot["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        if image is None or (image.shape[1], image.shape[0]) != (snapshot["width"], snapshot["height"]):
            return None
        source_height, source_width = image.shape[:2]
        width = min(max(1, int(width)), source_width)
        scale = width / source_width
        if width != source_width:
            image = cv2.resize(image, (width, max(1, round(source_height * scale))), interpolation=cv2.INTER_AREA)
        details = snapshot["details"]
        feature = snapshot["feature"]
        zone = restricted_alert_zone(details, snapshot["camera_id"], image.shape[1], image.shape[0])
        if zone is not None:
            cv2.polylines(image, [np.rint(zone.points).astype(np.int32)], True, (59, 212, 255), 2, cv2.LINE_AA)
        restricted = feature in {"restricted_entry", "restricted_dwell"}
        fall = feature in FALL_LABELS
        for row in snapshot["rows"]:
            box = tuple(float(value) for value in row.get("bbox", ()))
            if len(box) != 4 or not all(math.isfinite(value) for value in box):
                continue
            x1, y1, x2, y2 = [round(value * scale) for value in box]
            x1, x2 = (max(0, min(image.shape[1] - 1, value)) for value in (x1, x2))
            y1, y2 = (max(0, min(image.shape[0] - 1, value)) for value in (y1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            gid = row.get("global_id")
            target = (fall_alert_person(row, details, snapshot["camera_id"]) if fall else
                      restricted_alert_person(row, details) if restricted else
                      details.get("person") is not None and gid == f"P{int(details['person']):03d}")
            color = (FALL_RED if fall and target else (59, 212, 255) if target
                     else (180, 164, 154) if restricted or fall else (255, 202, 108))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3 if target else 1 if width < 300 else 2)
            if width >= 300 and target:
                label = (fall_label(details.get("global_id"), feature) if fall else
                         gid if isinstance(gid, str) and gid.startswith("P") and gid[1:].isdigit() else "Unidentified")
                cv2.putText(image, label, (x1, max(13, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            .5, color, 1, cv2.LINE_AA)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes() if ok else None
    except (KeyError, TypeError, ValueError, OverflowError, cv2.error):
        return None
