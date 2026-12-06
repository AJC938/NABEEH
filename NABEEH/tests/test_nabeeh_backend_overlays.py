"""Real backend playback keeps NABEEH styling and uncertain IDs stay hidden."""
from types import SimpleNamespace

import numpy as np

from src.dashboard import live_picture, overlays


def row(track=7, gid="P012", state="MATCHED", box=(30, 45, 85, 150)):
    return dict(track_id=track, global_id=gid, state=state, bbox=box, confidence=.95)


def test_live_boxes_use_nabeeh_colors_for_pending_confirmed_and_followed():
    source = np.zeros((180, 230, 3), np.uint8)
    source.setflags(write=False)
    rows = [row(), row(8, None, "IDENTIFYING", (120, 45, 175, 150))]
    image = live_picture._tracking_overlay(source, rows, 1)
    assert tuple(image[100, 30]) == overlays.SKY
    assert tuple(image[100, 120]) == overlays.SKY
    followed = live_picture._tracking_overlay(source, rows, 1, follow=12)
    assert tuple(followed[100, 30]) == overlays.YELLOW
    assert tuple(followed[100, 120]) == overlays.GREY
    assert not source.any() and not image.flags.writeable


def test_unaccepted_number_stays_hidden_and_labels_keep_collision_placement(monkeypatch):
    texts, places = [], []
    original = live_picture._label_position
    def position(box, size, image_size, occupied):
        value = original(box, size, image_size, occupied)
        places.append(value)
        return value
    monkeypatch.setattr(live_picture, "_label_position", position)
    monkeypatch.setattr(live_picture.cv2, "putText", lambda image, text, *args, **kwargs: texts.append(text))
    live_picture._tracking_overlay(np.zeros((240, 240, 3), np.uint8), [
        row(gid="P999", state="OCCLUDED", box=(30, 80, 90, 210)),
        row(8, None, "IDENTIFYING", box=(40, 80, 100, 210))], 1)
    assert texts == ["Occluded", "Identifying"]
    a, b = places
    assert min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1])


def test_tracking_ids_display_without_an_appearance_confirmation(monkeypatch):
    labels = []
    monkeypatch.setattr(live_picture.cv2, "putText", lambda image, text, *args: labels.append(text))
    rows = [row(1, "P012", "TRACK_ASSIGNED"), row(2, "P014", "TRACK_RECOVERED"),
            row(3, None, "RECOVERING")]
    live_picture._tracking_overlay(np.zeros((240, 240, 3), np.uint8), rows, 1)
    assert labels[:2] == ["P012", "P014"]
    assert "T3" in labels[2] and "P" not in labels[2]
    note = live_picture._tracking_note(rows, None)
    assert "2 with tracking IDs" in note and "checking for the previous tracking ID" in note


def test_recorded_pending_person_never_shows_negative_global_id(monkeypatch):
    person = SimpleNamespace(person_id=-17, x1=30, y1=40, x2=85, y2=150, foot=(57.5, 150))
    view = SimpleNamespace(now=100, current=lambda cam: [person], boxes=lambda *args: [])
    scene = SimpleNamespace(trail_s=3, follow=None)
    calls = []
    monkeypatch.setattr(overlays, "draw_box", lambda *args: calls.append(args))
    overlays.draw_tracking(np.zeros((180, 230, 3), np.uint8), 1, view, "A", scene)
    assert calls[0][-1] == "Identifying" and calls[0][3] == overlays.SKY


def test_recording_gap_does_not_repeat_an_unrelated_video_frame():
    archive = SimpleNamespace(frame_at=lambda _: None, rows_between=lambda *args: [])
    assert overlays.frame_index(archive, 123) == (-1, "no recording")


def test_confirmed_live_search_retains_yellow_found_design(monkeypatch):
    sample = SimpleNamespace(image=np.zeros((180, 230, 3), np.uint8), sequence=2,
        captured_at=100, timestamp=100, rows=(row(),))
    scene = SimpleNamespace(active_alerts=lambda *args: [], follow=None,
        search_hits={("A", 12): {"decision": "confirmed", "rank": 1, "score": .91}})
    calls = []
    monkeypatch.setattr(overlays, "draw_box", lambda *args: calls.append(args))
    live_picture.render(sample, "A", "search", scene, 230)
    assert calls[0][3:] == (overlays.YELLOW, 5, "FOUND · #1 · 0.91")
