"""Draw stored tracks onto the video so tracking can be checked by eye.

Boxes come from the database (not from the tracker directly), so this also checks what was saved.
Usage: python -m src.pipeline.overlay cam01              # write data/output/cam01_overlay.mp4
       python -m src.pipeline.overlay cam01 --play       # watch it in a window at real speed
"""
import argparse
import colorsys
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from src import config
from src.pipeline import db
from src.pipeline.video_source import VideoSource, open_source


def id_color(track_id: int) -> tuple[int, int, int]:
    """Stable, well-spread BGR color for a track id."""
    r, g, b = colorsys.hsv_to_rgb((track_id * 0.618034) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """MPEG-4 (mp4v): built into OpenCV on Windows. Plays in Windows Media Player and VLC.

    H.264 would also play in web browsers, but OpenCV on Windows needs an extra Cisco DLL for it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise IOError(f"Cannot open a video writer for {path}")
    return writer


def draw(image: np.ndarray, boxes: list[tuple], scale: float) -> None:
    """Draw boxes with labels: 'P<id>' for people, 'B<id>' for bags."""
    for track_id, cls, x1, y1, x2, y2 in boxes:
        p1 = (int(x1 * scale), int(y1 * scale))
        p2 = (int(x2 * scale), int(y2 * scale))
        color = id_color(track_id)
        cv2.rectangle(image, p1, p2, color, 2 if cls == "person" else 3)
        label = f"{'P' if cls == 'person' else 'B'}{track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (p1[0], p1[1] - th - 4), (p1[0] + tw + 2, p1[1]), color, -1)
        cv2.putText(image, label, (p1[0] + 1, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def annotate(image: np.ndarray, boxes: list[tuple], header: str, width: int) -> np.ndarray:
    """Resize a full-size frame to `width` and draw its boxes plus a header line."""
    scale = width / image.shape[1]
    size = (width, int(round(image.shape[0] * scale)))
    out = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    draw(out, boxes, scale)
    (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 16), (0, 0, 0), -1)
    cv2.putText(out, header, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def show(window: str, image: np.ndarray, wait_ms: int = 1) -> bool:
    """Show a frame in a window. Returns False when the user presses q/Esc or closes the window."""
    cv2.imshow(window, image)
    key = cv2.waitKey(max(wait_ms, 1)) & 0xFF
    closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
    return not (key in (ord("q"), 27) or closed)


def stored_frames(con: sqlite3.Connection, camera_id: str, src: VideoSource, width: int,
                  max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield each frame with the boxes stored in the database drawn on it."""
    rows = con.execute(  # people are shown with their ID after reconnection
        """SELECT d.frame, COALESCE(t.stitched_id, d.track_id), t.class, d.x1, d.y1, d.x2, d.y2
           FROM detections d JOIN tracks t USING (camera_id, track_id)
           WHERE d.camera_id = ?""", (camera_id,)).fetchall()
    by_frame: dict[int, list[tuple]] = defaultdict(list)
    for frame, *rest in rows:
        by_frame[frame].append(tuple(rest))
    for frame in src:
        if max_frames is not None and frame.idx >= max_frames:
            break
        boxes = by_frame.get(frame.idx, [])
        header = f"{camera_id}  frame {frame.idx}  t={frame.t:.2f}s  objects {len(boxes)}"
        yield annotate(frame.image, boxes, header, width)


def render_overlay(con: sqlite3.Connection, camera_id: str, src: VideoSource, out: Path,
                   width: int, max_frames: int | None = None) -> None:
    """Write `out` with every stored box drawn on its frame."""
    size = (width, int(round(src.height * width / src.width)))
    writer = open_writer(out, src.fps, size)
    try:
        for image in stored_frames(con, camera_id, src, width, max_frames):
            writer.write(image)
    finally:
        writer.release()


def play(con: sqlite3.Connection, camera_id: str, src: VideoSource, width: int,
         max_frames: int | None = None) -> None:
    """Play stored results in a window at the video's real speed (q or Esc to stop)."""
    window = f"{camera_id} - stored results (q to quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    frame_ms = 1000.0 / src.fps
    try:
        t_prev = time.time()
        for image in stored_frames(con, camera_id, src, width, max_frames):
            wait = int(frame_ms - (time.time() - t_prev) * 1000)  # minus time spent reading/drawing
            if not show(window, image, wait):
                break
            t_prev = time.time()
    finally:
        cv2.destroyWindow(window)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check video / playback for a processed camera.")
    ap.add_argument("cameras", nargs="+", help="camera ids, e.g. cam01 cam02")
    ap.add_argument("--play", action="store_true", help="play in a window instead of writing an mp4")
    args = ap.parse_args()
    th = config.load("thresholds")
    p = th["pipeline"]
    con = db.connect(config.project_path(p["db_path"]))
    for camera_id in args.cameras:
        run = con.execute("SELECT source, frames FROM runs WHERE camera_id = ?", (camera_id,)).fetchone()
        if run is None:
            raise SystemExit(f"{camera_id} has not been processed yet: python -m src.pipeline.run {camera_id}")
        source, frames = run
        start = config.load("cameras").get("cameras", {}).get(camera_id, {}).get("start_time", 0.0)
        path = source if "://" in source else str(config.project_path(source))
        src = open_source(path, start)
        if args.play:
            play(con, camera_id, src, th["overlay"]["width"], frames)
        else:
            out = config.project_path(p["output_dir"]) / f"{camera_id}_overlay.mp4"
            render_overlay(con, camera_id, src, out, th["overlay"]["width"], frames)
            print(f"check video: {out}")


if __name__ == "__main__":
    main()
