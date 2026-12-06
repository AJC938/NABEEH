"""Pipeline: video -> detection + tracking -> ReID reconnection -> SQLite + crops -> check video.

Usage (from the project root):
    python -m src.pipeline.run cam01                         # one camera from config/cameras.yaml
    python -m src.pipeline.run all                           # every camera in cameras.yaml
    python -m src.pipeline.run path/to/video.mp4 --camera cam09
Options:
    --show           watch the tracking live in a window while it runs (q to stop)
    --tracker FILE   use another tracker settings file (see config/trackers/)
    --no-stitch      don't reconnect broken tracks (raw tracker IDs only)
    --max-frames N   stop early (quick test)
    --no-overlay     skip the check video
"""
import argparse
import shutil
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np
import yaml

from src import config
from src.models.clip import CLIP
from src.models.reid import ReID
from src.models.yolo import Detection, Tracker
from src.pipeline import db
from src.pipeline.crops import CropKeeper
from src.pipeline.overlay import annotate, render_overlay, show
from src.pipeline.stitch import Stitcher
from src.pipeline.video_source import Frame, open_source


@dataclass
class TrackState:
    """What we know about an active track so far (past frames only)."""
    t_start: float
    t_end: float
    last_frame: int
    class_votes: Counter = field(default_factory=Counter)

    @property
    def cls(self) -> str:
        return self.class_votes.most_common(1)[0][0]


@lru_cache(maxsize=1)
def load_reid(model: str, weights: str, batch_size: int) -> ReID:
    """Load OSNet once per process (shared by all cameras)."""
    return ReID(model, str(config.project_path(weights)), batch_size)


@lru_cache(maxsize=1)
def load_clip(model: str, batch_size: int) -> CLIP:
    """Load CLIP once per process (shared by all cameras)."""
    return CLIP(model, batch_size)


Embedder = Callable[[list[np.ndarray]], np.ndarray]


class CameraRun:
    """Per-camera state: active tracks, crops, appearance and reconnection, written in batches."""

    def __init__(self, camera_id: str, con: sqlite3.Connection, keeper: CropKeeper,
                 embedders: dict[str, Embedder], stitcher: Stitcher, lost_after: int):
        self.camera_id = camera_id
        self.con = con
        self.keeper = keeper
        self.embedders = embedders   # "reid" (OSNet, photo search + reconnection), "clip" (text search)
        self.stitcher = stitcher
        self.lost_after = lost_after
        self.states: dict[int, TrackState] = {}
        self.pending: list[tuple] = []

    def add(self, frame: Frame, dets: list[Detection]) -> None:
        """Take in this frame's tracked boxes."""
        people = []
        for d in dets:
            st = self.states.get(d.track_id)
            if st is None:
                st = self.states[d.track_id] = TrackState(frame.t, frame.t, frame.idx)
            st.t_end, st.last_frame = frame.t, frame.idx
            st.class_votes[d.cls] += 1
            self.pending.append((self.camera_id, d.track_id, frame.idx, frame.t, *d.box, d.conf))
            if d.cls == "person":  # crops only from boxes that really are a person
                self.keeper.offer(d.track_id, frame.idx, frame.image, d.box)
            # Reconnection uses the track's overall class (as display and eval do): the tracker
            # ignores class, so a person track can briefly pick up a "bag" box.
            if st.cls == "person":
                self.stitcher.observe(d.track_id, frame.t, d.box)
                people.append(d.track_id)
        self.stitcher.check_frame(people)

    def display_id(self, track_id: int) -> int:
        """ID to show for a track (after reconnection)."""
        return self.stitcher.root(track_id)

    def flush(self, frame_idx: int, final: bool) -> None:
        """Embed new crops, reconnect, write everything, close tracks that are gone."""
        db.insert_detections(self.con, self.pending)
        self.pending.clear()
        ended = {tid for tid, st in self.states.items()
                 if final or frame_idx - st.last_frame > self.lost_after}

        self._embed_new_crops()
        for tid, st in self.states.items():
            if st.cls == "person":
                self.stitcher.set_vector(tid, self.keeper.vector(tid, "reid"))
        self.stitcher.step(ended)

        for tid, st in self.states.items():
            crop_path, reid_vec, clip_vec = None, None, None
            if st.cls == "person" and self.keeper.has_crops(tid):
                self.keeper.save(tid)
                crop_path = self.keeper.folder(tid).relative_to(config.ROOT).as_posix()
                reid_vec, clip_vec = self.keeper.vector(tid, "reid"), self.keeper.vector(tid, "clip")
            db.upsert_track(self.con, self.camera_id, tid, st.cls, st.t_start, st.t_end,
                            tid not in ended, crop_path, reid_vec, clip_vec)
        db.update_links(self.con, self.camera_id, self.stitcher.changes())
        db.insert_link_candidates(self.con, self.camera_id, self.stitcher.drain_log())
        for tid in ended:
            del self.states[tid]
            self.keeper.drop(tid)
        self.con.commit()

    def _embed_new_crops(self) -> None:
        """Each kept crop gets each kind of vector once, in one batch per kind."""
        for kind, embed in self.embedders.items():
            crops = self.keeper.unembedded(kind)
            if crops:
                for crop, vec in zip(crops, embed([c.image for c in crops])):
                    crop.vectors[kind] = vec


def process_camera(camera_id: str, source: str, start_time: float,
                   max_frames: int | None = None, overlay: bool = True, live: bool = False,
                   tracker_cfg: str | None = None, stitch: bool | None = None) -> bool:
    """Run detection + tracking + reconnection on one source and store the results.

    tracker_cfg / stitch override thresholds.yaml.
    Returns False if the user closed the live window (so `all` stops too).
    """
    db_path = config.project_path(config.load("thresholds")["pipeline"]["db_path"])
    with db.writer_lock(db_path):
        return _process_camera(camera_id, source, start_time, max_frames, overlay, live,
                               tracker_cfg, stitch)


def _process_camera(camera_id: str, source: str, start_time: float, max_frames: int | None,
                    overlay: bool, live: bool, tracker_cfg: str | None, stitch: bool | None) -> bool:
    th = config.load("thresholds")
    p, c, r = th["pipeline"], th["crops"], th["reid"]
    tracker_path = config.project_path(tracker_cfg or p["tracker"])
    with open(tracker_path, encoding="utf-8") as f:
        lost_after = yaml.safe_load(f)["track_buffer"]  # close our track when the tracker drops it
    stitch_cfg = dict(th["stitching"])
    if stitch is not None:
        stitch_cfg["enabled"] = stitch

    path = source if "://" in source else str(config.project_path(source))  # keep URLs as-is
    src = open_source(path, start_time)
    tracker = Tracker(p["model"], p["imgsz"], p["conf"], str(tracker_path), th["classes"])
    con = db.connect(config.project_path(p["db_path"]))
    db.clear_camera(con, camera_id)
    crop_dir = config.project_path(p["crops_dir"]) / camera_id
    shutil.rmtree(crop_dir, ignore_errors=True)
    keeper = CropKeeper(crop_dir, c["per_track"], c["min_gap_frames"],
                        c["min_height_px"], c["edge_margin_px"])
    embedders = {"reid": load_reid(r["model"], r["weights"], r["batch_size"]).embed,
                 "clip": load_clip(th["clip"]["model"], th["clip"]["batch_size"]).embed_images}
    run = CameraRun(camera_id, con, keeper, embedders, Stitcher(stitch_cfg), lost_after)

    frame_idx = -1
    t0 = time.time()
    print(f"[{camera_id}] {source}  {src.width}x{src.height} @ {src.fps:.0f} fps  "
          f"model={p['model']} imgsz={p['imgsz']} tracker={tracker_path.name} "
          f"stitching={'on' if stitch_cfg['enabled'] else 'off'}")
    window = f"{camera_id} - live tracking (q to stop)"
    if live:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    keep_going = True

    for frame in src:
        if max_frames is not None and frame.idx >= max_frames:
            break
        frame_idx = frame.idx
        dets = tracker.update(frame.image)
        if live:
            rate = (frame.idx + 1) / (time.time() - t0)
            header = f"{camera_id}  frame {frame.idx}  t={frame.t:.2f}s  objects {len(dets)}  {rate:.1f} fps"
            boxes = [(run.display_id(d.track_id), d.cls, *d.box) for d in dets]
            if not show(window, annotate(frame.image, boxes, header, th["overlay"]["width"])):
                print(f"[{camera_id}] stopped by user at frame {frame.idx}")
                keep_going = False
                break
        run.add(frame, dets)
        if (frame.idx + 1) % p["flush_every_frames"] == 0:
            run.flush(frame.idx, final=False)
        if (frame.idx + 1) % 50 == 0:
            rate = (frame.idx + 1) / (time.time() - t0)
            print(f"[{camera_id}] frame {frame.idx + 1}  {rate:.2f} fps  active tracks {len(run.states)}",
                  flush=True)

    if live:
        cv2.destroyWindow(window)
    run.flush(frame_idx, final=True)
    seconds = time.time() - t0
    n_frames = frame_idx + 1
    db.record_run(con, camera_id, source, n_frames, src.fps, p["model"], p["imgsz"],
                  tracker_path.name, seconds, src.width, src.height)
    n_tracks = con.execute("SELECT class, COUNT(*) FROM tracks WHERE camera_id = ? GROUP BY class",
                           (camera_id,)).fetchall()
    n_links = con.execute("SELECT COUNT(*) FROM tracks WHERE camera_id = ? AND linked_from IS NOT NULL",
                          (camera_id,)).fetchone()[0]
    print(f"[{camera_id}] done: {n_frames} frames in {seconds:.0f}s "
          f"({n_frames / max(seconds, 1e-9):.2f} fps), tracks: {dict(n_tracks)}, "
          f"reconnected: {n_links} (withdrawn: {run.stitcher.withdrawn})")

    if overlay:
        out = config.project_path(p["output_dir"]) / f"{camera_id}_overlay.mp4"
        render_overlay(con, camera_id, src, out, th["overlay"]["width"], n_frames)
        print(f"[{camera_id}] check video: {out}")
    con.close()
    return keep_going


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="camera id from cameras.yaml, 'all', or a video path/folder")
    ap.add_argument("--camera", help="camera id to store results under (when target is a path)")
    ap.add_argument("--start-time", type=float, default=0.0, help="UTC seconds of first frame (path only)")
    ap.add_argument("--show", action="store_true", help="watch the tracking live in a window")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--no-overlay", action="store_true")
    ap.add_argument("--tracker", help="tracker settings file, e.g. config/trackers/botsort_reid.yaml")
    ap.add_argument("--no-stitch", action="store_true", help="don't reconnect broken tracks")
    args = ap.parse_args()

    cams = config.load("cameras").get("cameras", {})
    if args.target == "all":
        jobs = [(cid, cam["source"], cam.get("start_time", 0.0)) for cid, cam in cams.items()]
    elif args.target in cams:
        cam = cams[args.target]
        jobs = [(args.target, cam["source"], cam.get("start_time", 0.0))]
    else:
        if not args.camera:
            ap.error("when the target is a path, pass --camera (e.g. --camera cam09)")
        jobs = [(args.camera, args.target, args.start_time)]

    for camera_id, source, start_time in jobs:
        if not process_camera(camera_id, source, start_time, args.max_frames, not args.no_overlay,
                              args.show, args.tracker, False if args.no_stitch else None):
            break


if __name__ == "__main__":
    main()
