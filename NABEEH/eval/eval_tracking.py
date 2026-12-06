"""Score tracking against MOT17 ground truth (pedestrians only).

Usage: python -m eval.eval_tracking            # every processed camera that has `gt` in cameras.yaml
       python -m eval.eval_tracking cam01 cam02
       python -m eval.eval_tracking --raw      # tracker IDs, before ReID reconnection

MOT17 rules (same as the official TrackEval code):
- Only ground truth with class 1 (pedestrian) and consider-flag 1 is scored.
- A predicted box that matches (IoU >= 0.5) a person we should ignore — on a vehicle, static,
  distractor, reflection — is removed, not counted as a false positive.
- Only our `person` tracks are scored; bags are ignored.
Main number: IDF1. Also MOTA, ID switches, precision, recall.
"""
import argparse
import json
import sqlite3
from datetime import datetime, timezone

import motmetrics as mm
import numpy as np
from scipy.optimize import linear_sum_assignment

from src import config
from src.pipeline import db

PEDESTRIAN = 1
DISTRACTORS = {2, 7, 8, 12}  # person on vehicle, static person, distractor, reflection
METRICS = ["idf1", "mota", "num_switches", "precision", "recall", "num_false_positives",
           "num_misses", "mostly_tracked", "mostly_lost", "num_unique_objects"]
# Which ID to score: after reconnection (what the system shows) or straight from the tracker.
ID_COLUMNS = {"stitched": "COALESCE(t.stitched_id, d.track_id)", "raw": "d.track_id"}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes in (x, y, w, h).

    Own version because motmetrics' iou_matrix uses np.asfarray, removed in NumPy 2.
    """
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    w = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = w * h
    union = (a[:, 2] * a[:, 3])[:, None] + b[:, 2] * b[:, 3] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def distance_matrix(gt: np.ndarray, pred: np.ndarray, thr: float) -> np.ndarray:
    """motmetrics-style distances: 1 - IoU, NaN (= cannot match) when IoU < thr."""
    d = 1 - iou(gt, pred)
    d[d > 1 - thr] = np.nan
    return d


def load_gt(gt_path: str, n_frames: int) -> np.ndarray:
    """MOT ground truth rows, only for frames we actually processed."""
    gt = np.loadtxt(config.project_path(gt_path), delimiter=",")
    return gt[gt[:, 0] <= n_frames]


def load_predictions(con: sqlite3.Connection, camera_id: str,
                     ids: str = "stitched") -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """MOT frame (1-based) -> (ids, boxes xywh) for person tracks. ids: 'stitched' or 'raw'."""
    rows = con.execute(
        f"""SELECT d.frame, {ID_COLUMNS[ids]}, d.x1, d.y1, d.x2, d.y2
            FROM detections d JOIN tracks t USING (camera_id, track_id)
            WHERE d.camera_id = ? AND t.class = 'person'""", (camera_id,)).fetchall()
    arr = np.array(rows, dtype=float).reshape(-1, 6)
    out = {}
    for f in np.unique(arr[:, 0]):
        r = arr[arr[:, 0] == f]
        if len(np.unique(r[:, 1])) < len(r):
            print(f"warning: {camera_id} frame {int(f)} has the same {ids} ID twice")
        boxes = np.column_stack([r[:, 2], r[:, 3], r[:, 4] - r[:, 2], r[:, 5] - r[:, 3]])
        out[int(f) + 1] = (r[:, 1].astype(int), boxes)
    return out


def drop_ignored(gt: np.ndarray, ids: np.ndarray, boxes: np.ndarray, thr: float):
    """Remove predictions matched to distractor-class ground truth (TrackEval MOT17 rule)."""
    if len(gt) == 0 or len(ids) == 0:
        return ids, boxes
    sim = iou(gt[:, 2:6], boxes)
    sim[sim < thr - 1e-9] = 0
    rows, cols = linear_sum_assignment(-sim)
    matched = sim[rows, cols] > 0
    distractor = np.isin(gt[rows, 7], list(DISTRACTORS))
    remove = cols[matched & distractor]
    keep = np.setdiff1d(np.arange(len(ids)), remove)
    return ids[keep], boxes[keep]


def evaluate_camera(con: sqlite3.Connection, camera_id: str, gt_path: str,
                    n_frames: int, thr: float, ids: str = "stitched") -> mm.MOTAccumulator:
    """Build the motmetrics accumulator for one camera."""
    gt = load_gt(gt_path, n_frames)
    preds = load_predictions(con, camera_id, ids)
    acc = mm.MOTAccumulator(auto_id=False)
    empty = (np.zeros(0, int), np.zeros((0, 4)))
    for f in range(1, n_frames + 1):
        g = gt[gt[:, 0] == f]
        ids, boxes = drop_ignored(g, *preds.get(f, empty), thr)
        scored = g[(g[:, 7] == PEDESTRIAN) & (g[:, 6] != 0)]
        dist = distance_matrix(scored[:, 2:6], boxes, thr)
        acc.update(scored[:, 1].astype(int), ids, dist, frameid=f)
    return acc


def track_stats(con: sqlite3.Connection, camera_id: str, ids: str = "stitched",
                short_frames: int = 15) -> dict:
    """Person track count and how many are short fragments (< short_frames frames)."""
    lengths = [n for (n,) in con.execute(
        f"""SELECT COUNT(*) FROM detections d JOIN tracks t USING (camera_id, track_id)
            WHERE d.camera_id = ? AND t.class = 'person' GROUP BY {ID_COLUMNS[ids]}""", (camera_id,))]
    return {"person_tracks": len(lengths),
            "short_person_tracks": sum(n < short_frames for n in lengths)}


def evaluate(cameras: list[str] | None = None, tag: str | None = None, ids: str = "stitched") -> dict:
    """Score processed cameras, print the table, save eval/results/tracking_mot17[_tag].json/.csv.

    ids: 'stitched' (after reconnection, what the system shows) or 'raw' (tracker IDs).
    """
    th = config.load("thresholds")
    thr = th["eval"]["iou_threshold"]
    cams = config.load("cameras").get("cameras", {})
    con = db.connect(config.project_path(th["pipeline"]["db_path"]))
    runs = {r[0]: r for r in con.execute(
        "SELECT camera_id, source, frames, fps, model, imgsz, tracker, seconds FROM runs")}

    names = cameras or [c for c in cams if cams[c].get("gt") and c in runs]
    accs, info = [], {}
    for cid in names:
        if cid not in runs:
            raise SystemExit(f"{cid} has not been processed yet")
        _, source, frames, fps, model, imgsz, tracker, seconds = runs[cid]
        accs.append(evaluate_camera(con, cid, cams[cid]["gt"], frames, thr, ids))
        info[cid] = {"source": source, "frames": frames, "model": model, "imgsz": imgsz,
                     "tracker": tracker, "processing_fps": round(frames / seconds, 2),
                     **track_stats(con, cid, ids)}

    mh = mm.metrics.create()
    summary = mh.compute_many(accs, metrics=METRICS, names=names, generate_overall=True)
    print(f"IDs scored: {ids}")
    print(mm.io.render_summary(summary, formatters=mh.formatters,
                               namemap=mm.io.motchallenge_metric_names))

    out_dir = config.ROOT / "eval" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"tracking_mot17_{tag}" if tag else "tracking_mot17"
    summary.to_csv(out_dir / f"{stem}.csv")
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "main_number": {"IDF1_overall": round(float(summary.loc["OVERALL", "idf1"]), 4)},
        "iou_threshold": thr,
        "ids": ids,
        "runs": info,
        "metrics": {k: {m: (float(v) if isinstance(v, (float, np.floating)) else int(v))
                        for m, v in row.items()} for k, row in summary.to_dict("index").items()},
    }
    with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nIDF1 (overall): {result['main_number']['IDF1_overall']:.3f}")
    print(f"saved: {out_dir / f'{stem}.json'}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Score tracking against MOT17 ground truth.")
    ap.add_argument("cameras", nargs="*")
    ap.add_argument("--tag", help="save as tracking_mot17_<tag>.json (e.g. the tracker name)")
    ap.add_argument("--raw", action="store_true", help="score tracker IDs (before reconnection)")
    args = ap.parse_args()
    evaluate(args.cameras, args.tag, "raw" if args.raw else "stitched")


if __name__ == "__main__":
    main()
