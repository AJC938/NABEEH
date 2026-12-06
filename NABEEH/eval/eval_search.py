"""Score photo search against MOT17 ground truth: is the right person in the top 5?

Usage: python -m eval.eval_search

Queries: for each real (ground-truth) pedestrian, one photo cut from the original frame with
the ground-truth box (its largest box that is fully inside the image, at least
`query_min_height_px` tall and `query_min_visibility` visible). The gallery is everything the
pipeline stored, all cameras together. A result is correct if it is on the query's camera and
contains a track that covers that real person (same track -> person mapping as eval_stitching).

Two tests:
- same time: the moment the photo was taken stays in the gallery (easy: the person's own track
  holds nearly the same image). Counts every query, so it also shows whether the pipeline
  tracked and stored the person at all.
- different time (main number): tracks seen within +-`other_time_window_s` of the photo are
  hidden, so the person must be found at another moment. Only queries where the person was
  tracked at another time count.
Both are easier than real use (same camera and day as the gallery). A parent's phone photo from
another place needs our own recorded data (Phase 0).
The query photos are also saved to data/queries/mot17/ as examples for the dashboard.
"""
import json
from collections import Counter

import cv2
import numpy as np

from eval.eval_stitching import track_gt
from eval.eval_tracking import PEDESTRIAN, load_gt
from src import config
from src.models.reid import ReID
from src.pipeline import db
from src.pipeline.video_source import open_source
from src.search.gallery import Gallery, Match, load_gallery, rank
from src.search.photo import crop_box


def pick_queries(gt: np.ndarray, width: int, height: int, min_h: float, min_vis: float) -> list[tuple]:
    """One (person id, 1-based frame, box xyxy) per real pedestrian: their largest usable box."""
    x, y, w, h = gt[:, 2], gt[:, 3], gt[:, 4], gt[:, 5]
    ok = ((gt[:, 7] == PEDESTRIAN) & (gt[:, 6] != 0) & (gt[:, 8] >= min_vis) & (h >= min_h)
          & (x >= 0) & (y >= 0) & (x + w <= width) & (y + h <= height))
    good = gt[ok]
    out = []
    for pid in np.unique(good[:, 1]):
        rows = good[good[:, 1] == pid]
        r = rows[np.argmax(rows[:, 4] * rows[:, 5])]
        out.append((int(pid), int(r[0]), (int(r[2]), int(r[3]), int(r[2] + r[4]), int(r[3] + r[5]))))
    return out


def is_correct(m: Match, gallery: Gallery, cam: str, person: int, gt_map: dict[int, int]) -> bool:
    """Does this result (a person on a camera) contain a track of the real person?"""
    return m.camera_id == cam and any(
        gt_map.get(tid) == person for c, tid, pid, *_ in gallery.rows
        if c == m.camera_id and pid == m.person_id)


def hits(matches: list[Match], gallery: Gallery, cam: str, person: int, gt_map: dict) -> tuple[int, int]:
    """(correct at rank 1, correct within the top k)."""
    flags = [is_correct(m, gallery, cam, person, gt_map) for m in matches]
    return int(bool(flags) and flags[0]), int(any(flags))


def main() -> None:
    th = config.load("thresholds")
    ev, r = th["eval"], th["reid"]
    k = th["search"]["top_k"]
    cams = config.load("cameras").get("cameras", {})
    con = db.connect(config.project_path(th["pipeline"]["db_path"]))
    runs = dict(con.execute("SELECT camera_id, frames FROM runs").fetchall())
    names = [c for c in cams if cams[c].get("gt") and c in runs]
    reid = ReID(r["model"], str(config.project_path(r["weights"])), r["batch_size"])
    gallery = load_gallery(con)
    example_dir = config.project_path(th["search"]["query_dir"]) / "mot17"
    example_dir.mkdir(parents=True, exist_ok=True)

    total, per_cam = Counter(), {}
    for cam in names:
        c = Counter()
        gt_map = track_gt(con, cam, cams[cam]["gt"], runs[cam], ev["iou_threshold"])
        src = open_source(str(config.project_path(cams[cam]["source"])), cams[cam].get("start_time", 0.0))
        queries = pick_queries(load_gt(cams[cam]["gt"], runs[cam]), src.width, src.height,
                               ev["query_min_height_px"], ev["query_min_visibility"])
        crops = [crop_box(src.frame_at(f - 1), box) for _, f, box in queries]
        for (person, f, _), crop in zip(queries, crops):
            cv2.imwrite(str(example_dir / f"{cam}_person{person:03d}.jpg"), crop)
        vectors = reid.embed(crops)

        for (person, f, _), vec in zip(queries, vectors):
            c["queries"] += 1
            c["tracked"] += any(gt_map.get(tid) == person for cc, tid, *_ in gallery.rows if cc == cam)
            top1, topk = hits(rank(gallery, vec, k), gallery, cam, person, gt_map)
            c["same_top1"] += top1
            c["same_topk"] += topk

            tq, win = src.time_of(f - 1), ev["other_time_window_s"]
            keep = np.array([not (cc == cam and t0 <= tq + win and t1 >= tq - win)
                             for cc, _, _, t0, t1, _ in gallery.rows], bool)
            other = gallery.subset(keep)
            if not any(gt_map.get(tid) == person for cc, tid, *_ in other.rows if cc == cam):
                continue   # never tracked at another time: nothing to find
            c["other_queries"] += 1
            top1, topk = hits(rank(other, vec, k), other, cam, person, gt_map)
            c["other_top1"] += top1
            c["other_topk"] += topk
        per_cam[cam] = dict(c)
        total.update(c)

    def pct(a: str, b: str, c: Counter = total) -> float:
        return round(c[a] / c[b], 4) if c[b] else 0.0

    print(f"Photo search on MOT17 ({total['queries']} query photos, gallery {len(gallery.rows)} person "
          f"tracks on {len(names)} cameras)")
    print(f"  people the pipeline tracked at all: {pct('tracked', 'queries'):.1%}")
    print(f"  same time      : top-1 {pct('same_top1', 'queries'):.1%}   top-{k} {pct('same_topk', 'queries'):.1%}")
    print(f"  different time : top-1 {pct('other_top1', 'other_queries'):.1%}   "
          f"top-{k} {pct('other_topk', 'other_queries'):.1%}   ({total['other_queries']} queries)")
    for cam, c in per_cam.items():
        cc = Counter(c)
        print(f"    {cam}: same top-{k} {pct('same_topk', 'queries', cc):.1%} ({cc['queries']})   "
              f"different time top-{k} {pct('other_topk', 'other_queries', cc):.1%} ({cc['other_queries']})")

    result = {
        "main_number": {f"top{k}_different_time": pct("other_topk", "other_queries")},
        "top_k": k,
        "overall": {**dict(total), "tracked_rate": pct("tracked", "queries"),
                    "same_time_top1": pct("same_top1", "queries"), "same_time_topk": pct("same_topk", "queries"),
                    "different_time_top1": pct("other_top1", "other_queries"),
                    "different_time_topk": pct("other_topk", "other_queries")},
        "cameras": per_cam,
        "settings": {k_: ev[k_] for k_ in ("query_min_height_px", "query_min_visibility", "other_time_window_s")},
    }
    out = config.ROOT / "eval" / "results" / "search_mot17.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"saved: {out}\nexample query photos: {example_dir}")


if __name__ == "__main__":
    main()
