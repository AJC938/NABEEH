"""Score ReID reconnection (stitching) against MOT17 ground truth.

Usage: python -m eval.eval_stitching

Main number: link precision = correct reconnections / (correct + wrong).
A wrong link merges two different people under one ID. That is worse than a broken track
(in a missing-child search you would follow the wrong person), so precision matters most.
Also reported:
- link recall: of the breaks we could have fixed (same real person, new track started within
  max_gap_s after the old one ended), how many got the same ID back
- IDF1 and ID switches before (raw tracker IDs) and after reconnection
- a threshold sweep over every logged comparison, to choose `min_similarity`
  (approximate: it ignores that an old track can only be continued once)
Each of our tracks is assigned the real person it overlaps most often (IoU >= 0.5);
tracks that never match a real person (false detections, ignored people) are "unknown".
"""
import json
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from eval.eval_tracking import (PEDESTRIAN, drop_ignored, evaluate, iou, load_gt,
                                load_predictions)
from src import config
from src.pipeline import db

SWEEP = [round(x, 2) for x in np.arange(0.50, 0.96, 0.05)]


def track_gt(con, camera_id: str, gt_path: str, n_frames: int, thr: float) -> dict[int, int]:
    """Raw track id -> the real (ground-truth) person it covers most often."""
    gt = load_gt(gt_path, n_frames)
    votes: dict[int, Counter] = defaultdict(Counter)
    for f, (ids, boxes) in load_predictions(con, camera_id, "raw").items():
        g = gt[gt[:, 0] == f]
        ids, boxes = drop_ignored(g, ids, boxes, thr)
        scored = g[(g[:, 7] == PEDESTRIAN) & (g[:, 6] != 0)]
        if len(scored) == 0 or len(ids) == 0:
            continue
        sim = iou(scored[:, 2:6], boxes)
        for r, c in zip(*linear_sum_assignment(-sim)):
            if sim[r, c] >= thr:
                votes[int(ids[c])][int(scored[r, 1])] += 1
    return {tid: c.most_common(1)[0][0] for tid, c in votes.items()}


def verdict(gt_map: dict[int, int], a: int, b: int) -> str:
    """Is linking tracks a and b right? correct | wrong | unknown."""
    if a not in gt_map or b not in gt_map:
        return "unknown"
    return "correct" if gt_map[a] == gt_map[b] else "wrong"


def link_counts(con, camera_id: str, gt_map: dict[int, int], max_gap: float) -> dict:
    """Links made (right/wrong) and breaks that could have been fixed (and were)."""
    rows = con.execute(
        """SELECT track_id, t_start, t_end, COALESCE(stitched_id, track_id), linked_from
           FROM tracks WHERE camera_id = ? AND class = 'person'""", (camera_id,)).fetchall()
    out = Counter(verdict(gt_map, tid, parent) for tid, _, _, _, parent in rows if parent is not None)
    by_person = defaultdict(list)
    for tid, t0, t1, sid, _ in rows:
        if tid in gt_map:
            by_person[gt_map[tid]].append((t0, t1, sid))
    for segs in by_person.values():
        segs.sort()
        for (_, a_end, a_sid), (b_start, _, b_sid) in zip(segs, segs[1:]):
            if 0 < b_start - a_end <= max_gap:
                out["breaks"] += 1
                out["fixed"] += a_sid == b_sid
    return {k: out[k] for k in ("correct", "wrong", "unknown", "breaks", "fixed")}


def sweep(con, camera_id: str, gt_map: dict[int, int], margin: float) -> dict[float, Counter]:
    """For each threshold: what the best logged candidate per new track would give
    (with the configured best-vs-second margin)."""
    cands: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for new, old, sim in con.execute(
            "SELECT new_track_id, old_track_id, similarity FROM link_candidates WHERE camera_id = ?",
            (camera_id,)):
        cands[new].append((sim, old))
    out = {}
    for thr in SWEEP:
        c = Counter()
        for new, lst in cands.items():
            lst.sort(reverse=True)
            (sim, old), second = lst[0], (lst[1][0] if len(lst) > 1 else -1.0)
            if sim >= thr and sim - second >= margin:
                c[verdict(gt_map, new, old)] += 1
        out[thr] = c
    return out


def precision(c: dict) -> float | None:
    n = c["correct"] + c["wrong"]
    return round(c["correct"] / n, 4) if n else None


def main() -> None:
    th = config.load("thresholds")
    thr, max_gap = th["eval"]["iou_threshold"], th["stitching"]["max_gap_s"]
    cams = config.load("cameras").get("cameras", {})
    con = db.connect(config.project_path(th["pipeline"]["db_path"]))
    runs = dict(con.execute("SELECT camera_id, frames FROM runs").fetchall())
    names = [c for c in cams if cams[c].get("gt") and c in runs]

    per_cam, total, sweep_total = {}, Counter(), defaultdict(Counter)
    for cid in names:
        gt_map = track_gt(con, cid, cams[cid]["gt"], runs[cid], thr)
        counts = link_counts(con, cid, gt_map, max_gap)
        per_cam[cid] = {**counts, "precision": precision(counts)}
        total.update(counts)
        for t, c in sweep(con, cid, gt_map, th["stitching"]["min_margin"]).items():
            sweep_total[t].update(c)

    raw = evaluate(names, tag="raw", ids="raw")["metrics"]["OVERALL"]
    stitched = evaluate(names, ids="stitched")["metrics"]["OVERALL"]

    print("\nReconnection (all cameras)")
    print(f"  links made: {total['correct'] + total['wrong'] + total['unknown']}  "
          f"correct {total['correct']}  wrong {total['wrong']}  unknown {total['unknown']}")
    print(f"  link precision: {precision(total)}")
    print(f"  fixable breaks: {total['breaks']}  fixed: {total['fixed']}  "
          f"(recall {total['fixed'] / max(total['breaks'], 1):.1%})")
    print(f"  IDF1: {raw['idf1']:.1%} -> {stitched['idf1']:.1%}   "
          f"ID switches: {raw['num_switches']} -> {stitched['num_switches']}")
    print(f"\nThreshold sweep (best candidate per new track, margin {th['stitching']['min_margin']}):")
    print("  min_similarity  links  correct  wrong  precision")
    for t in SWEEP:
        c = sweep_total[t]
        print(f"  {t:>14.2f}  {c['correct'] + c['wrong'] + c['unknown']:>5}  {c['correct']:>7}  "
              f"{c['wrong']:>5}  {precision(c)}")

    result = {
        "main_number": {"link_precision": precision(total)},
        "min_similarity": th["stitching"]["min_similarity"],
        "min_margin": th["stitching"]["min_margin"],
        "overall": {**dict(total), "precision": precision(total),
                    "recall": round(total["fixed"] / max(total["breaks"], 1), 4),
                    "idf1_raw": raw["idf1"], "idf1_stitched": stitched["idf1"],
                    "id_switches_raw": raw["num_switches"], "id_switches_stitched": stitched["num_switches"]},
        "cameras": per_cam,
        "sweep": {str(t): {**dict(c), "precision": precision(c)} for t, c in sweep_total.items()},
    }
    out = config.ROOT / "eval" / "results" / "stitching_mot17.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
