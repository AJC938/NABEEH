"""Score child vs. adult against the hand labels in data/labels/child_adult.yaml.

Usage: python -m eval.eval_child

Replays the stored results through the child scorer (read-only). Each tracked person (after
reconnection) is matched to the MOT17 person they overlap most often (IoU >= 0.5): a pedestrian,
someone on a bike, a static (sitting / crouching) person, a distractor or a reflection — or nobody
(e.g. a box around only the visible part of a half-hidden person).
Two views:
- pedestrians (clean labels): accuracy, child recall, adult false-alarm rate on the tracked people
  who are MOT17 pedestrians (class 1).
- operator view: of everyone the system flags as a child, how many really are children
  (precision), and what the others are.
Left out everywhere: people labelled unsure and the calibration adults.
Also: the adults' median height ratio (1.0 = our boxes match the calibration line, fitted on
ground-truth boxes) and how fast each child was flagged.
"""
import json
import sqlite3
from collections import Counter, defaultdict

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from eval.eval_tracking import iou, load_gt
from src import config
from src.alerts.alerts import AlertManager
from src.features.child import ChildScorer, load_references
from src.features.runner import replay, steps
from src.features.view import View, load_clocks

PERSON_LIKE = {1: "pedestrian", 2: "on vehicle", 7: "static", 8: "distractor", 12: "reflection"}


class FlagLog:
    """Replay feature: updates the scorer and remembers when each person was first flagged."""
    name = "flag_log"

    def __init__(self, scorer: ChildScorer):
        self.scorer = scorer
        self.first_seen: dict[tuple[str, int], float] = {}
        self.flagged_at: dict[tuple[str, int], float] = {}

    def update(self, now: float, view: View) -> None:
        since = dict(self.scorer.last)
        self.scorer.update(view)
        for cam in view.cameras:
            for b in view.boxes(cam, since.get(cam, -np.inf)):
                key = (cam, b.person_id)
                self.first_seen.setdefault(key, b.t)
                s = self.scorer.score(*key)
                if s is not None and s >= 0.5:
                    self.flagged_at.setdefault(key, now)


def match_people(con: sqlite3.Connection, cam: str, gt_path: str, frames: int,
                 thr: float) -> dict[int, tuple[int, int]]:
    """Tracked person -> (MOT17 id, class) they overlap most often, person-like classes only."""
    gt = load_gt(gt_path, frames)
    gt = gt[np.isin(gt[:, 7], list(PERSON_LIKE))]
    ours: dict[int, list] = defaultdict(list)
    for f, pid, x1, y1, x2, y2 in con.execute(
            """SELECT d.frame, COALESCE(k.stitched_id, k.track_id), d.x1, d.y1, d.x2, d.y2
               FROM detections d JOIN tracks k USING (camera_id, track_id)
               WHERE d.camera_id = ? AND k.class = 'person'""", (cam,)):
        ours[f + 1].append((pid, x1, y1, x2 - x1, y2 - y1))   # MOT frames are 1-based
    votes: dict[int, Counter] = defaultdict(Counter)
    for f, rows in ours.items():
        g = gt[gt[:, 0] == f]
        if len(g) == 0:
            continue
        sim = iou(g[:, 2:6], np.array([r[1:] for r in rows]))
        for gi, oi in zip(*linear_sum_assignment(-sim)):
            if sim[gi, oi] >= thr:
                votes[rows[oi][0]][(int(g[gi, 1]), int(g[gi, 7]))] += 1
    return {pid: c.most_common(1)[0][0] for pid, c in votes.items()}


def category(match: tuple[int, int] | None, lab: dict) -> str:
    """child | adult | excluded | not a person | no match."""
    if match is None:
        return "no match"
    gid, cls = match
    if gid in (lab.get("unsure") or []) or gid in (lab.get("calibration") or []):
        return "excluded"
    if gid in (lab.get("children") or []) + (lab.get("children_on_bikes") or []):
        return "child"
    return "adult" if cls in (1, 2, 7) else "not a person"


def rate(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def main() -> None:
    th = config.load("thresholds")
    cfg, thr = th["child"], th["eval"]["iou_threshold"]
    cams = config.load("cameras").get("cameras", {})
    with open(config.project_path(cfg["labels"]), encoding="utf-8") as f:
        labels = yaml.safe_load(f)
    refs = load_references()
    path = config.project_path(th["pipeline"]["db_path"])
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    clocks = {c: k for c, k in load_clocks(con).items() if c in labels and c in refs and cams.get(c, {}).get("gt")}

    scorer = ChildScorer(cfg, refs)
    log = FlagLog(scorer)
    t_from, t_to = min(c.start for c in clocks.values()), max(c.end for c in clocks.values())
    replay(con, [log], AlertManager(con, {}), clocks, steps(t_from, t_to, th["replay"]["step_s"]))

    people = []
    for cam, clock in clocks.items():
        matches = match_people(con, cam, cams[cam]["gt"], clock.frames, thr)
        for (_, pid) in sorted(k for k in log.first_seen if k[0] == cam):
            ratio, score, m = scorer.median_ratio(cam, pid), scorer.score(cam, pid), matches.get(pid)
            people.append({"camera": cam, "person_id": pid, "gt_id": m and m[0],
                           "gt_class": m and PERSON_LIKE[m[1]], "category": category(m, labels[cam]),
                           "ratio": None if ratio is None else round(ratio, 3),
                           "score": None if score is None else round(score, 3),
                           "flagged": score is not None and score >= 0.5,
                           "flagged_after_s": (round(log.flagged_at[(cam, pid)] - log.first_seen[(cam, pid)], 1)
                                               if (cam, pid) in log.flagged_at else None)})

    # Pedestrians: clean labels
    ped = [p for p in people if p["gt_class"] == "pedestrian" and p["category"] != "excluded"]
    scored = [p for p in ped if p["score"] is not None]
    cm = Counter((p["category"], p["flagged"]) for p in scored)
    tp, fn, fp, tn = cm[("child", True)], cm[("child", False)], cm[("adult", True)], cm[("adult", False)]
    adult_ratios = [p["ratio"] for p in scored if p["category"] == "adult"]
    # Operator view: everyone flagged
    flagged = [p for p in people if p["flagged"] and p["category"] != "excluded"]
    flagged_by = Counter(f"{p['category']} ({p['gt_class']})" if p["gt_class"] else p["category"] for p in flagged)
    children = [p for p in people if p["category"] == "child"]

    result = {
        "main_number": {"accuracy": rate(tp + tn, len(scored)), "child_recall": rate(tp, tp + fn),
                        "adult_false_alarm_rate": rate(fp, fp + tn),
                        "flagged_precision": rate(sum(p["category"] == "child" for p in flagged), len(flagged))},
        "pedestrians": {"tracked": len(ped), "scored": len(scored), "not_scored": len(ped) - len(scored),
                        "children_flagged": tp, "children_missed": fn, "adults_flagged": fp, "adults_ok": tn},
        "flagged": {"total": len(flagged), "by_category": dict(flagged_by)},
        "adult_ratio": {"median": round(float(np.median(adult_ratios)), 3),
                        "p10_p90": np.percentile(adult_ratios, [10, 90]).round(3).tolist()},
        "children": children,
        "flagged_people": flagged,
        "settings": {k: cfg[k] for k in ("adult_ratio", "child_ratio", "min_boxes", "min_ref_px", "border_px")},
    }

    m = result["main_number"]
    print("\nChild vs. adult")
    print(f"  pedestrians: {result['pedestrians']}")
    print(f"    accuracy {m['accuracy']}  child recall {m['child_recall']}  adult false-alarm rate "
          f"{m['adult_false_alarm_rate']}")
    print(f"    adults' height ratio: median {result['adult_ratio']['median']}, 10-90% {result['adult_ratio']['p10_p90']}")
    print(f"  everyone flagged as a child: {len(flagged)}, really children: {m['flagged_precision']}")
    for k, n in flagged_by.most_common():
        print(f"    {n:>3}  {k}")
    for p in children:
        print(f"  child {p['camera']} P{p['person_id']} (gt {p['gt_id']}, {p['gt_class']}): ratio {p['ratio']} "
              f"score {p['score']} flagged after {p['flagged_after_s']} s")
    out = config.ROOT / "eval" / "results" / "child_mot17.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
