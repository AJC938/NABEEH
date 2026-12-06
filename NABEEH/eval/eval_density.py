"""Score crowd density counting and density alerts against MOT17 ground truth.

Usage: python -m eval.eval_density

The same code runs twice through the replay runner: once on our stored detections, once on the
MOT17 ground-truth boxes loaded into an in-memory database of the same shape ("truth"). Truth
counts every annotated person (pedestrians, people on vehicles, static people), also those hidden
behind others: the real number of people in the zone. A second truth counts only people at least
25% visible, to show how much of the error comes from people the camera can hardly see.
Main numbers:
- count error: mean absolute difference per second between our count and the true count
  (in people and in % of the true count), and the bias (negative = we count too few),
- alerts: our alerts vs the alerts the same rules raise on the true counts. An alert of ours that
  overlaps in time with a true alert of the same zone is correct, otherwise a false alarm; a true
  alert with no overlapping alert of ours is missed.
Nothing is written to data/tracks.db (both replays use in-memory databases).
The zone limits are part of the test scenario (chosen from the true counts so that each zone is
crowded for part of the clip), not tuned on our counts.
"""
import json
import sqlite3
from collections import defaultdict

import numpy as np

from src import config
from src.alerts.alerts import AlertManager, clear_alerts, list_alerts
from src.features.density import Density, count_in_zone
from src.features.runner import replay, steps
from src.features.view import CameraClock, View, load_clocks
from src.pipeline import db

PEOPLE = (1, 2, 7)       # MOT17 classes: pedestrian, person on vehicle, static person
MIN_VISIBLE = 0.25       # "visible" truth: people at least this visible


class CountLog:
    """Replay feature that only records each zone's count at every step."""
    name = "count_log"

    def __init__(self, zones: list, window_s: float):
        self.zones, self.window_s = zones, window_s
        self.counts: dict[str, dict[float, float]] = defaultdict(dict)   # zone -> now -> count

    def update(self, now: float, view: View) -> None:
        for z in self.zones:
            if z.camera_id in view.cameras:
                c = count_in_zone(view, z, self.window_s)
                if c is not None:
                    self.counts[z.name][now] = c


def truth_database(cams: dict, clocks: dict[str, CameraClock], min_visible: float) -> sqlite3.Connection:
    """In-memory database holding MOT17 ground-truth people as if they were our detections."""
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    for cam, clock in clocks.items():
        gt = np.loadtxt(config.project_path(cams[cam]["gt"]), delimiter=",")
        gt = gt[np.isin(gt[:, 7], PEOPLE) & (gt[:, 8] >= min_visible) & (gt[:, 0] <= clock.frames)]
        db.insert_detections(con, [(cam, int(i), int(f) - 1, clock.time_of(int(f) - 1), x, y, x + w, y + h, 1.0)
                                   for f, i, x, y, w, h in gt[:, :6]])
        for i in np.unique(gt[:, 1]):
            f = gt[gt[:, 1] == i, 0]
            db.upsert_track(con, cam, int(i), "person", clock.time_of(int(f.min()) - 1),
                            clock.time_of(int(f.max()) - 1), False, None)
        db.record_run(con, cam, "MOT17 ground truth", clock.frames, clock.fps, "", 0, "", 0,
                      clock.width, clock.height)
    return con


def memory_copy(path) -> sqlite3.Connection:
    """Our stored results, copied into memory (the real database is only read)."""
    src = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con = sqlite3.connect(":memory:")
    src.backup(con)
    src.close()
    db.prepare(con)
    clear_alerts(con, None, None)     # alerts of earlier replays are not part of this test
    return con


def run_density(con: sqlite3.Connection, clocks: dict[str, CameraClock], th: dict) -> tuple[dict, list]:
    """Replay density on one database: (zone -> now -> count, alerts)."""
    manager = AlertManager(con, th["alerts"])
    density = Density(manager)
    log = CountLog([z for zs in density.zones.values() for z in zs], density.window_s)
    t_from, t_to = min(c.start for c in clocks.values()), max(c.end for c in clocks.values())
    replay(con, [density, log], manager, clocks, steps(t_from, t_to, th["replay"]["step_s"]))
    return log.counts, list_alerts(con)


def count_error(ours: dict[float, float], truth: dict[float, float]) -> dict:
    """Per-second count error of one zone (or several, pooled)."""
    diff = np.array([ours[t] - truth[t] for t in truth])
    true = np.array(list(truth.values()))
    return {"seconds": len(diff), "true_mean": round(float(true.mean()), 2),
            "ours_mean": round(float(np.mean([ours[t] for t in truth])), 2),
            "mae": round(float(np.abs(diff).mean()), 2),
            "mae_percent": round(float(np.abs(diff).mean() / true.mean() * 100), 1),
            "bias": round(float(diff.mean()), 2)}


def overlaps(a: dict, b: dict) -> bool:
    return a["subject"] == b["subject"] and a["t_start"] <= b["t_end"] and b["t_start"] <= a["t_end"]


def alert_match(ours: list[dict], truth: list[dict]) -> dict:
    """Correct alerts, false alarms and missed alerts (by time overlap in the same zone)."""
    correct = [a for a in ours if any(overlaps(a, t) for t in truth)]
    delays = [a["t_raised"] - min(t["t_raised"] for t in truth if overlaps(a, t)) for a in correct]
    return {"ours": len(ours), "true": len(truth), "correct": len(correct),
            "false_alarms": len(ours) - len(correct),
            "missed": sum(not any(overlaps(a, t) for a in ours) for t in truth),
            "mean_delay_s": round(float(np.mean(delays)), 1) if delays else None}


def crowded_seconds(ours: dict, truth: dict, limit: float) -> dict:
    """Seconds at or above the medium limit: how many true ones we flagged, and how many of ours were real."""
    hit = sum(ours[t] >= limit and truth[t] >= limit for t in truth)
    n_ours = sum(ours[t] >= limit for t in truth)
    n_true = sum(truth[t] >= limit for t in truth)
    return {"true": n_true, "ours": n_ours, "both": hit,
            "recall": round(hit / n_true, 3) if n_true else None,
            "precision": round(hit / n_ours, 3) if n_ours else None}


def main() -> None:
    th = config.load("thresholds")
    cams = config.load("cameras").get("cameras", {})
    ours_db = memory_copy(config.project_path(th["pipeline"]["db_path"]))
    clocks = {c: k for c, k in load_clocks(ours_db).items() if cams.get(c, {}).get("gt")}
    ours_counts, ours_alerts = run_density(ours_db, clocks, th)
    true_counts, true_alerts = run_density(truth_database(cams, clocks, 0.0), clocks, th)
    vis_counts, _ = run_density(truth_database(cams, clocks, MIN_VISIBLE), clocks, th)
    limits = th["density"]["limits"]

    zones = {}
    for zone in sorted(true_counts):
        zones[zone] = {
            "limits": limits[zone],
            "count_vs_true": count_error(ours_counts[zone], true_counts[zone]),
            "count_vs_visible": count_error(ours_counts[zone], vis_counts[zone]),
            "crowded_seconds": crowded_seconds(ours_counts[zone], true_counts[zone], limits[zone]["medium"]),
            "alerts": alert_match([a for a in ours_alerts if a["subject"] == zone],
                                  [a for a in true_alerts if a["subject"] == zone]),
            "series": {"t": sorted(true_counts[zone]),   # for plots in the write-up
                       **{name: [round(c[zone][t], 2) for t in sorted(true_counts[zone])]
                          for name, c in (("true", true_counts), ("visible", vis_counts), ("ours", ours_counts))}},
        }
    pooled = lambda counts: {(z, t): c for z in true_counts for t, c in counts[z].items()}
    overall = {"count_vs_true": count_error(pooled(ours_counts), pooled(true_counts)),
               "count_vs_visible": count_error(pooled(ours_counts), pooled(vis_counts)),
               "alerts": alert_match(ours_alerts, true_alerts)}

    print("\nCrowd density (per-second count in each zone, and alerts)")
    print(f"  {'zone':<17} {'true':>5} {'ours':>5} {'MAE':>5} {'MAE%':>5} {'bias':>6}  {'MAE vs visible':>14}  "
          f"crowded s: true/ours/both  alerts ours/true  correct  false  missed")
    for zone, r in zones.items():
        c, v, a, s = r["count_vs_true"], r["count_vs_visible"], r["alerts"], r["crowded_seconds"]
        print(f"  {zone:<17} {c['true_mean']:>5} {c['ours_mean']:>5} {c['mae']:>5} {c['mae_percent']:>5} "
              f"{c['bias']:>6}  {v['mae']:>14}  {s['true']:>14}/{s['ours']}/{s['both']:<6}  "
              f"{a['ours']:>9}/{a['true']:<5}  {a['correct']:>7}  {a['false_alarms']:>5}  {a['missed']:>6}")
    c, a = overall["count_vs_true"], overall["alerts"]
    print(f"  overall: count MAE {c['mae']} people/s ({c['mae_percent']}% of the true count), bias {c['bias']}; "
          f"alerts correct {a['correct']}, false alarms {a['false_alarms']}, missed {a['missed']}")

    result = {"main_number": {"count_mae": c["mae"], "count_mae_percent": c["mae_percent"],
                              "alerts_correct": a["correct"], "false_alarms": a["false_alarms"],
                              "alerts_missed": a["missed"]},
              "window_s": th["density"]["window_s"], "alert_rule": th["alerts"]["density"],
              "overall": overall, "zones": zones,
              "alerts_ours": ours_alerts, "alerts_true": true_alerts}
    out = config.ROOT / "eval" / "results" / "density_mot17.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
