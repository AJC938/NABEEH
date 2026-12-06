"""Replay runner: steps a clock over the stored results and updates every safety feature.

Usage (from the project root):
    python -m src.features.runner                          # every processed camera, every feature
    python -m src.features.runner cam02 --features density
Options:
    --step S    seconds between updates (default: thresholds.yaml `replay.step_s`)
    --force     retained for compatibility; operator decisions are preserved

At every step each feature gets `update(now, view)`. The View only returns rows with t <= now, so
no feature can use future frames. Features report conditions to the AlertManager, which raises the
alerts (minimum duration, cooldown, severity) into the `alerts` table.
Replaying first deletes the old alerts of the replayed cameras and features.
The same loop can later serve a live stream: only the clock changes (wall-clock time instead of
stepping through the recording).
"""
import argparse
import math
import sqlite3
import time
from typing import Callable, Iterable, Iterator, Protocol

from src import config
from src.alerts import alerts
from src.alerts.alerts import AlertManager
from src.features.child import ChildAdult
from src.features.density import Density
from src.features.hazard import Hazard
from src.features.occupancy import Occupancy
from src.features.unaccompanied import Unaccompanied
from src.features.view import CameraClock, View, load_clocks
from src.pipeline import db


class Feature(Protocol):
    """A safety feature (one file in src/features/). It gets the AlertManager when created.
    Optional: `finish(con)`, called after the replay to store per-track results."""
    name: str

    def update(self, now: float, view: View) -> None:
        """Look at the data up to `now`; report every condition that holds via send_alert."""


# feature name -> class taking the AlertManager (runs in this order at every step)
FEATURES: dict[str, Callable[[AlertManager], Feature]] = {
    "child": ChildAdult,
    "density": Density,
    "occupancy": Occupancy,
    "hazard": Hazard,
    "unaccompanied": Unaccompanied,
}


def steps(t_from: float, t_to: float, step_s: float) -> Iterator[float]:
    """Clock times t_from, t_from + step, ... and finally t_to (so the last frames are seen too)."""
    k = 0
    while t_from + k * step_s < t_to:
        yield t_from + k * step_s
        k += 1
    yield t_to


def replay(con: sqlite3.Connection, features: list[Feature], manager: AlertManager,
           clocks: dict[str, CameraClock], clock: Iterable[float]) -> int:
    """Update every feature at every clock time, in time order. Returns the number of steps."""
    n, last = 0, -math.inf
    for now in clock:
        if now < last:
            raise ValueError(f"clock went back in time: {now} after {last}")
        view = View(con, clocks, now)
        for feature in features:
            feature.update(now, view)
        manager.end_step(now)
        n, last = n + 1, now
    return n


def run(cameras: list[str] | None, names: list[str] | None, step_s: float | None, force: bool) -> list[dict]:
    """Replay stored results of these cameras (None = all processed) through these features.
    Returns the alerts raised (the dashboard's Settings page shows how many)."""
    th = config.load("thresholds")
    step_s = step_s or th["replay"]["step_s"]
    names = [n for n in FEATURES if n in names] if names else list(FEATURES)
    db_path = config.project_path(th["pipeline"]["db_path"])
    with db.writer_lock(db_path):
        con = db.connect(db_path)
        clocks = load_clocks(con, cameras)
        missing = sorted(set(cameras or []) - set(clocks))
        if missing:
            print(f"not processed, skipped: {', '.join(missing)}")
        if not clocks:
            raise SystemExit("No processed cameras to replay. Run: python -m src.pipeline.run all")
        cams = list(clocks)
        removed = alerts.clear_alerts(con, cams, names)

        replay_start_id = con.execute("SELECT COALESCE(MAX(alert_id),0) FROM alerts").fetchone()[0]
        manager = AlertManager(con, th.get("alerts") or {})
        features = [FEATURES[n](manager) for n in names]
        t_from = min(c.start for c in clocks.values())
        t_to = max(c.end for c in clocks.values())
        print(f"replay {', '.join(cams)}  t = {t_from:.1f} .. {t_to:.1f} s  step {step_s} s  "
              f"features: {', '.join(names) or 'none built yet'}"
              + (f"  (replacing {removed} old alerts)" if removed else ""))
        t0 = time.time()
        n = replay(con, features, manager, clocks, steps(t_from, t_to, step_s))
        for feature in features:
            if hasattr(feature, "finish"):
                feature.finish(con)
        # A decided episode may be found again with slightly different bounds.
        # Keep the operator's row and suppress the duplicate undecided suggestion.
        con.execute("""DELETE FROM alerts AS fresh WHERE fresh.alert_id > ? AND fresh.decision IS NULL
                       AND EXISTS (SELECT 1 FROM alerts AS kept WHERE kept.decision IS NOT NULL
                       AND fresh.feature=kept.feature AND fresh.camera_id=kept.camera_id
                       AND fresh.subject=kept.subject AND fresh.t_start<=kept.t_end
                       AND kept.t_start<=fresh.t_end)""", (replay_start_id,))
        con.commit()
        raised = alerts.list_alerts(con, cams, names)
        print(f"done: {n} steps in {time.time() - t0:.1f} s, {len(raised)} alerts")
        for a in raised:
            print(f"  #{a['alert_id']:<4} raised t={a['t_raised']:7.1f}s  {a['feature']:<14} {a['camera_id']} "
                  f"{a['subject']:<18} {a['severity']:<6} lasted {a['t_start']:.1f}-{a['t_end']:.1f}s  "
                  f"{a['details']}")
        con.close()
        return raised


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cameras", nargs="*", help="camera ids (default: every processed camera)")
    ap.add_argument("--features", nargs="+", choices=sorted(FEATURES), help="default: every feature")
    ap.add_argument("--step", type=float, help="seconds between updates")
    ap.add_argument("--force", action="store_true", help="compatibility option; decided alerts are preserved")
    args = ap.parse_args()
    run(args.cameras or None, args.features, args.step, args.force)


if __name__ == "__main__":
    main()
