"""Checks of the replay runner on the real stored results (MOT17 cam01-03).

Usage: python -m tests.test_replay      (plain asserts; also runs under pytest)
Works on an in-memory copy of data/tracks.db (opened read-only), so real alerts are not touched.
Checks:
- no feature ever gets a row from the future (t > now),
- the step windows together hand every stored detection to a feature exactly once,
- `current()` returns exactly the people in each camera's latest frame at `now`,
- a probe feature's reports become alerts in the alerts table (minimum duration respected).
"""
import math
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache

from src import config
from src.alerts.alerts import AlertManager, clear_alerts, list_alerts
from src.features.runner import replay, steps
from src.features.view import View, load_clocks
from src.pipeline import db

RULES = {"probe": {"min_duration_s": 2, "cooldown_s": 3}}
CROWD = 20      # probe "alert": at least this many people in a camera's frame


class Probe:
    """Test feature: records everything it is handed and reports crowded frames."""
    name = "probe"

    def __init__(self, manager: AlertManager):
        self.manager = manager
        self.last: dict[str, float] = {}          # camera -> previous step time
        self.handed = Counter()                   # (camera, track, frame) -> times handed over
        self.future_rows = 0
        self.frames: dict[str, list[tuple]] = defaultdict(list)   # camera -> (now, frame, people)

    def update(self, now: float, view: View) -> None:
        for cam in view.cameras:
            rows = view.boxes(cam, self.last.get(cam, -math.inf), cls=None)
            self.last[cam] = now
            self.future_rows += sum(b.t > now for b in rows)
            self.handed.update((b.camera_id, b.track_id, b.frame) for b in rows)
            people = view.current(cam)
            idx = view.frame(cam)
            assert all(b.frame == idx and b.t <= now and b.cls == "person" for b in people)
            self.frames[cam].append((now, idx, len(people)))
            if len(people) >= CROWD:
                self.manager.send_alert(now, "probe", cam, cam, "medium", {"people": len(people)})


def memory_copy() -> sqlite3.Connection:
    """The stored results, copied into memory."""
    path = config.project_path("data/tracks.db")  # Bundled MOT17 test fixture, independent of the live profile.
    src = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con = sqlite3.connect(":memory:")
    src.backup(con)
    src.close()
    db.prepare(con)
    clear_alerts(con, None, None)     # real alerts from earlier replays are not part of these checks
    return con


@lru_cache(maxsize=1)
def replayed():
    """Replay every processed camera once through the probe (shared by the checks below)."""
    con = memory_copy()
    clocks = load_clocks(con)
    assert clocks, "no processed cameras in data/tracks.db (run python -m src.pipeline.run all)"
    manager = AlertManager(con, RULES)
    probe = Probe(manager)
    t_from, t_to = min(c.start for c in clocks.values()), max(c.end for c in clocks.values())
    t0 = time.time()
    n = replay(con, [probe], manager, clocks, steps(t_from, t_to, 1.0))
    print(f"    replayed {', '.join(clocks)}: {n} steps in {time.time() - t0:.2f} s")
    return con, clocks, probe


def test_steps():
    assert list(steps(0.0, 3.0, 1.0)) == [0.0, 1.0, 2.0, 3.0]
    assert list(steps(0.0, 2.5, 1.0)) == [0.0, 1.0, 2.0, 2.5]


def test_clock_must_not_go_back():
    con, clocks, _ = replayed()
    manager = AlertManager(con, RULES)
    try:
        replay(con, [], manager, clocks, [2.0, 1.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_no_future_rows():
    _, _, probe = replayed()
    assert probe.future_rows == 0


def test_every_detection_handed_over_exactly_once():
    con, _, probe = replayed()
    stored = Counter(con.execute("SELECT camera_id, track_id, frame FROM detections").fetchall())
    assert probe.handed == stored, f"{sum(stored.values())} stored vs {sum(probe.handed.values())} handed"


def test_current_is_the_latest_frame():
    con, clocks, probe = replayed()
    for cam, records in probe.frames.items():
        for now, idx, people in records:
            latest = con.execute("SELECT MAX(frame) FROM detections WHERE camera_id = ? AND t <= ?",
                                 (cam, now)).fetchone()[0]   # every frame has detections (MOT17)
            expected = None if now > clocks[cam].end else latest
            assert idx == expected, (cam, now, idx, expected)
            if idx is not None:
                n = con.execute("""SELECT COUNT(*) FROM detections d JOIN tracks k USING (camera_id, track_id)
                                   WHERE d.camera_id = ? AND d.frame = ? AND k.class = 'person'""",
                                (cam, idx)).fetchone()[0]
                assert people == n, (cam, now, people, n)


def test_alerts_follow_the_probe():
    con, _, probe = replayed()
    raised = list_alerts(con, features=["probe"])  # Operator-reviewed alerts stay in the copied fixture.
    assert raised, f"no camera had {CROWD}+ people for 2 s"
    for a in raised:
        counts = {now: people for now, _, people in probe.frames[a["camera_id"]]}
        assert a["t_raised"] - a["t_start"] >= RULES["probe"]["min_duration_s"]
        assert all(counts[t] >= CROWD for t in counts if a["t_start"] <= t <= a["t_raised"])
        assert a["details"]["people"] >= CROWD
    print(f"    probe alerts: {[(a['camera_id'], a['t_start'], a['t_raised'], a['t_end']) for a in raised]}")


def main() -> None:
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"all {len(tests)} replay checks passed")


if __name__ == "__main__":
    main()
