"""Unaccompanied child: a child with no adult nearby -> alert (after T s: the alert rule's minimum duration).

Any adult counts as company — no parent/child pairings are ever stored. "Adult" = any other
person who is not flagged as a child (also people too far away or too briefly seen to be scored).
Distance = between foot points, in adult heights: pixels divided by the reference adult height at
the child's position (the child/adult calibration line). Still pixels, no floor plan: two people at
the same image spot but different depth look close. Children themselves are not company.
"""
import math

from src import config
from src.alerts.alerts import AlertManager
from src.features.child import ChildScorer, ChildSource, load_references
from src.features.view import View


class Unaccompanied:
    """Reports every child with no adult within `max_distance_heights`."""
    name = "unaccompanied"

    def __init__(self, alerts: AlertManager, children: ChildSource | None = None):
        th = config.load("thresholds")
        cfg = th["unaccompanied"]
        self.alerts = alerts
        self.window_s = cfg["window_s"]
        self.min_child_score = cfg["min_child_score"]
        self.max_distance = cfg["max_distance_heights"]
        self.min_ref_px = th["child"]["min_ref_px"]
        self.refs = load_references()
        self.children = children or ChildScorer(th["child"], self.refs)

    def update(self, now: float, view: View) -> None:
        self.children.update(view)
        for camera_id in view.cameras:
            if camera_id not in self.refs:
                continue
            a, b = self.refs[camera_id]
            people = view.latest(camera_id, now - self.window_s)
            scores = {pid: self.children.score(camera_id, pid) for pid in people}
            kids = {pid for pid, s in scores.items() if s is not None and s >= self.min_child_score}
            for pid in kids:
                (x, y), ref = people[pid].foot, a * people[pid].y2 + b
                if ref < self.min_ref_px:
                    continue            # too far away to measure distances
                dists = [math.dist((x, y), q.foot) / ref for qid, q in people.items() if qid not in kids]
                nearest = min(dists, default=math.inf)
                if nearest > self.max_distance:
                    self.alerts.send_alert(
                        now, self.name, camera_id, f"P{pid}", "medium",
                        {"person": pid, "child_score": round(scores[pid], 2),
                         "nearest_adult_heights": None if math.isinf(nearest) else round(nearest, 1),
                         "max_distance_heights": self.max_distance})
