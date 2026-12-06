"""Hazard zone: a child inside a dangerous area (escalator landing, road, water...) -> alert.

A person counts as a child when their child score (src/features/child.py, own ChildScorer) is at
least `min_child_score`. Their position is the foot point of their latest box in the last
`window_s`. One alert per zone and person; the alert rule's minimum duration filters a single
jittery foot point. Adults in hazard zones are ignored.
"""
from src import config
from src.alerts.alerts import AlertManager
from src.features.child import ChildScorer, ChildSource, load_references
from src.features.view import View
from src.features.zones import load_zones


class Hazard:
    """Reports every (hazard zone, child) pair with the child's foot point inside the zone."""
    name = "hazard"

    def __init__(self, alerts: AlertManager, children: ChildSource | None = None):
        th = config.load("thresholds")
        self.alerts = alerts
        self.window_s = th["hazard"]["window_s"]
        self.min_child_score = th["hazard"]["min_child_score"]
        self.zones = load_zones("hazard")
        self.children = children or ChildScorer(th["child"], load_references())

    def update(self, now: float, view: View) -> None:
        self.children.update(view)
        for camera_id in view.cameras:
            zones = self.zones.get(camera_id, [])
            if not zones:
                continue
            for pid, box in view.latest(camera_id, now - self.window_s).items():
                score = self.children.score(camera_id, pid)
                if score is None or score < self.min_child_score:
                    continue
                for zone in zones:
                    if zone.contains(*box.foot):
                        self.alerts.send_alert(now, self.name, camera_id, f"{zone.name} P{pid}", "high",
                                               {"zone": zone.name, "person": pid, "child_score": round(score, 2)})
