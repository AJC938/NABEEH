"""People limits per camera and per group of cameras (set on the dashboard's Settings page).

Camera: the average number of people in the picture over the frames of the last `window_s`
seconds; more than the camera's limit -> alert. Group (e.g. a room seen by two cameras): the sum
of its cameras' counts; more than the group's limit -> alert, stored on the group's first camera.
Known limits: we count the people the detector finds (too few in dense crowds, see
eval/eval_density.py), and a person seen by two cameras of a group is counted twice (people are
not matched across cameras).
"""
from src import config
from src.alerts.alerts import AlertManager
from src.features import limits
from src.features.view import View


def count_in_view(view: View, camera_id: str, window_s: float) -> float | None:
    """Average number of people in the picture over the last window (None: no frames in it)."""
    frames = view.frames(camera_id, view.now - window_s)
    if not frames:
        return None
    return sum(b.frame in frames for b in view.boxes(camera_id, view.now - window_s)) / len(frames)


class Occupancy:
    """Reports every camera and every group that holds more people than its limit."""
    name = "occupancy"

    def __init__(self, alerts: AlertManager):
        self.alerts = alerts
        self.window_s = config.load("thresholds")["occupancy"]["window_s"]
        site = limits.site()
        self.camera_max = {cam: limits.camera_limit(site, cam) for cam in site.get("cameras") or {}}
        self.groups = {name: (cams, limits.group_limit(site, name)) for name, cams in limits.groups(site).items()
                       if name != limits.NO_GROUP}          # cameras without a group are not one place

    def update(self, now: float, view: View) -> None:
        counts = {cam: count_in_view(view, cam, self.window_s) for cam in view.cameras}
        for cam, count in counts.items():
            limit = self.camera_max.get(cam)
            if limit and count is not None and count > limit:
                self.alerts.send_alert(now, self.name, cam, cam, "high",
                                       {"scope": "camera", "people": round(count, 1), "max": limit})
        for group, (cams, limit) in self.groups.items():
            seen = {cam: counts[cam] for cam in cams if counts.get(cam) is not None}
            if limit and seen and sum(seen.values()) > limit:
                self.alerts.send_alert(now, self.name, sorted(seen)[0], f"group:{group}", "high",
                                       {"scope": "group", "group": group, "people": round(sum(seen.values()), 1),
                                        "max": limit, "cameras": {c: round(n, 1) for c, n in seen.items()}})
