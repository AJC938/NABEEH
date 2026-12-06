"""Crowd density: how many people stand in a zone, and an alert when it is too many.

A person is in a zone when the bottom centre of their box (the foot point) is inside the zone
polygon. The count is the average number of people in the zone over the frames of the last
`window_s` seconds (frames where nobody was detected count as 0). A zone's limit is "no more than
N people" (set on the dashboard's Settings page: zones.yaml `max_people`, else the default for
areas) -> high alert above it. Zones without one use the older two limits in thresholds.yaml
`density.limits`: `medium` reached -> medium alert, `high` reached -> high alert. No limit = no alert.
Known limit: we count the people the detector finds; in dense or far-away crowds it finds only
part of them (see eval/eval_density.py), so the count is too low there.
"""
from src import config
from src.alerts.alerts import AlertManager
from src.features import limits as site_limits
from src.features.view import View
from src.features.zones import Zone, load_zones


def count_in_zone(view: View, zone: Zone, window_s: float) -> float | None:
    """Average number of people in the zone over the last window (None: no frames in it)."""
    frames = view.frames(zone.camera_id, view.now - window_s)
    if not frames:
        return None
    inside = sum(zone.contains(*b.foot) for b in view.boxes(zone.camera_id, view.now - window_s)
                 if b.frame in frames)
    return inside / len(frames)


def severity(count: float, limits: dict) -> str | None:
    """{'max': N}: high above N. {'medium': a, 'high': b}: that level once the count reaches it."""
    if "max" in limits:
        return "high" if count > limits["max"] else None
    if count >= limits["high"]:
        return "high"
    if count >= limits["medium"]:
        return "medium"
    return None


class Density:
    """Reports every density zone that holds too many people (alerts via the AlertManager)."""
    name = "density"

    def __init__(self, alerts: AlertManager):
        cfg = config.load("thresholds")["density"]
        self.alerts = alerts
        self.window_s = cfg["window_s"]
        self.zones = load_zones("density")
        site = site_limits.site()
        self.limits = {z.name: site_limits.zone_limits(z, site, cfg) for zs in self.zones.values() for z in zs}

    def update(self, now: float, view: View) -> None:
        for camera_id in view.cameras:
            for zone in self.zones.get(camera_id, []):
                count = count_in_zone(view, zone, self.window_s)
                limits = self.limits[zone.name]
                level = None if count is None or not limits else severity(count, limits)
                if level:
                    self.alerts.send_alert(now, self.name, camera_id, zone.name, level,
                                           {"people": round(count, 1), **limits})
