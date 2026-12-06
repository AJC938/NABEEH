"""People limits set on the dashboard's Settings page, and the camera groups they belong to.

Three levels, each "no more than N people":
- a drawn counting area (zones.yaml `max_people`),
- a whole camera picture (cameras.yaml, the camera's `max_people`),
- a group of cameras, e.g. a room (cameras.yaml `groups.<name>.max_people`).
Where no own limit is set, the default of that level applies (cameras.yaml `default_limits`:
`area`, `camera`, `group`); no default either = no limit.
A camera's group is its `area` in cameras.yaml. `groups` also lists groups without cameras yet.
"""
from src import config
from src.features.zones import Zone

NO_GROUP = "Other cameras"       # shown for cameras without a group


def site() -> dict:
    """cameras.yaml as a whole (cameras, groups, default limits, main camera)."""
    return config.load("cameras")


def _number(value) -> int | None:
    return int(value) if isinstance(value, (int, float)) and value > 0 else None


def default_limit(site: dict, level: str) -> int | None:
    """The default of a level: 'area', 'camera' or 'group'."""
    return _number((site.get("default_limits") or {}).get(level))


def group_of(site: dict, camera_id: str) -> str:
    return (site.get("cameras") or {}).get(camera_id, {}).get("area") or NO_GROUP


def groups(site: dict) -> dict[str, list[str]]:
    """Group name -> its cameras (groups without cameras included)."""
    out: dict[str, list[str]] = {name: [] for name in (site.get("groups") or {})}
    for camera_id in site.get("cameras") or {}:
        out.setdefault(group_of(site, camera_id), []).append(camera_id)
    return out


def camera_limit(site: dict, camera_id: str) -> int | None:
    own = _number((site.get("cameras") or {}).get(camera_id, {}).get("max_people"))
    return own or default_limit(site, "camera")


def group_limit(site: dict, group: str) -> int | None:
    own = _number(((site.get("groups") or {}).get(group) or {}).get("max_people"))
    return own or default_limit(site, "group")


def zone_limits(zone: Zone, site: dict, density_cfg: dict) -> dict | None:
    """A counting area's limit: {'max': N} (set on the Settings page, or the default), or the older
    {'medium': a, 'high': b} from thresholds.yaml `density.limits` (the MOT17 test scenario), or None."""
    if zone.max_people:
        return {"max": zone.max_people}
    older = (density_cfg.get("limits") or {}).get(zone.name)
    if older:
        return older
    default = default_limit(site, "area")
    return {"max": default} if default else None


def main_camera(site: dict) -> str | None:
    """The main camera (big in Spotlight, first in lists): cameras.yaml `main`, if it still exists."""
    main = site.get("main")
    return main if main in (site.get("cameras") or {}) else None


def group_main(site: dict, group: str | None, members: list[str]) -> str | None:
    """The main camera of a group view (big in Spotlight): the one chosen for the group on the
    Settings page (cameras.yaml `groups.<name>.main`), else the overall main camera if it is in the
    group, else the group's first camera. `group` None = all cameras."""
    own = ((site.get("groups") or {}).get(group) or {}).get("main") if group else None
    if own in members:
        return own
    overall = main_camera(site)
    return overall if overall in members else (sorted(members)[0] if members else None)
