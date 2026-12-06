"""Zone polygons from config/zones.yaml (image pixels), shared by density and hazard.

Usage: python -m src.features.zones      # draws every zone on its camera's first frame
                                          # -> data/output/zones_<camera>.jpg (check before use)
"""
from dataclasses import dataclass

import cv2
import numpy as np

from src import config

TYPES = ("density", "hazard", "staff_entrance", "restricted")
COLORS = {"density": (0, 200, 255), "hazard": (0, 0, 255), "staff_entrance": (255, 150, 0),
          "restricted": (59, 212, 255)}   # BGR


@dataclass(frozen=True)
class Zone:
    name: str             # <camera>_<type>_<n>, e.g. cam02_density_1
    camera_id: str
    kind: str             # density | hazard | staff_entrance
    points: np.ndarray    # polygon corners (N, 2) float32, pixels
    label: str = ""       # what the area is, for people
    max_people: int | None = None   # density: no more than this many people (Settings page)
    reference_size: tuple[int, int] | None = None
    restriction: object | None = None   # validated RestrictedZone, only for restricted zones

    def scaled_points(self, width: int, height: int) -> np.ndarray:
        if self.reference_size is None:
            return self.points.copy()
        return self.points * np.asarray((width / self.reference_size[0], height / self.reference_size[1]), np.float32)

    def contains(self, x: float, y: float) -> bool:
        """Is the point inside the polygon (or on its border)?"""
        return cv2.pointPolygonTest(self.points, (float(x), float(y)), False) >= 0


def parse_name(name: str) -> tuple[str, str]:
    """'cam02_density_1' -> ('cam02', 'density')."""
    parts = name.split("_")
    kind = "_".join(parts[1:-1])
    if len(parts) < 3 or kind not in TYPES or not parts[-1].isdigit():
        raise ValueError(f"zone name must be <camera>_<type>_<n> with type in {TYPES}: {name!r}")
    return parts[0], kind


def load_zones(kind: str) -> dict[str, list[Zone]]:
    """Zones of one type, grouped by camera."""
    out: dict[str, list[Zone]] = {}
    for name, z in (config.load("zones").get("zones") or {}).items():
        camera_id, zone_kind = parse_name(name)
        if zone_kind == kind:
            if kind == "restricted":
                from src.features.restricted import parse_restricted_zone
                rule = parse_restricted_zone(name, z)
                out.setdefault(camera_id, []).append(Zone(name, camera_id, kind,
                    np.asarray(rule.points, np.float32), rule.label, reference_size=rule.reference_size,
                    restriction=rule))
                continue
            points = np.array(z["points"], np.float32).reshape(-1, 2)
            if len(points) < 3:
                raise ValueError(f"zone {name} needs at least 3 points")
            out.setdefault(camera_id, []).append(Zone(name, camera_id, kind, points, z.get("label", ""),
                                                    z.get("max_people") or None))
    return out


def draw_zones(image: np.ndarray, zones: list[Zone], names: bool = True) -> np.ndarray:
    """The image with each zone's outline, a light fill and (optionally) its name."""
    fill = image.copy()
    for z in zones:
        cv2.fillPoly(fill, [z.points.astype(np.int32)], COLORS[z.kind])
    out = cv2.addWeighted(fill, 0.25, image, 0.75, 0)
    for z in zones:
        pts = z.points.astype(np.int32)
        cv2.polylines(out, [pts], True, COLORS[z.kind], 4)
        if names:
            x, y = pts.min(axis=0)
            cv2.putText(out, f"{z.name}: {z.label}", (int(x) + 10, int(y) + 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (255, 255, 255), 3)
    return out


def main() -> None:
    from src.pipeline.video_source import open_source   # only this picture tool reads video

    cams = config.load("cameras").get("cameras", {})
    out_dir = config.project_path(config.load("thresholds")["pipeline"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    by_camera: dict[str, list[Zone]] = {}
    for kind in TYPES:
        for camera_id, zs in load_zones(kind).items():
            by_camera.setdefault(camera_id, []).extend(zs)
    for camera_id, zs in sorted(by_camera.items()):
        if camera_id not in cams:
            print(f"{camera_id}: not in cameras.yaml, skipped")
            continue
        image = open_source(str(config.project_path(cams[camera_id]["source"]))).frame_at(0)
        path = out_dir / f"zones_{camera_id}.jpg"
        cv2.imwrite(str(path), draw_zones(image, zs))
        print(f"{camera_id}: {', '.join(z.name for z in zs)} -> {path}")


if __name__ == "__main__":
    main()
