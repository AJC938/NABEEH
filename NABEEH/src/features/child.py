"""Child vs. adult from box height (body size only: no face, no identity).

A person's box height is compared with the height an adult would have at the same place in the
image: ref_height = a * foot_y + b, fitted per camera from a few labelled adults (people further
away stand higher in the image and look smaller). ratio = box height / ref_height, the median over
the person's usable boxes so far (boxes cut off by the top / bottom image border are not used).
child_score goes from 0 (ratio >= adult_ratio) to 1 (ratio <= child_ratio); is_child = score >= 0.5.
A soft score for the operator, not a decision. Known limits: sitting or crouching adults and adults
hidden behind something look short (false alarms); a tall child looks like an adult.

Usage: python -m src.features.child --calibrate    # fit ref_height per camera from the labelled
                                                    # adults -> config/height_reference.yaml
The scores are computed by the replay runner (feature "child") and stored in tracks.child_score /
tracks.is_child after the replay.
"""
import argparse
import math
import sqlite3
from collections import defaultdict
from typing import Protocol

import numpy as np
import yaml

from src import config
from src.alerts.alerts import AlertManager
from src.features.view import Box, CameraClock, View

Reference = tuple[float, float]   # (a, b): ref_height = a * foot_y + b


class ChildSource(Protocol):
    """Who is a child: ChildScorer here; the evals plug in the hand labels instead."""

    def update(self, view: View) -> None: ...

    def score(self, cam: str, person_id: int) -> float | None: ...


def load_references() -> dict[str, Reference]:
    """Per-camera reference line from config (empty if not calibrated yet)."""
    path = config.project_path(config.load("thresholds")["child"]["reference_file"])
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        refs = yaml.safe_load(f) or {}
    return {cam: (r["a"], r["b"]) for cam, r in refs.items()}


def child_score(ratio: float, cfg: dict) -> float:
    """0 = adult height, 1 = clearly child height, linear in between."""
    s = (cfg["adult_ratio"] - ratio) / (cfg["adult_ratio"] - cfg["child_ratio"])
    return min(max(s, 0.0), 1.0)


def usable(y1: float, y2: float, height: int | None, border_px: float) -> bool:
    """Not cut off by the top or bottom image border (height None = image size unknown)."""
    return y1 > border_px and (height is None or y2 < height - border_px)


class ChildScorer:
    """Child scores of the people seen so far, updated step by step from the View."""

    def __init__(self, cfg: dict, references: dict[str, Reference]):
        self.cfg = cfg
        self.refs = references
        self.ratios: dict[tuple[str, int], list[float]] = defaultdict(list)   # (camera, person) -> ratios
        self.last: dict[str, float] = {}        # camera -> time of the previous update

    def update(self, view: View) -> None:
        """Take in the person boxes seen since the previous update."""
        for cam in view.cameras:
            if cam not in self.refs:
                continue
            clock = view.clock(cam)
            for b in view.boxes(cam, self.last.get(cam, -math.inf)):
                r = self.ratio(b, cam, clock)
                if r is not None:
                    self.ratios[(cam, b.person_id)].append(r)
            self.last[cam] = view.now

    def ratio(self, b: Box, cam: str, clock: CameraClock) -> float | None:
        """Box height / adult height at its foot point (None if the box can't be judged)."""
        a, c = self.refs[cam]
        ref = a * b.y2 + c
        if ref < self.cfg["min_ref_px"] or not usable(b.y1, b.y2, clock.height, self.cfg["border_px"]):
            return None
        return b.height / ref

    def median_ratio(self, cam: str, person_id: int) -> float | None:
        """None until the person has `min_boxes` usable boxes."""
        rs = self.ratios.get((cam, person_id), [])
        return float(np.median(rs)) if len(rs) >= self.cfg["min_boxes"] else None

    def score(self, cam: str, person_id: int) -> float | None:
        r = self.median_ratio(cam, person_id)
        return None if r is None else child_score(r, self.cfg)


class ChildAdult:
    """Replay feature: keeps every person's child score up to date; no alerts of its own
    (hazard zone and unaccompanied child build on it). Stores the scores after the replay."""
    name = "child"

    def __init__(self, alerts: AlertManager):
        self.scorer = ChildScorer(config.load("thresholds")["child"], load_references())

    def update(self, now: float, view: View) -> None:
        self.scorer.update(view)

    def finish(self, con: sqlite3.Connection) -> None:
        """Write each person's final score to all of their tracks (NULL = not enough usable boxes)."""
        cams = list(self.scorer.last)
        for cam in cams:
            con.execute("UPDATE tracks SET child_score = NULL, is_child = NULL WHERE camera_id = ?", (cam,))
        n_child = 0
        for (cam, pid) in self.scorer.ratios:
            s = self.scorer.score(cam, pid)
            if s is not None:
                n_child += s >= 0.5
                con.execute("""UPDATE tracks SET child_score = ?, is_child = ?
                               WHERE camera_id = ? AND COALESCE(stitched_id, track_id) = ?""",
                            (round(s, 3), int(s >= 0.5), cam, pid))
        con.commit()
        print(f"child: scored people on {', '.join(cams) or 'no camera (run --calibrate)'}; "
              f"{n_child} flagged as child")


def calibrate() -> None:
    """Fit ref_height = a * foot_y + b per camera from the labelled adults' ground-truth boxes."""
    from src.pipeline.video_source import open_source   # only for the image height

    cfg = config.load("thresholds")["child"]
    cams = config.load("cameras").get("cameras", {})
    with open(config.project_path(cfg["labels"]), encoding="utf-8") as f:
        labels = yaml.safe_load(f)
    out = {}
    for cam, lab in labels.items():
        if cam not in cams or not cams[cam].get("gt") or not lab.get("calibration"):
            print(f"{cam}: no ground truth or calibration adults, skipped")
            continue
        height = open_source(str(config.project_path(cams[cam]["source"]))).height
        gt = np.loadtxt(config.project_path(cams[cam]["gt"]), delimiter=",")   # frame,id,x,y,w,h,flag,class,vis
        rows = gt[np.isin(gt[:, 1], lab["calibration"]) & (gt[:, 8] >= cfg["calibration_min_visibility"])]
        foot, h = rows[:, 3] + rows[:, 5], rows[:, 5]
        keep = (rows[:, 3] > cfg["border_px"]) & (foot < height - cfg["border_px"])   # same rule as usable()
        foot, h = foot[keep], h[keep]
        a, b = np.polyfit(foot, h, 1)
        err = np.median(np.abs(h / (a * foot + b) - 1))
        out[cam] = {"a": round(float(a), 4), "b": round(float(b), 2), "adults": len(lab["calibration"]),
                    "boxes": int(len(h)), "foot_y_range": [int(foot.min()), int(foot.max())],
                    "median_error": round(float(err), 3)}
        print(f"{cam}: ref_height = {a:.3f} * foot_y + {b:.1f}  ({len(lab['calibration'])} adults, "
              f"{len(h)} boxes, foot y {int(foot.min())}-{int(foot.max())}, median error {err:.1%})")
    path = config.project_path(cfg["reference_file"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Reference adult height per camera: ref_height = a * foot_y + b (pixels).\n"
                "# Written by: python -m src.features.child --calibrate (from the calibration adults in\n"
                f"# {cfg['labels']}). median_error: typical deviation of an adult box from the line.\n")
        yaml.safe_dump(out, f, sort_keys=True)
    print(f"saved: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="fit the reference height per camera")
    if ap.parse_args().calibrate:
        calibrate()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
