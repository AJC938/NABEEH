"""Small offline actual-model pose/display check; never opens cameras or a catalogue."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify():
    import torch
    from src import config
    from src.live.model_lock import GPU_EXECUTION_LOCK
    from src.live.tracking import LiveTrackingWorker, _LocalYoloTracker
    from src.live.visible_pose import VisiblePose
    import threading

    torch.set_num_threads(min(4, torch.get_num_threads()))
    settings = config.load("live_identity")
    sentry = Path(settings["sentry_root"])
    manifest_path = sentry / "results/hikvision/latest_handoff_fixture.json"
    manifest = json.loads(manifest_path.read_text())
    sources, frames = {}, {}
    for camera, segment in (("A", "A3_black"), ("B", "B3_green")):
        track = next(item for item in manifest["tracks"] if item["key"] == segment)
        source_path = sentry / track["source_video"]
        capture = cv2.VideoCapture(str(source_path))
        frames[camera], sources[camera] = [], []
        try:
            for sample in track["samples"][:3]:
                capture.set(cv2.CAP_PROP_POS_FRAMES, sample["frame"])
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError("Saved fixture frame could not be read")
                image.setflags(write=False)
                frames[camera].append(image)
                sources[camera].append({"path": str(source_path), "frame": sample["frame"],
                    "sha256": hashlib.sha256(image.tobytes()).hexdigest()})
        finally:
            capture.release()

    class Identity:
        def submit(self, camera, frame, detections):
            return {d.track_id: {"global_id": "P001" if camera == "A" else "P002",
                                 "state": "MATCHED", "segment": str(d.track_id)} for d in detections}
        def reset(self): pass
        def stop(self, timeout=0): return True

    pose_calls = []
    class MeasuredPose(VisiblePose):
        def predict(self, image, detections):
            assert GPU_EXECUTION_LOCK._owner == threading.get_ident()
            started = time.monotonic()
            output = super().predict(image, detections)
            pose_calls.append({"seconds": time.monotonic() - started, "matches": len(output),
                               "device": self.device})
            return output

    latest = {camera: None for camera in frames}
    sequences = {camera: 0 for camera in frames}
    worker = LiveTrackingWorker({camera: lambda camera=camera: latest[camera] for camera in frames},
        tracker_factory=lambda _: _LocalYoloTracker(), identity_factory=Identity,
        pose_factory=MeasuredPose, annotate=False, max_frame_age_s=10., fall_settings={"enabled": False})
    records, alignment, immutability = [], [], []

    def step(camera, index, enabled, measured):
        sequences[camera] += 1
        image = frames[camera][index % len(frames[camera])]
        snapshot = SimpleNamespace(image=image, sequence=sequences[camera], captured_at=time.monotonic(),
                                   connection_id=1, generation="offline-fixture")
        latest[camera] = snapshot
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            result = worker.result(camera)
            if result is not None and result.sequence == snapshot.sequence:
                break
            if worker.error(camera):
                raise RuntimeError("Actual tracker fixture failed")
            time.sleep(.002)
        else:
            raise TimeoutError("Actual model fixture timed out")
        alignment.append(result.source_image is image and result.captured_at == snapshot.captured_at
                         and result.generation == snapshot.generation)
        values = [row["keypoints"] for row in result.rows if "keypoints" in row]
        immutability.extend(isinstance(points, tuple) and len(points) == 17
                            and all(isinstance(point, tuple) and len(point) == 3 for point in points)
                            for points in values)
        if not enabled:
            assert not values
        if measured:
            records.append({"camera": camera, "pose": enabled, "seconds": time.monotonic()-snapshot.captured_at,
                "people": len(result.rows), "skeletons": len(values),
                "pose_seconds": result.timings.get("pose_seconds", 0.)})
        assert all(row["global_id"] == ("P001" if camera == "A" else "P002") for row in result.rows)

    started = time.monotonic()
    try:
        worker.set_enabled(True)
        for enabled in (False, True):
            for camera in frames:
                worker.set_pose(camera, enabled)
            for index in range(2):
                for camera in frames:
                    step(camera, index, enabled, False)
        # Small ABBA comparison, after both actual models have warmed up.
        for enabled in (False, True, True, False):
            for camera in frames:
                worker.set_pose(camera, enabled)
            for index in range(3):
                for camera in frames:
                    step(camera, index, enabled, True)
    finally:
        stopped = worker.stop(timeout=5.)
    medians = {str(enabled): statistics.median(r["seconds"] for r in records if r["pose"] == enabled)
               for enabled in (False, True)}
    checks = {"actual_pose_executed": bool(pose_calls), "exact_source_alignment": all(alignment),
              "immutable_17x3_keypoints": bool(immutability) and all(immutability),
              "matched_skeleton_in_both_fixture_views": all(any(r["camera"] == camera and r["skeletons"]
                  for r in records if r["pose"]) for camera in frames), "worker_stopped": stopped}
    return {"passed": all(checks.values()), "checks": checks, "sources": sources,
            "source_manifest": str(manifest_path), "pose_imgsz": 640,
            "elapsed_seconds": time.monotonic()-started, "actual_pose_calls": len(pose_calls),
            "pose_devices": sorted({item["device"] for item in pose_calls}),
            "warm_frame_seconds_median": {"off": medians["False"], "on": medians["True"],
                                          "added": medians["True"]-medians["False"]},
            "warm_pose_seconds_median": statistics.median(r["pose_seconds"] for r in records if r["pose"]),
            "records": records,
            "limits": "Saved annotated footage, sequential fixture updates, actual YOLO/pose, synthetic identity labels. "
                      "No camera login, identity model, production catalogue, recording or physical accuracy measurement."}


if __name__ == "__main__":
    report = verify()
    path = ROOT / "data/output/pose_display_model_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "checks", "actual_pose_calls", "pose_devices",
         "warm_frame_seconds_median", "warm_pose_seconds_median", "elapsed_seconds")}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
