"""Offline real-model fall/alert verification; never opens a camera or production DB."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify():
    import torch
    from src import config
    from src.live.tracking import LiveTrackingWorker, _LocalYoloTracker
    from src.live.visible_pose import VisiblePose
    from src.live.fall_detection import FallDetector
    from src.dashboard.sentry_live import wall_time_rows, LiveSample
    from src.dashboard.live_picture import render
    from src.dashboard.alert_picture import snapshot_jpeg
    from src.features.fall_alerts import FallAlerts
    from src.pipeline import db
    from src.pipeline.alert_evidence import AlertEvidence, read_snapshot
    from src.pipeline.live_archive import normalized_rows

    torch.set_num_threads(min(4, torch.get_num_threads()))
    source = Path(config.load("live_identity")["sentry_root"]) / "videos/Falling_person.mp4"
    settings = dict(config.load("thresholds")["fall"])
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.set(cv2.CAP_PROP_POS_MSEC, 2000.)
    ok, standing = capture.read()
    if not ok or fps <= 0:
        raise RuntimeError("The bundled fall fixture could not be decoded")
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    standing.setflags(write=False)
    virtual = [1000.]
    inputs = {"A": None, "B": None}
    pose_calls, last_points = [], [{}]

    class Pose(VisiblePose):
        def predict(self, image, detections):
            start = time.monotonic()
            result = super().predict(image, detections)
            pose_calls.append(time.monotonic() - start)
            last_points[0] = result
            return result

    class Identity:
        def submit(self, camera, frame, detections): return {}
        def reset(self): pass
        def stop(self, timeout=0): return True

    worker = LiveTrackingWorker({cam: lambda cam=cam: inputs[cam] for cam in inputs},
        tracker_factory=lambda _: _LocalYoloTracker(), identity_factory=Identity,
        clock=lambda: virtual[0], pose_factory=Pose, fall_settings=settings, annotate=False)
    records, features, aligned, hidden, durations = [], [], [], [], []
    preview, screenshot = ROOT / "data/output/fall_fixture_live.jpg", ROOT / "data/output/fall_fixture_alert.jpg"
    offset = 1_700_000_000. - 1000.
    stopped = False
    preview_saved = False
    with tempfile.TemporaryDirectory(prefix="sentry-fall-check-") as temporary:
        con = db.connect(Path(temporary) / "events.sqlite3")
        db.prepare(con)
        evidence = AlertEvidence(con)
        alerts = FallAlerts(con, settings, on_raised=evidence.capture)
        try:
            worker.set_enabled(True)
            frame_index = -1
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                frame_index += 1
                if frame_index % 2:
                    continue
                image.setflags(write=False)
                virtual[0] = 1000. + frame_index / fps
                for camera, pixels in (("A", image), ("B", standing)):
                    shot = SimpleNamespace(image=pixels, sequence=frame_index + 1,
                        captured_at=virtual[0], generation="fall-fixture", connection_id=1)
                    inputs[camera] = shot
                    started = time.monotonic()
                    while time.monotonic() - started < 15:
                        result = worker.result(camera)
                        if result is not None and result.sequence == shot.sequence:
                            break
                        if worker.error(camera):
                            raise RuntimeError("The real-model fixture tracker failed")
                        time.sleep(.002)
                    else:
                        raise TimeoutError("The real-model fixture did not advance")
                    durations.append(time.monotonic() - started)
                    aligned.append(result.source_image is pixels and result.captured_at == virtual[0])
                    hidden.append(not any("keypoints" in row for row in result.rows))
                    state, _ = worker.fall_health(camera)
                    if state == "unavailable":
                        raise RuntimeError("The fall monitor reported unavailable")
                    if camera == "A":
                        features.append({"timestamp": virtual[0], "sequence": shot.sequence,
                            "rows": tuple(dict(row, keypoints=last_points[0].get(row["track_id"]))
                                          for row in result.rows), "size": (pixels.shape[1], pixels.shape[0])})
                    utc = virtual[0] + offset
                    session = "fall-fixture:1"
                    rows = wall_time_rows(result.rows, offset)
                    packed = normalized_rows(rows, session)
                    evidence.observe(camera, session, shot.sequence, utc, pixels, packed)
                    alerts.observe(camera, session, shot.sequence, utc, packed, now=utc)
                    con.commit()
                    falls = [row for row in rows if (row.get("fall") or {}).get("state") == "confirmed"]
                    records.append({"camera": camera, "source_time": round(frame_index / fps, 4),
                        "tracks": len(rows), "falls": len(falls),
                        "fall_states": [(row.get("fall") or {}).get("state") for row in rows]})
                    if falls and not preview_saved:
                        sample = LiveSample(camera, session, shot.sequence, utc, virtual[0], pixels, rows)
                        scene = SimpleNamespace(follow=None, zones={}, show_pose=False)
                        drawn = render(sample, camera, "tracking", scene, 768, check_alerts=False)[0]
                        cv2.imwrite(str(preview), drawn)
                        preview_saved = True
            events = con.execute("SELECT alert_id,camera_id,feature,details FROM alerts").fetchall()
            snapshots = [read_snapshot(con, row[0]) for row in events]
            if snapshots:
                jpeg = snapshot_jpeg(snapshots[0])
                if jpeg:
                    screenshot.write_bytes(jpeg)
            # Re-play real model features starting with an already lying person.
            # Sustained posture may raise Person down, never an invented rapid fall.
            negative = FallDetector(settings, clock=lambda: virtual[0])
            lying_events, down_observations = 0, 0
            down_alerts = FallAlerts(con, settings, on_raised=evidence.capture)
            lying_capture = cv2.VideoCapture(str(source))
            for item in features:
                if item["timestamp"] < 1008.:
                    continue
                virtual[0] = item["timestamp"]
                rows = tuple({k: v for k, v in row.items() if k != "fall"} for row in item["rows"])
                result = negative.update("A", "lying-only", item["sequence"], virtual[0], rows, item["size"])
                confirmed_rows = [row for row in result if (row.get("fall") or {}).get("state") == "confirmed"]
                lying_events += sum(row["fall"].get("kind", "fall") == "fall" for row in confirmed_rows)
                down_observations += sum(row["fall"].get("kind") == "person_down" for row in confirmed_rows)
                lying_capture.set(cv2.CAP_PROP_POS_FRAMES, item["sequence"] - 1)
                ok, pixels = lying_capture.read()
                if not ok:
                    raise RuntimeError("The exact Person down evidence frame could not be decoded")
                utc = virtual[0] + offset
                packed = normalized_rows(wall_time_rows(result, offset), "lying-only")
                evidence.observe("lying", "lying-only", item["sequence"], utc, pixels, packed)
                down_alerts.observe("lying", "lying-only", item["sequence"], utc, packed, now=utc)
                con.commit()
            lying_capture.release()
            down_events = con.execute("SELECT alert_id,feature,details FROM alerts WHERE camera_id='lying'").fetchall()
            if down_events:
                down_snapshot = read_snapshot(con, down_events[0][0])
                down_jpeg = snapshot_jpeg(down_snapshot) if down_snapshot else None
                if down_jpeg:
                    (ROOT / "data/output/person_down_fixture_alert.jpg").write_bytes(down_jpeg)
            else:
                down_snapshot = None
            checks = {"exact_pixels_and_time": bool(aligned) and all(aligned),
                "fall_pose_runs_while_skeleton_hidden": bool(pose_calls) and all(hidden),
                "one_fall_alert_for_observed_transition": len(events) == 1 and events[0][1:3] == ("A", "fall"),
                "standing_camera_no_falls": all(not row["falls"] for row in records if row["camera"] == "B"),
                "first_seen_lying_is_person_down_not_rapid_fall": lying_events == 0 and down_observations > 0,
                "one_person_down_alert_with_screenshot": len(down_events) == 1 and down_events[0][1] == "person_down"
                                                        and down_snapshot is not None,
                "event_screenshot_saved_without_video_recording": bool(snapshots) and all(snapshots),
                "no_global_id_invented": all(json.loads(row[3]).get("global_id") is None for row in events)}
            event_details = [dict(alert_id=row[0], camera=row[1], details=json.loads(row[3])) for row in events]
            down_event_details = [dict(alert_id=row[0], feature=row[1], details=json.loads(row[2])) for row in down_events]
            (ROOT / "data/output/fall_model_evidence.json").write_text(json.dumps(features) + "\n")
        finally:
            stopped = worker.stop(timeout=5.)
            con.close()
            capture.release()
    checks["worker_stopped"] = stopped
    return {"passed": all(checks.values()), "checks": checks, "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "source_fps": fps,
        "actual_pose_calls": len(pose_calls), "warm_pose_median_seconds": statistics.median(pose_calls[4:]),
        "warm_update_median_seconds": statistics.median(durations[4:]), "events": event_details,
        "person_down_events": down_event_details, "samples": records, "settings": settings,
        "limits": "One prerecorded stock fall clip plus its standing image; synthetic camera/session/time, "
                  "actual YOLO/pose/tracking, no ReID model or production database, no live camera or crowd accuracy claim."}


if __name__ == "__main__":
    report = verify()
    path = ROOT / "data/output/fall_pipeline_verification.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("passed", "checks", "actual_pose_calls",
                     "warm_pose_median_seconds", "warm_update_median_seconds", "events")}, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
