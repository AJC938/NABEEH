"""Replay reviewed Hikvision appearances through the track-number service offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config
from src.live.identity_store import IdentityStore
from src.live.reid_models import DIFFER_SHA256, LiveReIDModels
from src.live.track_service import TrackCatalogue, TrackIdentityService


CAMERAS = ("CAM_A", "CAM_B")
GREEN_VISITS = ("A1_green", "B3_green", "A7_green", "B1_black")
BLACK_VISITS = ("A3_black", "B7_black", "A6_black", "B3_green")
SEQUENCES = (
    ("green_first_three_only", GREEN_VISITS, False),
    ("green_chronological_retry", GREEN_VISITS, True),
    ("black_chronological_retry", BLACK_VISITS, True),
)


def fresh_vectors(settings, sentry, tracks, reference):
    """Include preprocessing and normalization in each three-crop CPU timing."""
    models = LiveReIDModels({**settings, "sentry_root": str(sentry), "differ_device": "cpu"})
    load_start = time.perf_counter()
    models.prepare_differ()
    load_seconds = time.perf_counter() - load_start
    vectors, timings, single, agreement = {}, [], [], []
    for key in reference:
        track = tracks[key]
        crops = []
        video = cv2.VideoCapture(str(sentry / track["source_video"]))
        try:
            for sample in track["samples"][:5]:
                video.set(cv2.CAP_PROP_POS_FRAMES, sample["frame"])
                read, frame = video.read()
                if not read:
                    raise RuntimeError(f"Could not read {key} frame {sample['frame']}")
                x1, y1, x2, y2 = sample["bbox"]
                crops.append(frame[max(0, y1):y2, max(0, x1):x2].copy())
        finally:
            video.release()
        if not timings:
            models.differ(crops[:3])
        start = time.perf_counter()
        parts = [models.differ(crops[:3])]
        timings.append(time.perf_counter() - start)
        for crop in crops[3:]:
            start = time.perf_counter()
            parts.append(models.differ([crop]))
            single.append(time.perf_counter() - start)
        vectors[key] = np.concatenate(parts)
        agreement.extend(np.sum(reference[key] * vectors[key], axis=1).tolist())
    return vectors, {
        "device": "cpu", "crop_count_per_batch": 3, "model_load_seconds": round(load_seconds, 3),
        "warm_batch_seconds": [round(t, 3) for t in timings],
        "warm_median_seconds": round(statistics.median(timings), 3),
        "warm_incremental_median_seconds": round(statistics.median(single), 3),
        "minimum_cosine_to_recorded_features": round(min(agreement), 6),
    }


class FixtureEncoder:
    """Replay three views 0.3 seconds apart with 0.5 seconds of encoder work."""

    def __init__(self, vectors, clock, retry, batch_seconds, single_seconds):
        self.vectors = vectors
        self.clock = clock
        self.retry = retry
        self.batch_seconds = batch_seconds
        self.single_seconds = single_seconds
        self.encoder_free = 0.
        self.observations = {}
        self.pending = []

    def submit(self, camera, frame, detections, labels):
        for raw_id, label in labels.items():
            visit = frame.visit
            if visit is None or raw_id != frame.raw_id:
                continue
            segment = label["segment"]
            times = self.observations.setdefault(segment, [])
            features = self.vectors[visit]
            limit = len(features) if self.retry and label["global_id"] is None else 3
            if len(times) >= limit or (times and frame.captured_at + 1e-6 < times[-1] + .3):
                continue
            if frame.captured_at < self.encoder_free:
                continue
            times.append(frame.captured_at)
            if len(times) >= 3:
                duration = self.batch_seconds if len(times) == 3 else self.single_seconds
                self.encoder_free = times[-1] + duration
                packet = (camera, segment, times[-1], features[:len(times)], times[0])
                self.pending.append((self.encoder_free, packet))

    def drain(self):
        now = self.clock()
        completed = [item for ready, item in self.pending if ready <= now]
        self.pending = [(ready, item) for ready, item in self.pending if ready > now]
        return completed

    def stop(self, timeout=None):
        return True


def replay(settings, tracks, vectors, visits, database, retry, batch_seconds, single_seconds):
    now = [100.0]
    window = float(settings["recovery_seconds"])
    def fixture_time():
        return now[0]
    store = IdentityStore(database, LiveReIDModels.embedding_namespace)
    catalogue = TrackCatalogue(store, "grace", lambda _: None, wall_clock=fixture_time)
    encoder = FixtureEncoder(vectors, fixture_time, retry, batch_seconds, single_seconds)
    trace = []
    raw_counter = 0
    try:
        service = TrackIdentityService(catalogue, CAMERAS, clock=fixture_time,
                                      settings=settings, encoder=encoder)
        try:
            def visit(key, duration, *, provide_vectors=True, evidence_delay=0.):
                nonlocal raw_counter
                raw_counter += 1
                camera = tracks[key]["physical_camera"]
                detection = SimpleNamespace(track_id=raw_counter, cls="person",
                                            box=tracks[key]["samples"][0]["bbox"], conf=.95)
                first, first_at, basis, stable = None, None, None, True
                for tick in range(round(duration * 10)):
                    now[0] = round(now[0] + .1, 3)
                    for cam in CAMERAS:
                        occupied = cam == camera
                        frame = SimpleNamespace(generation=1, connection_id=1,
                                                captured_at=now[0], image=None, raw_id=raw_counter,
                                                visit=(key if occupied and provide_vectors
                                                       and tick / 10 >= evidence_delay else None))
                        labels = service.submit(cam, frame, [detection] if occupied else [])
                        label = labels.get(raw_counter, {}) if occupied else {}
                        gid = label.get("global_id")
                        if gid is not None and first is None:
                            first, first_at, basis = gid, tick / 10, label.get("recovery_basis")
                        if first is not None and occupied:
                            stable = stable and gid == first
                trace.append({"fixture": key, "camera": camera, "p_number": first,
                              "first_label_after_simulated_seconds": first_at,
                              "recovery_basis": basis, "stable": stable,
                              "appearance_available": provide_vectors})
                return first

            # A previously unseen person first holds the assigned fallback,
            # then supplies the real reference crops for subsequent handoffs.
            initial = visit(visits[0], window + 4, evidence_delay=window)
            outbound, returned, different = [visit(key, window + 2) for key in visits[1:]]
            unavailable = visit(visits[0], window + 2, provide_vectors=False)
            catalogue.maintain()
            checks = {
                "initial_number": initial is not None,
                "same_person_A_to_B": initial is not None and outbound == initial,
                "same_person_B_to_A": initial is not None and returned == initial,
                "both_handoffs_used_differ_before_deadline": all(
                    row["recovery_basis"] == "differ" and row["first_label_after_simulated_seconds"] < window
                    for row in trace[1:3]),
                "different_person_gets_distinct_number": (
                    different is not None and different not in (initial, outbound, returned)),
                "unavailable_appearance_times_out_to_new_number": (
                    unavailable is not None and unavailable not in (initial, outbound, returned, different)
                    and window <= trace[-1]["first_label_after_simulated_seconds"] <= window + .1),
                "all_labels_stable_once_assigned": all(step["stable"] for step in trace),
            }
        finally:
            service.stop()
    finally:
        catalogue.close()
    return {"checks": checks, "visits": trace}


def verify(encode):
    settings = config.load("live_identity")
    sentry = config.project_path(settings["sentry_root"])
    manifest = sentry / "results/hikvision/latest_handoff_fixture.json"
    metadata = json.loads(manifest.read_text())
    if metadata["differ_checkpoint_sha256"] != DIFFER_SHA256:
        raise ValueError("Fixture checkpoint differs from the configured identity model.")
    tracks = {track["key"]: track for track in metadata["tracks"]}
    with np.load(manifest.with_suffix(".npz"), allow_pickle=False) as data:
        vectors = {}
        for _, visits, _ in SEQUENCES:
            persons = [tracks[key]["manually_reviewed_person_group"] for key in visits]
            cameras = [tracks[key]["physical_camera"] for key in visits]
            if persons[:3] != [persons[0]] * 3 or persons[3] == persons[0] or cameras != list(CAMERAS) * 2:
                raise ValueError("Reviewed people or cameras differ from replay expectations.")
            for key in visits:
                vectors[key] = data[key + "_differ"][:5]
    benchmark = None
    if encode:
        vectors, benchmark = fresh_vectors(settings, sentry, tracks, vectors)
    batch_seconds = benchmark["warm_median_seconds"] if benchmark else .50
    single_seconds = benchmark["warm_incremental_median_seconds"] if benchmark else .20
    with tempfile.TemporaryDirectory(prefix="nabeeh-handoff-") as directory:
        runs = {name: replay(settings, tracks, vectors, visits, Path(directory) / (name + ".sqlite3"),
                             retry, batch_seconds, single_seconds)
                for name, visits, retry in SEQUENCES}
    clean = all(all(runs[name]["checks"].values()) for name, _, retry in SEQUENCES if retry)
    challenge = runs["green_first_three_only"]["checks"]
    return {
        "passed": clean and challenge["different_person_gets_distinct_number"]
                  and challenge["unavailable_appearance_times_out_to_new_number"],
        "runs": runs, "encoder": benchmark, "matcher": settings.get("handoff_matcher"),
        "recovery_seconds": settings["recovery_seconds"],
        "source": metadata["source_session"], "namespace": LiveReIDModels.embedding_namespace,
        "scope": "Two visually reviewed people in annotated camera recordings. "
                 "Simulated visits, tracker boxes and packet delivery; isolated temporary catalogue. "
                 "The replay bypasses live detection, pose quality and queueing. "
                 "Encoder timings apply to the saved crops only. The first three green-person "
                 "observations include a weak crop and can miss real same-person handoffs.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--encode", action="store_true", help="Re-encode reviewed crops with local CPU DIFFER.")
    cli.add_argument("--output", type=Path, help="Save the JSON verification results.")
    args = cli.parse_args()
    report = verify(args.encode)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
    raise SystemExit(0 if report["passed"] else 1)
