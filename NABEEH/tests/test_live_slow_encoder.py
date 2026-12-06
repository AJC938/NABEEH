"""A backlog must not make first-ID cohorts larger or reset their capture time."""
from collections import Counter
import time
from types import SimpleNamespace

import numpy as np

from src.live.identity_service import GlobalIdentityService


def vectors(codes, width):
    result = np.zeros((len(codes), width), np.float32)
    result[np.arange(len(codes)), codes] = 1
    return result


class TimedModels:
    embedding_namespace = "test:timed-differ"

    def __init__(self, per_crop, first_delay=0., contradictory=False):
        self.per_crop = per_crop
        self.first_delay = first_delay
        self.contradictory = contradictory
        self.batches = []

    def clean_crops(self, image, detections):
        return {p.track_id: SimpleNamespace(image=np.array([p.track_id]), bbox=p.box)
                for p in detections}

    def osnet(self, crops):
        return vectors([int(c[0]) for c in crops], 512)

    def differ(self, crops):
        codes = [int(c[0]) for c in crops]
        self.batches.append(Counter(codes))
        time.sleep(self.per_crop * len(codes) + (self.first_delay if len(self.batches) == 1 else 0))
        if self.contradictory and len(self.batches) == 1:
            return vectors(list(range(len(crops))), 1024)
        return vectors(codes, 1024)


def service(tmp_path, models, ttl=.6, ids=("A", "B"), window=0, coordinator=None):
    settings = {"store_path": str(tmp_path / "id.db"), "parallel_differ": True,
                "submit_interval_seconds": .01, "sample_interval_seconds": .02,
                "validation_ttl_seconds": ttl, "minimum_observations": 3,
                "maximum_observations": 5, "refresh_seconds": .1, "continuous_evidence_window_seconds": window}
    extra = {"coordinator_factory": coordinator} if coordinator else {}
    return GlobalIdentityService(ids, settings, models_factory=lambda _: models, **extra)


def submit_until(app, scenes, predicate, timeout):
    deadline = time.monotonic() + timeout
    labels = {}
    while time.monotonic() < deadline:
        now = time.monotonic()
        frame = SimpleNamespace(image=np.zeros((120, 420, 3), np.uint8), captured_at=now,
                                connection_id=1, generation="test")
        for cam, ids in scenes.items():
            people = [SimpleNamespace(track_id=value, cls="person", box=(10+100*n, 10, 70+100*n, 100), conf=.95)
                      for n, value in enumerate(ids)]
            labels[cam] = app.submit(cam, frame, people)
        if predicate(labels):
            break
        time.sleep(.008)
    return labels


def has_ids(labels):
    return all(v.get("global_id") for people in labels.values() for v in people.values())


def test_slow_two_camera_encoder_recovers_after_initial_batch_expires(tmp_path):
    # First encode misses the deadline. During it both queues fill to five.
    # Ten crops require .75 seconds, which exceeds the .60 s TTL forever.
    # Six fresh crops can still be encoded together before the same deadline.
    models = TimedModels(.075, first_delay=.65)
    app = service(tmp_path, models)
    try:
        labels = submit_until(app, {"A": [1], "B": [2]}, has_ids, 4)
        assert has_ids(labels)
        assert labels["A"][1]["global_id"] != labels["B"][2]["global_id"]
        assert Counter({1: 3, 2: 3}) in models.batches[1:]
    finally:
        assert app.stop()


def test_even_minimum_cohort_that_exceeds_ttl_never_creates_an_identity(tmp_path):
    models = TimedModels(.09)
    app = service(tmp_path, models, ttl=.15, ids=["A"])
    try:
        labels = submit_until(app, {"A": [1]},
            lambda labels: labels["A"][1].get("progress", {}).get("expired_encodings", 0) >= 2, 3)
        pending = labels["A"][1]
        assert pending["global_id"] is None and pending["progress"]["expired_encodings"] >= 2
        assert app.snapshot()["people"] == []
    finally:
        assert app.stop()


def test_new_four_person_cohorts_are_joint_and_bounded(tmp_path):
    models = TimedModels(.005, first_delay=.4)
    app = service(tmp_path, models, ttl=.3)
    try:
        labels = submit_until(app, {"A":[1, 2], "B":[3, 4]}, has_ids, 4)
        assert has_ids(labels) and len({v["global_id"] for people in labels.values() for v in people.values()}) == 4
        assert Counter({1: 3, 2: 3, 3: 3, 4: 3}) in models.batches[1:]
    finally:
        assert app.stop()


def test_ambiguous_comparison_can_still_use_five_distinct_observations(tmp_path):
    models = TimedModels(.008, first_delay=.17, contradictory=True)
    app = service(tmp_path, models, ids=["A"])
    try:
        labels = submit_until(app, {"A": [1]}, has_ids, 3)
        assert has_ids(labels)
        assert models.batches[:2] == [Counter({1: 3}), Counter({1: 5})]
    finally:
        assert app.stop()


def test_cold_model_load_finishes_before_first_time_sensitive_cohort_is_frozen(tmp_path):
    class ColdModels(TimedModels):
        ready = False
        rejected = 0
        accepted = 0
        accepted_at_start = None

        def prepare_differ(self):
            self.accepted_at_start = self.accepted
            time.sleep(.18)
            self.ready = True

        def clean_crops(self, image, detections):
            if self.rejected < 3:
                self.rejected += 1
                return {}
            self.accepted += len(detections)
            return {p.track_id: SimpleNamespace(image=np.array([p.track_id, self.ready]), bbox=p.box)
                    for p in detections}

        def differ(self, crops):
            assert all(c[1] for c in crops), "an observation from before model preparation was frozen"
            return super().differ(crops)

    models = ColdModels(.001)
    app = service(tmp_path, models, ids=["A"])
    try:
        assert has_ids(submit_until(app, {"A": [1]}, has_ids, 2))
        assert models.rejected == 3 and models.accepted_at_start == 1
        assert models.batches[0] == Counter({1: 3})
    finally:
        assert app.stop()


def test_one_view_at_a_time_resolves_both_people_together_under_continuous_load(tmp_path):
    from src.live.global_identity import Coordinator
    packets = []
    class AuditedCoordinator(Coordinator):
        def resolve_chronological(self, entries):
            if entries:
                packets.append((time.time(), entries))
            return super().resolve_chronological(entries)

    # Six views in one call exceed the deadline. Each independently computed
    # view and both terminal views can arrive in time. Historical support has
    # the longer window only while each person remains continuously checked.
    ttl = .32
    models = TimedModels(.091)
    app = service(tmp_path, models, ttl=ttl, window=1.8, coordinator=AuditedCoordinator)
    try:
        labels = submit_until(app, {"A": [1], "B": [2]}, has_ids, 4)
        assert has_ids(labels) and labels["A"][1]["global_id"] != labels["B"][2]["global_id"]
        now, entries = next(p for p in packets if len(p[1]) == 2)
        for evidence in entries:
            assert len(evidence.capture_times) == len(set(evidence.capture_times)) == 3
            assert evidence.timestamp == max(evidence.capture_times)
            assert now - evidence.capture_times[0] > ttl
            assert now - evidence.timestamp <= ttl
        assert all(sum(batch.values()) == 1 for batch in models.batches)
    finally:
        assert app.stop()


def test_lost_track_during_terminal_encoding_cannot_publish(tmp_path):
    models = TimedModels(.06)
    app = service(tmp_path, models, ttl=.22, window=1.5, ids=["A"])
    try:
        submit_until(app, {"A": [1]}, lambda _: len(models.batches) >= 3, 3)
        submit_until(app, {"A": []}, lambda _: False, .23)
        assert not app.snapshot()["people"]
        # The same raw ID returns. Two earlier verified vectors cannot be
        # reused across even one explicit absent frame.
        count = len(models.batches)
        labels = submit_until(app, {"A": [1]}, lambda _: len(models.batches) >= count + 2, 2)
        assert labels["A"][1]["global_id"] is None
        assert has_ids(submit_until(app, {"A": [1]}, has_ids, 2))
    finally:
        assert app.stop()


def test_a_single_view_which_itself_expires_is_always_discarded(tmp_path):
    models = TimedModels(.19)
    app = service(tmp_path, models, ttl=.12, window=1., ids=["A"])
    try:
        labels = submit_until(app, {"A": [1]},
            lambda labels: labels["A"][1].get("progress", {}).get("expired_encodings", 0) >= 2, 2)
        assert labels["A"][1]["progress"]["encoded_views"] == 0
        assert not app.snapshot()["people"]
    finally:
        assert app.stop()


def test_inconsistent_differ_views_do_not_validate_continuous_osnet_track(tmp_path):
    class ConflictingModels(TimedModels):
        def differ(self, crops):
            result = super().differ(crops)
            return result if len(self.batches) % 3 else vectors([99], 1024)
    models = ConflictingModels(.04)
    app = service(tmp_path, models, ttl=.25, window=1.2, ids=["A"])
    try:
        labels = submit_until(app, {"A":[1]}, lambda _: len(models.batches) >= 9, 3)
        assert len(models.batches) >= 9
        assert labels["A"][1]["global_id"] is None and app.snapshot()["people"] == []
    finally:
        assert app.stop()


def test_pose_rejection_during_model_work_breaks_the_evidence_chain(tmp_path):
    class PoseModels(TimedModels):
        clear = True
        def clean_crops(self, image, detections):
            return super().clean_crops(image, detections) if self.clear else {}
    models = PoseModels(.07)
    app = service(tmp_path, models, ttl=.22, window=1.2, ids=["A"])
    try:
        submit_until(app, {"A":[1]}, lambda _: len(models.batches) == 3, 3)
        models.clear = False
        labels = submit_until(app, {"A":[1]}, lambda _: False, .22)
        assert labels["A"][1]["progress"]["encoded_views"] == 0 and not app.snapshot()["people"]
        models.clear = True
        assert has_ids(submit_until(app, {"A":[1]}, has_ids, 2))
    finally:
        assert app.stop()


def test_historical_majority_cannot_override_a_fresh_view_below_the_gallery_threshold(tmp_path):
    from src.live.global_identity import Coordinator, Evidence
    from src.live.identity_store import IdentityStore
    with IdentityStore(tmp_path / "gallery.sqlite", "test:terminal") as store:
        coordinator = Coordinator(store, ["A"], {})
        bbox = (10., 10., 70., 100.)
        coord = ("A", "one")
        coordinator.observe("A", 10., {"one": bbox})
        accepted = coordinator.resolve([Evidence(coord, 10., vectors([1,1,1], 1024), 1, bbox)])
        assert accepted[coord].global_id == "P001"
        coordinator.observe("A", 11., {})
        coord = ("A", "two")
        coordinator.observe("A", 15., {"two": bbox})
        angles = np.array([.90, .90, .90, .80], np.float32)
        views = np.zeros((len(angles),1024), np.float32)
        views[:,1], views[:,2] = angles, np.sqrt(1 - angles**2)
        assert np.min(views @ views.T) > .82
        candidate = Evidence(coord, 15., views, 1, bbox, capture_times=(12.,13.,14.,15.))
        result = coordinator.resolve([candidate])[coord]
        assert result.global_id is None and result.state == "UNRESOLVED_COHORT"
        assert len(store.people()) == 1
