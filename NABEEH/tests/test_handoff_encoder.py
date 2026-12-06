import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.live.detection_geometry import OcclusionBox, TrackingDetections
from src.live.handoff_encoder import HandoffEncoder


class Models:
    def __init__(self):
        self.calls = []
        self.batches = []
        self.prepared = threading.Event()
        self.encoding = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.mixed = False

    def prepare_differ(self):
        self.prepared.set()

    def clean_crops(self, image, detections):
        assert not image.flags.writeable
        self.calls.append((int(image[0, 0, 0]), tuple(detections.occlusion_blockers)))
        return {d.track_id: SimpleNamespace(image=np.array([[[d.track_id]]])) for d in detections}

    def differ(self, crops):
        self.encoding.set()
        assert self.release.wait(3)
        ids = [int(c.item()) for c in crops]
        self.batches.append(ids)
        vectors = np.zeros((len(crops), 1024), np.float32)
        for i, track in enumerate(ids):
            vectors[i, track + (i if self.mixed else 0)] = 1
        return vectors


def wait(predicate):
    end = time.monotonic() + 2
    while not predicate():
        assert time.monotonic() < end
        time.sleep(.002)


def start(models, **settings):
    def factory(settings):
        assert settings["differ_device"] == "cpu"
        return models
    app = HandoffEncoder({"differ_device": "mps", **settings}, models_factory=factory)
    wait(lambda: app.status()["state"] == "ready")
    assert models.prepared.is_set()
    return app


def send(app, stamp, tracks=(1,), camera="A", generation=1, conf=.9, crowded=False, assigned=(), retry=False):
    image = np.full((16, 16, 3), 17, dtype=np.uint8)
    frame = SimpleNamespace(image=image, captured_at=stamp, generation=generation, connection_id=1)
    blocker = (10, 2, 13, 7) if crowded else (12, 12, 15, 15)
    boxes = TrackingDetections([SimpleNamespace(track_id=i, box=(8*i-8, 0, 8*i-1, 8), conf=conf, cls="person")
                                for i in tracks], occlusion_blockers=[OcclusionBox(blocker, .3)])
    labels = {i: {"segment": f"seg-{i}", "state": "TRACK_ASSIGNED" if i == 1 or i in assigned else "RECOVERING",
                  "global_id": f"P{i:03d}" if i == 1 or i in assigned else None, "retry_appearance": retry}
              for i in tracks}
    app.submit(camera, frame, boxes, labels)
    image[:] = 40
    boxes.clear()


def test_three_spaced_immutable_views_prioritize_pending_without_starving_source():
    models = Models()
    app = start(models)
    base = time.monotonic() - 1.1
    try:
        for n, offset in enumerate((0, .31, .62)):
            send(app, base + offset, tracks=(1, 2))
            wait(lambda: len(models.calls) == n + 1)
        wait(lambda: len(app._completed) == 2)
        rows = app.drain()
        assert [r[:3] for r in rows] == [("A", "seg-2", base + .62), ("A", "seg-1", base + .62)]
        assert all(r[3].shape == (3, 1024) and not r[3].flags.writeable for r in rows)
        assert models.batches == [[2] * 3, [1] * 3]
        assert all(value == 17 and len(blockers) == 1 for value, blockers in models.calls)
        send(app, base + 1.0, tracks=(1,))
        time.sleep(.025)
        assert len(models.calls) == 3
        assert app.drain() == []
    finally:
        assert app.stop()


def test_original_matcher_receives_full_cohort_and_vetoes_local_person_switch():
    models = Models()
    models.mixed = True
    local = np.eye(2, 512, dtype=np.float32)
    person = [0]
    models.osnet = lambda crops: np.repeat(local[person[0]][None, :], len(crops), axis=0)
    app = start(models, handoff_matcher="legacy_differ")
    base = time.monotonic() - 1.3
    try:
        for n in range(3):
            send(app, base + .31 * n, tracks=(2,))
            wait(lambda: len(models.calls) == n + 1)
        wait(lambda: len(app._completed) == 1)
        packet, = app.drain()
        assert packet[3].shape == (3, 1024)
        assert not np.allclose(packet[3][0], packet[3][-1])
        assert app.drain_discontinuities() == []
        person[0] = 1
        send(app, base + .94, tracks=(2,))
        wait(lambda: bool(app._discontinuities))
        assert app.drain_discontinuities() == [("A", "seg-2")]
        assert app._tracks["A"]["seg-2"].rejected
        assert app.drain() == []
    finally:
        assert app.stop()


def test_spacing_connection_invalidation_and_cancellable_shutdown():
    models = Models()
    app = start(models)
    base = time.monotonic() - 1.2
    try:
        send(app, base, tracks=(2,))
        wait(lambda: len(models.calls) == 1)
        send(app, base + .17, tracks=(2,))
        assert not models.batches
        send(app, base + .32, tracks=(2,))
        wait(lambda: len(models.calls) == 2)
        models.release.clear()
        send(app, base + .65, tracks=(2,))
        assert models.encoding.wait(2)
        send(app, base + .9, tracks=(2,), generation=2)
        assert app.stop(timeout=.01) is False
        models.release.set()
        assert app.stop() and not app.drain()
        assert app.status()["state"] == "stopped"
    finally:
        models.release.set()
        app.stop()


def test_mixed_evidence_does_not_publish_and_idle_camera_expires():
    models = Models()
    models.mixed = True
    app = start(models)
    base = time.monotonic() - 1.1
    try:
        for n, offset in enumerate((0, .31, .62)):
            send(app, base + offset)
            wait(lambda: len(models.calls) == n + 1)
        wait(lambda: bool(models.batches))
        assert not app.drain()
        send(app, base + .94)
        wait(lambda: bool(app._tracks["A"]["seg-1"].crops))
        with app._condition:
            app._last_frame["A"] = time.monotonic() - 9
        wait(lambda: not app._tracks)
        assert not app._mail and not app._last_frame and not app.drain()
    finally:
        app.stop()


def test_finished_model_call_cannot_publish_across_a_reconnect():
    models = Models()
    models.release.clear()
    app = start(models)
    base = time.monotonic() - 1.1
    try:
        for n, offset in enumerate((0, .31, .62)):
            send(app, base + offset)
            wait(lambda: len(models.calls) == n + 1)
        assert models.encoding.wait(2)
        send(app, base + .88, generation=2)
        models.release.set()
        wait(lambda: len(models.calls) == 4)
        assert len(models.batches) == 1
        assert not app.drain()
    finally:
        models.release.set()
        app.stop()


def test_inflight_donor_can_finish_after_ordinary_departure():
    models = Models()
    models.release.clear()
    app = start(models)
    base = time.monotonic() - 1.0
    try:
        for n, offset in enumerate((0, .31, .62)):
            send(app, base + offset)
            wait(lambda: len(models.calls) == n + 1)
        assert models.encoding.wait(2)
        send(app, base + .8, tracks=())
        models.release.set()
        wait(lambda: len(app._completed) == 1)
        assert app.drain()[0][:3] == ("A", "seg-1", base + .62)
    finally:
        models.release.set()
        app.stop()


def test_pending_incremental_retry_rescues_one_outlier_and_encodes_each_view_once():
    class Outlier(Models):
        def differ(self, crops):
            vectors = super().differ(crops)
            if len(crops) == 3:
                vectors[0] = 0
                vectors[0, 42] = 1
            return vectors

    models = Outlier()
    app = start(models)
    base = time.monotonic() - 1.4
    try:
        for n, offset in enumerate((0, .31, .62, .93, 1.24)):
            send(app, base + offset, tracks=(2,))
            wait(lambda: len(models.calls) == n + 1)
            if n == 2:
                wait(lambda: len(app._tracks["A"]["seg-2"].bank) == 3)
                assert not app.drain()
            elif n >= 3:
                wait(lambda: bool(app._completed))
                cam, segment, captured, vectors, first_capture = app.drain()[0]
                assert (cam, segment, captured) == ("A", "seg-2", base + offset)
                assert first_capture == base
                assert vectors.shape == (n + 1, 1024)
        assert models.batches == [[2] * 3, [2], [2]]
        assert not app._tracks["A"]["seg-2"].bank
        assert app.progress("A", "seg-2")["encoded_views"] == 5
        assert app.progress("A", "seg-2")["phase"] == "queued"
    finally:
        app.stop()


def test_detailed_pose_retries_use_track_streaks_and_one_per_camera_per_second():
    class NearMiss(Models):
        def clean_crops(self, image, detections, *, detail_tracks=()):
            self.last_crop_diagnostics = {
                d.track_id: {"reason_code": "keypoints", "required_keypoints": 9, "visible_keypoints": 7}
                for d in detections
            }
            self.calls.append(set(detail_tracks))
            return {}

    models = NearMiss()
    app = start(models, detail_pose_retry=True)
    base = time.monotonic() - 1.4
    try:
        for camera in ("A", "B"):
            for n, offset in enumerate((0, .31, .62, .93, 1.24)):
                prior = len(models.calls)
                # A new generation on A discards the hit streak before frame 3.
                generation = 2 if camera == "A" and n >= 2 else 1
                send(app, base + offset, tracks=(2,), camera=camera, generation=generation)
                wait(lambda: len(models.calls) > prior)
        assert models.calls[:5] == [set(), set(), set(), set(), {2}]
        assert models.calls[5:] == [set(), set(), {2}, set(), set()]
        assert not models.batches
        progress = app.progress("B", "seg-2")
        assert progress["visible_keypoints"] == 7 and progress["quality_reason"] == "keypoints"
        assert progress["encoded_views"] == progress["clean_crops"] == 0
    finally:
        app.stop()


@pytest.mark.parametrize("reason", ["overlap", "low_confidence"])
@pytest.mark.parametrize("numbered_retry", [False, True])
def test_recovering_geometry_interrupts_inflight_evidence_before_next_mailbox(reason, numbered_retry):
    models = Models()
    models.release.clear()
    app = start(models)
    base = time.monotonic() - 1.4
    options = dict(tracks=(2,), assigned={2} if numbered_retry else (), retry=numbered_retry)
    try:
        for n, offset in enumerate((0, .31, .62)):
            send(app, base + offset, **options)
            wait(lambda: len(models.calls) == n + 1)
        assert models.encoding.wait(2)
        assert app.progress("A", "seg-2")["phase"] == "encoding"
        # The label still says RECOVERING and this frame misses the .15s
        # mailbox cadence. Its current blocker/low confidence must invalidate
        # the segment's bank and in-flight model job immediately.
        send(app, base + .64, **options, conf=.2 if reason == "low_confidence" else .9,
             crowded=reason == "overlap")
        assert app.progress("A", "seg-2")["quality_reason"] == reason
        assert app.progress("A", "seg-2")["clean_crops"] == 0
        send(app, base + .67, **options)
        assert app.progress("A", "seg-2")["clean_crops"] == 0
        models.release.set()
        for n, offset in enumerate((.78, 1.09, 1.40)):
            send(app, base + offset, **options)
            wait(lambda: len(models.calls) == n + 4)
            if n < 2:
                assert not app.drain()
        wait(lambda: bool(app._completed))
        row = app.drain()[0]
        assert row[2] == base + 1.40 and row[4] == base + .78
    finally:
        models.release.set()
        app.stop()


def test_contradictory_pending_view_revokes_previously_published_gallery_evidence():
    from src.live.handoff_match import HandoffGallery

    class Contradiction(Models):
        def differ(self, crops):
            vectors = super().differ(crops)
            if len(crops) == 1:
                vectors[:] = 0
                vectors[:, 42] = 1
            return vectors

    models = Contradiction()
    app = start(models)
    gallery = HandoffGallery(["A", "B"], {"recovery_seconds": 2})
    base = time.monotonic() - 1.2
    try:
        for n, offset in enumerate((0, .31, .62, .93)):
            stamp = base + offset
            gallery.observe("A", stamp, {2: {"global_id": None, "segment": "seg-2"}})
            send(app, stamp, tracks=(2,))
            wait(lambda: len(models.calls) == n + 1)
            if n >= 2:
                wait(lambda: bool(app._completed))
                gallery.collect(app.drain())
                assert bool(gallery.entries["seg-2"].cohorts) == (n == 2)
    finally:
        app.stop()


def test_new_source_after_unsuccessful_recovery_does_not_wait_eight_seconds():
    class Inconclusive(Models):
        def clean_crops(self, image, detections, *, partial_tracks):
            assert partial_tracks == {2}
            return super().clean_crops(image, detections)

        def differ(self, crops):
            vectors = super().differ(crops)
            for i in range(len(crops)):
                vectors[i] = 0
                vectors[i, 5 * len(self.batches) + i] = 1
            return vectors

    models = Inconclusive()
    app = start(models, handoff_partial_pose=True)
    base = time.monotonic() - 1.49
    try:
        for n, offset in enumerate((0, .31, .62, .93, 1.24)):
            send(app, base + offset, tracks=(2,))
            wait(lambda: len(models.calls) == n + 1)
        wait(lambda: app._tracks["A"]["seg-2"].next_sample > base + 8)
        assert not app.drain()
        send(app, base + 1.42, tracks=(2,), assigned={2})
        wait(lambda: bool(app._tracks["A"]["seg-2"].crops))
        assert len(models.calls) == 6
    finally:
        app.stop()


@pytest.mark.parametrize("reason,keeps_clean_views", [
    ("blur", True), ("keypoints", True), ("pose_missing", True),
    ("pose_not_matched", False), ("border", False), ("unclassified", False)])
@pytest.mark.parametrize("good_count", [2,3])
def test_legacy_skip_one_benign_image_in_uninterrupted_clean_cohort(reason, keeps_clean_views, good_count):
    class Miss(Models):
        def clean_crops(self, image, detections):
            clean = super().clean_crops(image, detections)
            missed = len(self.calls) == good_count+1
            self.last_crop_diagnostics = {d.track_id: {"reason_code":reason if missed else "clean"} for d in detections}
            return {} if missed else clean

        def osnet(self, crops):
            return np.ones((len(crops), 1), np.float32)

    models = Miss()
    app = start(models, handoff_matcher="legacy_differ")
    base = time.monotonic()-1.41
    try:
        for i in range(good_count+2):
            stamp = base+.31*i
            send(app, stamp, tracks=(2,))
            wait(lambda: app._tracks["A"]["seg-2"].quality_at == stamp)
            if i == 2 and good_count == 3:
                wait(lambda: bool(app._completed))
                assert app.drain()[0][3].shape == (3,1024)
        if keeps_clean_views:
            wait(lambda: bool(app._completed))
            packet, = app.drain()
            assert (packet[4],packet[2]) == (base,stamp)
            assert packet[3].shape == (good_count+1,1024)
        else:
            assert not app.drain() and len(app._tracks["A"]["seg-2"].crops) == 1
    finally:
        app.stop()


def test_numbered_legacy_source_drops_partial_cohort_on_unsampled_overlap():
    models = Models()
    models.osnet = lambda crops: np.ones((len(crops),1),np.float32)
    app = start(models,handoff_matcher="legacy_differ")
    base = time.monotonic()-1.30
    try:
        for i in range(2):
            send(app,base+i*.31,tracks=(2,),assigned={2})
            wait(lambda:len(app._tracks["A"]["seg-2"].crops)==i+1)
        send(app,base+.33,tracks=(2,),assigned={2},crowded=True)
        assert app.progress("A","seg-2")["phase"] == "occluded"
        for i in range(3):
            stamp = base+.49+i*.31
            send(app,stamp,tracks=(2,),assigned={2})
            wait(lambda:app._tracks["A"]["seg-2"].quality_at==stamp)
        wait(lambda:bool(app._completed))
        packet, = app.drain()
        assert packet[4] == base+.49
    finally:
        app.stop()


def test_legacy_ready_waits_for_local_models_without_publishing_warmup_data():
    models = Models()
    entered, release = threading.Event(), threading.Event()
    def prepare_tracking():
        entered.set()
        assert release.wait(3)
    models.prepare_tracking_models = prepare_tracking
    app = HandoffEncoder({"handoff_matcher":"legacy_differ"}, models_factory=lambda _:models)
    try:
        assert entered.wait(2) and app.status()["state"] == "loading"
        release.set()
        wait(lambda:app.status()["state"]=="ready")
        assert not app.drain() and not app.drain_discontinuities()
    finally:
        release.set()
        app.stop()


@pytest.mark.parametrize("settings", [{"handoff_matcher":"legacy_differ","prewarm_tracking_models":False}, {}])
def test_prewarming_is_optional_and_specific_to_original_live_models(settings):
    models = Models()
    models.prepare_tracking_models = lambda: pytest.fail("Unexpected model warm-up")
    app = start(models,**settings)
    assert app.stop()


def _legacy_models():
    models = Models()
    models.osnet = lambda crops: np.ones((len(crops), 1), np.float32)
    return models


def test_profiled_person_refresh_waits_while_somebody_has_no_number():
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ", prioritize_unnumbered=True)
    base = time.monotonic() - 1.3
    try:
        for i in range(3):
            send(app, base + .31 * i, tracks=(1,))
            wait(lambda: len(models.calls) == i + 1)
        wait(lambda: len(app._completed) == 1)
        # Somebody on the other camera has no number. The fourth view can wait.
        send(app, base + .70, tracks=(2,), camera="B")
        wait(lambda: len(models.calls) == 4)
        send(app, base + .95, tracks=(1,))
        time.sleep(.03)
        assert len(models.calls) == 4 and models.batches == [[1] * 3]
        send(app, base + 1.0, tracks=(2,), camera="B", assigned={2})
        wait(lambda: len(models.calls) == 5)
        send(app, base + 1.27, tracks=(1,))
        wait(lambda: models.batches == [[1] * 3, [1]])
    finally:
        assert app.stop()


@pytest.mark.parametrize("arrival", [False, True])
def test_refresh_encodes_crop_by_crop_and_yields_to_a_new_arrival(arrival):
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ", prioritize_unnumbered=True)
    base = time.monotonic() - 1.3
    try:
        send(app, base, tracks=(1,))
        wait(lambda: len(models.calls) == 1)
        with app._condition:
            track = app._tracks["A"]["seg-1"]
            track.published_views, track.published_at = 3, base
        send(app, base + .31, tracks=(1,))
        wait(lambda: len(models.calls) == 2)
        models.release.clear()
        send(app, base + .62, tracks=(1,))
        assert models.encoding.wait(2)
        if arrival:
            send(app, base + .70, tracks=(2,), camera="B")
        models.release.set()
        if arrival:
            wait(lambda: len(models.calls) == 4)
            assert models.batches == [[1]] and not track.encoding
            assert [row[1] for row in app.drain()] == []
        else:
            wait(lambda: len(app._completed) == 1)
            assert models.batches == [[1]] * 3 and app.drain()[0][3].shape == (3, 1024)
    finally:
        models.release.set()
        assert app.stop()


@pytest.mark.parametrize("retry,prioritize,interval", [(False, True, 8.), (True, True, 2.), (True, False, 8.)])
def test_deadline_number_awaiting_its_verdict_is_sampled_sooner_than_a_refresh(retry, prioritize, interval):
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ", refresh_seconds=8., prioritize_unnumbered=prioritize)
    base = time.monotonic() - 1.41
    try:
        for i in range(5):
            stamp = base + .31 * i
            send(app, stamp, tracks=(1,), retry=retry)
            wait(lambda: app._tracks["A"]["seg-1"].quality_at == stamp)
            if i >= 2:
                wait(lambda: ("A", "seg-1") in app._completed and app._completed["A", "seg-1"][2] == stamp)
        track = app._tracks["A"]["seg-1"]
        assert track.published_views == 5 and not track.bank
        assert track.next_sample == pytest.approx(stamp + interval)
    finally:
        assert app.stop()


@pytest.mark.parametrize("weak", [dict(crowded=True), dict(conf=.3)])
def test_brief_weak_frame_keeps_clean_crops_and_a_sustained_one_interrupts(weak):
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ", evidence_interruption_tolerance_seconds=.5)
    base = time.monotonic() - 1.36
    options = dict(tracks=(2,), assigned={2})
    try:
        for i in range(2):
            send(app, base + i * .31, **options)
            wait(lambda: len(app._tracks["A"]["seg-2"].crops) == i + 1)
        # A weak untracked box or one dim detection: no crop from this frame,
        # and the two clean crops stay.
        send(app, base + .47, **options, **weak)
        assert app.progress("A", "seg-2")["clean_crops"] == 2 and len(models.calls) == 2
        stamp = base + .64
        send(app, stamp, **options)
        wait(lambda: bool(app._completed))
        packet, = app.drain()
        assert (packet[4], packet[2]) == (base, stamp) and len(models.calls) == 3
        for offset in (.72, .90, 1.08):
            send(app, base + offset, **options, **weak)
            assert "seg-2" in app._tracks["A"]
        send(app, base + 1.26, **options, **weak)
        assert "seg-2" not in app._tracks["A"] and app.progress("A", "seg-2")["clean_crops"] == 0
    finally:
        app.stop()


def test_another_tracked_person_still_interrupts_with_tolerance():
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ", evidence_interruption_tolerance_seconds=.5)
    base = time.monotonic() - 1.3
    try:
        send(app, base, tracks=(2,), assigned={2})
        wait(lambda: len(app._tracks["A"]["seg-2"].crops) == 1)
        image = np.full((16, 16, 3), 17, dtype=np.uint8)
        frame = SimpleNamespace(image=image, captured_at=base + .31, generation=1, connection_id=1)
        people = TrackingDetections([SimpleNamespace(track_id=2, box=(8, 0, 15, 8), conf=.9, cls="person"),
                                     SimpleNamespace(track_id=3, box=(10, 0, 17, 8), conf=.9, cls="person")])
        labels = {n: {"segment": f"seg-{n}", "state": "TRACK_ASSIGNED", "global_id": f"P{n:03d}"} for n in (2, 3)}
        app.submit("A", frame, people, labels)
        assert app._tracks["A"] == {} and app.progress("A", "seg-2")["phase"] == "occluded"
    finally:
        app.stop()


def test_invalid_interruption_tolerance_is_rejected():
    for value in (-.1, 2.5):
        with pytest.raises(ValueError):
            HandoffEncoder({"evidence_interruption_tolerance_seconds": value}, models_factory=lambda _: Models())


@pytest.mark.parametrize("stale", [False, True])
def test_verify_action_keeps_the_track_and_restarts_its_cohort_after_an_abrupt_local_change(stale):
    models = Models()
    local = np.eye(2, 512, dtype=np.float32)
    person = [0]
    models.osnet = lambda crops: np.repeat(local[person[0]][None, :], len(crops), axis=0)
    app = start(models, handoff_matcher="legacy_differ", local_appearance_veto_action="verify")
    base = time.monotonic() - 1.3
    try:
        for n in range(3):
            send(app, base + .31 * n, tracks=(2,))
            wait(lambda: len(models.calls) == n + 1)
        wait(lambda: len(app._completed) == 1)
        track = app._tracks["A"]["seg-2"]
        if stale:
            # The last clean view is old. The person may simply have turned.
            with app._condition:
                at, vector = app._local_views["A"]["seg-2"]
                app._local_views["A"]["seg-2"] = (at - 3., vector)
        person[0] = 1
        send(app, base + .94, tracks=(2,))
        wait(lambda: len(models.calls) == 4 and track.next_sample > base + .94)
        assert app.drain_discontinuities() == [] and not track.rejected and app._tracks["A"]["seg-2"] is track
        at, vector = app.local_view("A", "seg-2")
        assert at == base + .94 and np.array_equal(vector, local[1]) and app.local_view("B", "seg-2") is None
        if stale:
            assert app.drain_reverifications() == [] and not track.verify
            wait(lambda: len(models.batches) == 2)
            assert len(app.drain()) == 1
        else:
            # The published cohort may mix two people. It is withdrawn, and
            # the contradicting crop starts the cohort that settles the doubt.
            assert app.drain_reverifications() == [("A", "seg-2", base + .62)]
            assert track.verify and len(track.crops) == 1 and not track.bank and app.drain() == []
    finally:
        assert app.stop()


def test_unknown_local_veto_action_is_rejected():
    with pytest.raises(ValueError):
        HandoffEncoder({"local_appearance_veto_action": "ignore"}, models_factory=lambda _: Models())
    with pytest.raises(ValueError):
        HandoffEncoder({"prioritize_unnumbered": 1}, models_factory=lambda _: Models())


def test_refresh_keeps_its_original_schedule_unless_priority_is_enabled():
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ")
    base = time.monotonic() - 1.3
    try:
        for i in range(3):
            send(app, base + .31 * i, tracks=(1,))
            wait(lambda: len(models.calls) == i + 1)
        wait(lambda: len(app._completed) == 1)
        # Somebody without a number on the other camera does not delay the fourth view.
        send(app, base + .70, tracks=(2,), camera="B")
        wait(lambda: len(models.calls) == 4)
        send(app, base + .95, tracks=(1,))
        wait(lambda: models.batches == [[1] * 3, [1]])
    finally:
        assert app.stop()


def _crowd(app, stamp, numbered, pending=(), weak=None):
    people = [*numbered, *pending]
    frame = SimpleNamespace(image=np.full((16, 80, 3), 17, np.uint8), captured_at=stamp, generation=1, connection_id=1)
    blockers = [OcclusionBox((70, 12, 73, 15), .3)]
    if weak:
        blockers.append(OcclusionBox((8*weak-7, 1, 8*weak-2, 7), .3))
    boxes = TrackingDetections([SimpleNamespace(track_id=i, box=(8*i-8, 0, 8*i-1, 8), conf=.9, cls="person")
                                for i in people], occlusion_blockers=blockers)
    labels = {i: {"segment": f"seg-{i}", "state": "TRACK_ASSIGNED" if i in numbered else "RECOVERING",
                  "global_id": f"P{i:03d}" if i in numbered else None} for i in people}
    app.submit("A", frame, boxes, labels)


def _cohorts(app):
    with app._condition:
        return sorted(t.raw for t in app._tracks["A"].values() if t.crops or t.bank or t.encoding)


def test_tolerated_weak_frame_does_not_admit_a_fifth_cohort():
    models = _legacy_models()
    app = start(models, handoff_matcher="legacy_differ", evidence_interruption_tolerance_seconds=.5)
    base = time.monotonic() - 1.35
    try:
        for n, weak in enumerate([None, 1, None, None]):
            _crowd(app, base + .31 * n, (), range(1, 9), weak=weak)
            wait(lambda: len(models.calls) == n + 1)
            time.sleep(.03)
            assert len(_cohorts(app)) <= 4
    finally:
        assert app.stop()


def test_refreshes_paused_for_a_newcomer_resume_within_the_four_cohort_bound():
    models = _legacy_models()
    models.sampled = []
    def osnet(crops):
        models.sampled.append(sorted(int(crop.item()) for crop in crops))
        return np.ones((len(crops), 1), np.float32)
    models.osnet = osnet
    app = start(models, handoff_matcher="legacy_differ", refresh_seconds=8., prioritize_unnumbered=True)
    base = time.monotonic() - 1.45
    try:
        for n in range(3):
            _crowd(app, base + .31 * n, (1, 2, 3, 4))
            wait(lambda: len(models.calls) == n + 1)
        wait(lambda: len(app._completed) == 4)
        assert _cohorts(app) == [1, 2, 3, 4]
        # Somebody without a number arrives with three more numbered people.
        _crowd(app, base + .93, (1, 2, 3, 4, 6, 7, 8), (5,))
        wait(lambda: len(models.sampled) == 4)
        # The refreshes pause, so the newcomer is sampled at once.
        assert models.sampled[3] == [5, 6, 7, 8]
        _crowd(app, base + 1.24, (1, 2, 3, 4, 5, 6, 7, 8))
        wait(lambda: len(models.sampled) == 5)
        # Everybody resumes together. One frame still samples at most four people.
        assert len(models.sampled[4]) == 4
    finally:
        assert app.stop()
