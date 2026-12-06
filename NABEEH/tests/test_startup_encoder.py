from threading import Event
from unittest.mock import Mock

from src.live.handoff_encoder import HandoffEncoder
from src.live.identity_store import IdentityStore
from src.live.startup_encoder import StartupEncoder
from src.live.track_service import TrackCatalogue, TrackIdentityService


def test_loading_worker_is_claimed_once_before_any_camera_frame(tmp_path, monkeypatch):
    started, release, ready = Event(), Event(), Event()
    workers = []
    class Models:
        def __init__(self, settings):
            assert settings["differ_device"] == "cpu"

        def prepare_differ(self):
            started.set()
            assert release.wait(5.)

        def prepare_differ_worker(self):
            ready.set()

    def factory(settings):
        worker = HandoffEncoder(settings, models_factory=Models)
        workers.append(worker)
        return worker

    warm = StartupEncoder(factory)
    monkeypatch.setattr("src.live.startup_encoder.startup_encoder", warm)
    settings = dict(handoff_matcher="legacy_differ", recovery_seconds=4., handoff_differ=True)
    catalogue = TrackCatalogue(IdentityStore(tmp_path / "ids.db", "startup-test"), "grace", lambda _: None)
    services = []
    try:
        warm.prepare(settings)
        assert started.wait(2.) and not ready.is_set()
        warm.prepare(dict(settings))
        assert len(workers) == 1
        injected = Mock()
        services.append(TrackIdentityService(catalogue, ["A"], settings=settings, encoder=injected))
        assert services[-1]._encoder is injected
        services.append(TrackIdentityService(catalogue, ["A"], settings=settings))
        assert services[-1]._encoder is workers[0] and workers[0].status()["state"] == "loading"
        release.set()
        assert ready.wait(2.)
        warm.close()
        assert workers[0].status()["state"] in {"loading", "ready"}
        services[-1].stop()
        services.append(TrackIdentityService(catalogue, ["A"], settings=settings))
        assert len(workers) == 2 and services[-1]._encoder is workers[1]
        assert workers[0].status()["state"] == "stopped"
        assert catalogue.store.people() == []
    finally:
        release.set()
        for service in services:
            service.stop()
        warm.close()
        catalogue.close()


def test_changed_settings_or_failed_warmup_dispose_unused_worker():
    for warm_state, change_quality in (("ready", True), ("unavailable", False)):
        workers = []
        def factory(settings):
            worker = Mock()
            worker.status.return_value = {"state": warm_state}
            workers.append(worker)
            return worker

        warm = StartupEncoder(factory)
        settings = {"quality": {"min_height": 80}}
        warm.prepare(settings)
        if change_quality:
            settings["quality"]["min_height"] += 1
        live = warm.acquire(settings)
        assert live is workers[1]
        workers[0].stop.assert_called_once_with(timeout=None)
        warm.close()
        live.stop.assert_not_called()


def test_shutdown_stops_unused_worker_once():
    factory = Mock()
    warm = StartupEncoder(factory)
    warm.prepare({})
    warm.close()
    warm.close()
    factory.return_value.stop.assert_called_once_with(timeout=None)
