import sqlite3

import numpy as np
import pytest

from src.live.identity_store import IdentityStore, IdentityStoreError


def open_store(path):
    return IdentityStore(path, "test-appearance-v1", vector_dim=2, clock=lambda: 20)


def verified(store, t=20):
    gid = store.create_identity([1, 0], [[0, 1]], dict(camera_id="CAM_A", timestamp=t, bbox=None))
    store.record_sighting(gid, "a", "CAM_A", t, None, .9)
    return gid


def test_both_kinds_use_one_allocator_and_search_and_history_survive_restart(tmp_path):
    path = tmp_path / "ids.sqlite3"
    with open_store(path) as store:
        a = verified(store)
        b = store.create_track_identity("CAM_A", 30, [1, 2, 3, 4], key=("s", 1))
        c = verified(store)
        assert (a, b, c) == ("P001", "P002", "P003")
        store.touch_tracks([(b, "segment-b", "CAM_B", 50, None),
                            (b, "segment-a", "CAM_A", 40, None),
                            (b, "segment-b", "CAM_B", 50, None),
                            (a, "track", "CAM_B", 55, None)])
    with open_store(path) as store:
        assert list(store.records()) == [a, c]
        assert [person["global_id"] for person in store.people()] == [a, b, c]
        assert store.lookup(b)["last_camera"] == "CAM_B" and store.lookup(b)["last_timestamp"] == 50
        assert [row["timestamp"] for row in store.history(b)] == [50, 40, 30]
        assert [row["timestamp"] for row in store.history(a)] == [55, 20]
        assert len(store.records()[a]["templates"]) == 2


def test_expiry_at_deadline_protects_other_camera_and_erases_person_data(tmp_path):
    path = tmp_path / "ids.sqlite3"
    with open_store(path) as store:
        a = verified(store)
        b = store.create_track_identity("CAM_B", 20, None, "b")
        store.begin_track_retention(20, existing_policy="immediate")
        store.touch_tracks([(a, "othercamera", "CAM_B", 25, [1, 2, 3, 4])])
        assert store.expire_tracks(319.999) == set()
        assert store.expire_tracks(320, active_ids=[b]) == set()
        assert store.expire_tracks(320) == {b}
        assert store.expire_tracks(325) == {a}
        store.touch_tracks([(a, "late", "CAM_A", 1830, None), (b, "late", "CAM_B", 1830, None)])
        assert store.lookup(a) is None and store.history(b) == []
        assert store.records() == {} and store.people() == []
    with sqlite3.connect(path) as con:
        for table in ("track_identities", "track_sightings", "identities", "sightings", "initial_retention"):
            assert con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    with open_store(path) as store:
        assert store.create_track_identity("CAM_A", 2000, None) == "P003"


def test_promote_assigned_number_preserves_anchor_location_history_and_deadline(tmp_path):
    path = tmp_path / "ids.sqlite3"
    anchor, other = [1, 0], [0, 1]
    with open_store(path) as store:
        store.begin_track_retention(100)
        gid = store.create_track_identity("A", 101, (1, 2, 5, 6), "started")
        store.save_track_appearance(gid, "A", 101, [anchor] * 3)
        store.touch_tracks([(gid, "return", "B", 390, None), (gid, "ongoing", "B", 620, None)])
        location = dict(camera_id="A", timestamp=101, bbox=None)
        assert store.save_assigned_gallery(gid, anchor, [other], location)
        assert store.save_assigned_gallery(gid, anchor, [other], location)
        with pytest.raises(ValueError, match="anchor"):
            store.save_assigned_gallery(gid, other, [other], location)
        assert [row["timestamp"] for row in store.history(gid)] == [620, 390, 101]
        assert len(store.people()) == 1 and store.lookup(gid)["created_at"] == 101
    with open_store(path) as store:
        assert store.lookup(gid)["last_camera"] == "B" and store.lookup(gid)["last_timestamp"] == 620
        assert (len(store.records()[gid]["templates"]), store.track_appearances()[0][:3]) == (2, (gid, "A", 101))
        np.testing.assert_array_equal(store.records()[gid]["anchor"], anchor)
        assert store.expire_tracks(919.999) == set()
        assert store.expire_tracks(920) == {gid}
        assert not store.save_assigned_gallery(gid, anchor, [other], location)
        assert store.track_appearances() == [] and store.history(gid) == []
        assert store.create_track_identity("B", 922, None) == "P002"


def test_initial_grace_is_not_restarted_and_does_not_override_recent_sighting(tmp_path):
    path = tmp_path / "ids.sqlite3"
    with open_store(path) as store:
        a, b = verified(store), verified(store)
        store.begin_track_retention(3000)
        store.touch_tracks([(b, "new", "CAM_B", 3250, None)])
        assert store.expire_tracks(3299.999) == set()
    with open_store(path) as store:
        store.begin_track_retention(9999)
        assert store.expire_tracks(3300) == {a}
        assert store.expire_tracks(3550) == {b}


def test_existing_thirty_minute_activation_migrates_once_for_all_current_people(tmp_path):
    path = tmp_path / "ids.sqlite3"
    with open_store(path) as store:
        historical = verified(store)
        store.begin_track_retention(100, 1800)
        tracked = store.create_track_identity("CAM_A", 110, None)
    with sqlite3.connect(path) as con:
        # Older releases recorded only the thirty-minute activation time.
        con.execute("DELETE FROM metadata WHERE key='track_retention_seconds'")
    with open_store(path) as store:
        store.begin_track_retention(120)
        new = store.create_track_identity("CAM_B", 130, None)
        store.touch_tracks([(tracked, "other camera", "CAM_B", 410, None)])
        assert store.can_recover_track(historical, 419.999)
        assert store.expire_tracks(419.999) == set()
    with open_store(path) as store:
        store.begin_track_retention(419.999)
        assert not store.can_recover_track(historical, 420)
        assert store.can_recover_track(new, 429.999) and not store.can_recover_track(new, 430)
        assert store.can_recover_track(tracked, 430)
        assert store.expire_tracks(420, queue_cleanup=True) == {historical}
        assert store.expire_tracks(430, queue_cleanup=True) == {new}
        assert store.expire_tracks(710, queue_cleanup=True) == {tracked}
        assert set(store.pending_expirations()) == {historical, new, tracked}


def test_existing_profiles_can_remain_exempt_until_seen_again(tmp_path):
    with open_store(tmp_path / "ids.sqlite3") as store:
        a, b = verified(store), verified(store)
        store.begin_track_retention(3000, existing_policy="observed_only")
        c = store.create_track_identity("CAM_A", 3010, None)
        assert store.expire_tracks(6000) == {c}
        store.touch_tracks([(b, "current", "CAM_A", 6010, None)])
        assert store.expire_tracks(6310) == {b}
        assert store.lookup(a) is not None


def test_expiry_requires_explicit_policy_and_batch_failure_is_atomic(tmp_path):
    with open_store(tmp_path / "ids.sqlite3") as store:
        gid = store.create_track_identity("CAM_A", 20, None)
        with pytest.raises(IdentityStoreError):
            store.expire_tracks(3000)
        with pytest.raises(ValueError):
            store.touch_tracks([(gid, "key", "CAM_B", 100, None),
                                (gid, "key", "CAM_A", float("nan"), None)])
        assert store.lookup(gid)["last_timestamp"] == 20
        assert len(store.history(gid)) == 1


def test_expiry_outbox_survives_restart_until_acknowledged(tmp_path):
    path = tmp_path / "ids.sqlite3"
    with open_store(path) as store:
        a = verified(store)
        b = store.create_track_identity("CAM_B", 20, None)
        store.begin_track_retention(20)
        assert store.expire_tracks(320, queue_cleanup=True) == {a, b}
        assert store.expire_tracks(321, queue_cleanup=True) == set()
    with open_store(path) as store:
        first_batch = store.pending_expirations(limit=1)
        assert len(first_batch) == 1 and set(store.pending_expirations()) == {a, b}
        store.ack_expirations(first_batch)
        store.ack_expirations(first_batch)  # repeated completion is harmless
        remaining = store.pending_expirations()
        assert len(remaining) == 1 and remaining[0] != first_batch[0]
        assert store.people() == []
        store.ack_expirations(remaining)
    with open_store(path) as store:
        assert store.pending_expirations() == []
        assert store.create_track_identity("CAM_A", 2000, None) == "P003"


def test_partial_delete_rolls_back_profiles_history_and_outbox(tmp_path):
    path = tmp_path / "ids.sqlite3"
    with open_store(path) as store:
        gid = verified(store)
        store.begin_track_retention(20)
        with sqlite3.connect(path) as con:
            con.execute("""CREATE TRIGGER interrupted BEFORE DELETE ON identities
                           BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            store.expire_tracks(320, queue_cleanup=True)
        assert store.lookup(gid) is not None and len(store.history(gid)) == 1
        assert store.pending_expirations() == []


def test_configured_retention_sets_expiry_recovery_and_reseeds_an_existing_catalogue(tmp_path):
    from src.live.identity_store import retention_seconds

    assert retention_seconds() == retention_seconds({}) == 300.
    assert retention_seconds({"unbound_id_retention_seconds": 900}) == 900.
    for value in (True, "900", 59, 86401, float("nan")):
        with pytest.raises(ValueError):
            retention_seconds({"unbound_id_retention_seconds": value})
    for value in (0, -1, "900"):
        with pytest.raises(ValueError):
            IdentityStore(tmp_path / "bad.sqlite3", "test-appearance-v1", vector_dim=2, retention=value)

    path = tmp_path / "ids.sqlite3"
    with IdentityStore(path, "test-appearance-v1", vector_dim=2, clock=lambda: 20) as store:
        store.begin_track_retention(20, existing_policy="immediate")
        gid = store.create_track_identity("CAM_A", 100, None)
    # The same catalogue reopens with a fifteen-minute lifetime.
    with IdentityStore(path, "test-appearance-v1", vector_dim=2, clock=lambda: 20, retention=900) as store:
        store.begin_track_retention(150, existing_policy="immediate")
        late = store.create_track_identity("CAM_B", 200, None)
        assert store.can_recover_track(gid, 999.9) and not store.can_recover_track(gid, 1000)
        assert store.expire_tracks(999.9) == set()
        assert store.expire_tracks(1000) == {gid}
        assert store.expire_tracks(1099.9) == set() and store.expire_tracks(1100) == {late}
