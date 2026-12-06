"""Live search lookup, camera reconnect and operator decision persistence."""
import numpy as np
import time

from src.pipeline.db import connect
from src.search import backend, live_index, store


def add_person(con, cam, frame_key, stamp, pid, light, session='connection1'):
    image = np.full((140, 180, 3), light, dtype=np.uint8)
    live_index.index_live_frame(con, cam, frame_key, stamp, image, [dict(
        bbox=(20, 10, 90, 130), global_id=pid, confidence=0.9, track_id=4,
        session=session, segment='one')])


import pytest


@pytest.mark.parametrize("retention", [300., 900.])
def test_delayed_tracking_frame_cannot_reinsert_a_person_older_than_the_id_lifetime(tmp_path, monkeypatch, retention):
    # The archive applies the lifetime the live catalogue is configured with.
    monkeypatch.setattr(live_index, "configured_retention_seconds", lambda: retention)
    monkeypatch.setattr(live_index.time, "time", lambda: 400. + retention)
    con = connect(tmp_path / "live.db")
    try:
        live_index.prepare_index(con)
        image = np.full((140, 180, 3), 100, dtype=np.uint8)
        row = dict(state="TRACK_ASSIGNED", confidence=.9, bbox=(20, 10, 90, 130),
                   track_id=1, session="connection", segment="one")
        live_index.index_live_frame(con, "CAM_A", 1, 400., image, [dict(row, global_id="P001")])
        live_index.index_live_frame(con, "CAM_B", 2, 400.1, image, [dict(row, global_id="P002")])
        assert con.execute("SELECT person_id FROM recorded_search_samples").fetchall() == [(2,)]
    finally:
        con.close()


def test_unique_global_results_use_actual_best_frame_across_connections(tmp_path, monkeypatch):
    monkeypatch.setenv('SENTRY_DASHBOARD_PROFILE', 'live')
    path = tmp_path / 'operator.db'
    con = connect(path)
    live_index.prepare_index(con)
    add_person(con, 'cam04', 1, 1800000000.1, None, 0)
    add_person(con, 'cam04', 2, 1800000001.1, 'P010', 40)
    add_person(con, 'cam04', 3, 1800000002.1, 'P010', 41)
    add_person(con, 'cam05', 4, 1800000003.1, 'P010', 255)
    add_person(con, 'cam04', 5, 1800000004.1, 'P011', 110, 'connection2')
    con.commit()
    calls = []
    def embed(images):
        calls.append(len(images))
        values = np.array([[im[5, 5, 0] / 255., 1.] for im in images], dtype=np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    query = np.array([1, 0], dtype=np.float32)
    matches = live_index.rank(con, ['cam04', 'cam05'], query, 5, embed, 'osnet-test')
    assert calls == [3]
    assert [(m.camera_id, m.person_id) for m in matches] == [('cam05', 10), ('cam04', 11)]
    assert matches[0].t_start == matches[0].t_end == 1800000003.1
    assert backend.cameras(con) == [('cam04', None, 2), ('cam05', None, 1)]
    assert len(live_index.rank(con, ['cam04'], query, 5, embed, 'osnet-test')) == 2
    assert calls == [3]
    live_index.rank(con, ['cam04'], query, 5, embed, 'clip-test')
    assert calls == [3, 2]
    sid = store.save_search(con, 'photo', '', query, matches)
    result = store.results(con, sid)[0]
    assert backend.crop(con, result).shape[:2] == (120, 70)
    store.set_decision(con, sid, 1, 'confirmed')
    store.set_decision(con, sid, 1, 'rejected')
    store.set_decision(con, sid, 1, None)
    store.set_decision(con, sid, 1, 'rejected')
    con.close()
    con = connect(path)
    assert store.results(con, sid)[0]['decision'] == 'rejected'
    assert [r[0] for r in con.execute("SELECT decision FROM operator_decision_history WHERE kind='search' ORDER BY event_id")] == [
        'confirmed', 'rejected', None, 'rejected']
    con.close()


def test_legacy_decision_is_preserved_before_operator_changes_it(tmp_path):
    con = connect(tmp_path / 'old.db')
    con.execute('''INSERT INTO search_results (search_id,rank,decision,decided_utc)
                   VALUES(10,1,'confirmed',100.)''')
    con.commit()
    store.set_decision(con, 10, 1, 'rejected')
    assert con.execute("SELECT previous,decision FROM operator_decision_history WHERE kind='search'").fetchone() == ('confirmed', 'rejected')
    con.close()


def test_expiry_during_embedding_cannot_restore_a_vector_on_reused_sample_id(tmp_path, monkeypatch):
    monkeypatch.setenv('SENTRY_DASHBOARD_PROFILE', 'live')
    path = tmp_path / 'operator.db'
    con = connect(path)
    live_index.prepare_index(con)
    add_person(con, 'cam04', 1, time.time(), 'P010', 10)
    con.commit()
    old_result = {'camera_id': 'cam04', 'person_id': 10, 'track_id': 1}
    query = np.ones(2, dtype=np.float32)

    def embed(images):
        live_index.purge_expired_search(path, ['P010'])
        add_person(con, 'cam04', 2, time.time(), 'P011', 80)
        con.commit()
        return np.ones((len(images), 2), dtype=np.float32)

    assert live_index.rank(con, ['cam04'], query, 3, embed, 'test') == []
    assert con.execute('SELECT sample_id,person_id FROM recorded_search_samples').fetchall() == [(1, 11)]
    assert not con.execute('SELECT 1 FROM recorded_search_vectors').fetchall()
    assert backend.crop(con, old_result) is None
    con.close()


def test_expiry_drops_only_related_search_rows_and_decisions(tmp_path):
    path = tmp_path / 'operator.db'
    con = connect(path)
    live_index.prepare_index(con)
    for number in (10, 11):
        stamp = time.time()
        add_person(con, 'cam04', number, stamp, f'P{number:03}', 60)
        sample = con.execute('SELECT sample_id FROM recorded_search_samples WHERE person_id=?', (number,)).fetchone()[0]
        con.execute('INSERT INTO recorded_search_vectors VALUES(?,?,?)', (sample, 'embed', b'ab'))
        con.execute('''INSERT INTO search_results(search_id,rank,camera_id,person_id,track_id,t_start)
            VALUES(4,?,'cam04',?,?,?)''', (number,number,sample,stamp))
        con.execute("""INSERT INTO operator_decision_history(kind,entity,result_rank,changed_utc)
            VALUES('search',4,?,10.)""", (number,))
    con.execute("""INSERT INTO operator_decision_history(kind,entity,result_rank,changed_utc)
        VALUES('alert',4,10,10.)""")
    con.execute("INSERT INTO search_results(search_id,rank,person_id,camera_id) VALUES(5,1,10,'fixture')")
    con.commit()
    for _ in range(2):
        live_index.purge_expired_search(path, ['P010'])
    assert con.execute('SELECT person_id FROM recorded_search_samples').fetchall() == [(11,)]
    assert con.execute('SELECT COUNT(*) FROM recorded_search_vectors').fetchone() == (1,)
    assert con.execute('SELECT person_id FROM search_results ORDER BY search_id').fetchall() == [(11,), (10,)]
    assert con.execute('SELECT kind,result_rank FROM operator_decision_history ORDER BY kind').fetchall() == [
        ('alert', 10), ('search', 11)]
    con.close()
