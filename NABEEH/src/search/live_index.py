"""Searchable body crops from recorded, confirmed camera observations."""
import math
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from src.search.gallery import Match
from src.live.detection_geometry import overlap_fraction
from src.live.identity_store import configured_retention_seconds
from src.live.tracking import TRACK_ID_STATES


def prepare_index(con):
    con.execute('''CREATE TABLE IF NOT EXISTS recorded_search_samples (
        sample_id INTEGER PRIMARY KEY, camera_id TEXT NOT NULL, session TEXT NOT NULL,
        segment TEXT NOT NULL, local_track INTEGER NOT NULL, person_id INTEGER NOT NULL,
        frame_key INTEGER NOT NULL, captured_utc REAL NOT NULL, crop_jpeg BLOB NOT NULL,
        UNIQUE(camera_id,session,local_track,segment,person_id))''')
    con.execute('''CREATE TABLE IF NOT EXISTS recorded_search_vectors (
        sample_id INTEGER NOT NULL, namespace TEXT NOT NULL, vector BLOB NOT NULL,
        PRIMARY KEY(sample_id,namespace))''')


def index_live_frame(con, camera_id, frame_key, timestamp, image, people):
    """Called within the same transaction as the archived frame. Never runs an encoder."""
    height, width = image.shape[:2]
    for person in people:
        state = person.get('state')
        if state in TRACK_ID_STATES:
            # A box can carry a tracking number even when people overlap. Such a crop
            # would mix their appearance in recorded search.
            if (time.time() - timestamp >= configured_retention_seconds() or any(
                other is not person and overlap_fraction(person['bbox'], other['bbox']) >= .25
                for other in people
            )):
                continue
        elif state not in {None, 'CONFIRMED', 'MATCHED', 'NEW'}:
            continue
        gid = re.fullmatch(r'P(\d+)', str(person.get('global_id') or ''))
        if not gid or int(gid[1]) <= 0 or not person.get('session'):
            continue
        if float(person['confidence']) < 0.50:
            continue
        key = (camera_id, str(person['session']), int(person['track_id']),
               str(person.get('segment') or ''), int(gid[1]))
        if con.execute('''SELECT 1 FROM recorded_search_samples WHERE
                camera_id=? AND session=? AND local_track=? AND segment=? AND person_id=?''', key).fetchone():
            continue
        box = person['bbox']
        if not all(math.isfinite(v) for v in box):
            continue
        x1, y1, x2, y2 = map(round, box)
        if x2 - x1 < 32 or y2 - y1 < 80 or x1 < 2 or y1 < 2 or x2 > width - 2 or y2 > height - 2:
            continue
        crop = image[y1:y2, x1:x2]
        ok, jpeg = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            con.execute('''INSERT INTO recorded_search_samples
                (camera_id,session,local_track,segment,person_id,frame_key,captured_utc,crop_jpeg)
                VALUES(?,?,?,?,?,?,?,?)''', (*key, frame_key, timestamp, jpeg.tobytes()))


def read_crop(blob):
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)


def purge_expired_search(path, gids):
    """Remove expired people from the live recording search index in one transaction."""
    people = []
    for gid in set(gids):
        if not isinstance(gid, str) or not re.fullmatch(r'P[0-9]{1,16}', gid) or int(gid[1:]) <= 0:
            raise ValueError('Expected a live person ID.')
        people.append((int(gid[1:]),))
    path = Path(path)
    if not people or not path.is_file():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=rw', uri=True, timeout=2)) as con, con:
        con.execute('BEGIN IMMEDIATE')
        tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        con.execute('CREATE TEMP TABLE expired_people (person_id INTEGER PRIMARY KEY)')
        con.executemany('INSERT OR IGNORE INTO expired_people VALUES(?)', people)
        if 'search_results' in tables and 'recorded_search_samples' in tables:
            # An imported prerecorded gallery may use the same person number.
            # Limit removals to results pointing at this live index's actual crop.
            con.execute('''CREATE TEMP TABLE expired_results AS SELECT r.search_id,r.rank
                FROM search_results r JOIN recorded_search_samples s
                ON s.sample_id=r.track_id AND s.camera_id=r.camera_id AND s.person_id=r.person_id
                    AND s.captured_utc=r.t_start
                JOIN expired_people p ON p.person_id=s.person_id''')
            if 'operator_decision_history' in tables:
                con.execute("""DELETE FROM operator_decision_history WHERE kind='search'
                    AND (entity, result_rank) IN (SELECT search_id,rank FROM expired_results)""")
            con.execute('DELETE FROM search_results WHERE (search_id,rank) IN (SELECT search_id,rank FROM expired_results)')
        if 'recorded_search_samples' in tables:
            if 'recorded_search_vectors' in tables:
                con.execute('''DELETE FROM recorded_search_vectors WHERE sample_id IN
                    (SELECT sample_id FROM recorded_search_samples
                     WHERE person_id IN (SELECT person_id FROM expired_people))''')
            con.execute('DELETE FROM recorded_search_samples WHERE person_id IN (SELECT person_id FROM expired_people)')


def rank(con, cameras, query, k, embed, namespace):
    """Cache only the requested encoder's vectors, up to eight images per batch.

    Take a high-water mark so arrivals cannot extend an operator's search. Compute
    outside a write transaction and retain the best actual sighting of each global ID.
    """
    prepare_index(con)
    if not cameras:
        return []
    maximum = con.execute('SELECT COALESCE(MAX(sample_id),0) FROM recorded_search_samples').fetchone()[0]
    where = f"s.camera_id IN ({','.join('?' for _ in cameras)}) AND s.sample_id<=?"
    cursor = 0
    while cursor < maximum:
        rows = con.execute(f'''SELECT s.sample_id,s.person_id,s.crop_jpeg FROM recorded_search_samples s
            LEFT JOIN recorded_search_vectors v ON v.sample_id=s.sample_id AND v.namespace=?
            WHERE {where} AND s.sample_id>? AND v.sample_id IS NULL ORDER BY s.sample_id LIMIT 8''',
            (namespace, *cameras, maximum, cursor)).fetchall()
        if not rows:
            break
        vectors = np.asarray(embed([read_crop(jpeg) for _, _, jpeg in rows]), dtype=np.float32)
        if vectors.shape != (len(rows), len(query)) or not np.all(np.isfinite(vectors)):
            raise ValueError('Search encoder returned invalid vectors.')
        with con:
            # Expiry may commit while the encoder is running. SQLite can reuse a deleted
            # sample_id, so recheck its person before attaching the vector.
            con.executemany('''INSERT OR IGNORE INTO recorded_search_vectors
                SELECT sample_id,?,? FROM recorded_search_samples WHERE sample_id=? AND person_id=?''',
                [(namespace, vector.tobytes(), key, pid) for (key, pid, _), vector in zip(rows, vectors)])
        cursor = rows[-1][0]
    best = {}
    for sample, cam, pid, ts, blob in con.execute(f'''SELECT s.sample_id,s.camera_id,s.person_id,
            s.captured_utc,v.vector FROM recorded_search_samples s JOIN recorded_search_vectors v
            ON v.sample_id=s.sample_id WHERE v.namespace=? AND {where} ORDER BY s.sample_id''',
            (namespace, *cameras, maximum)):
        score = float(np.frombuffer(blob, np.float32) @ query)
        if pid not in best or score > best[pid].score:
            best[pid] = Match(cam, pid, sample, score, ts, ts, None)
    return sorted(best.values(), key=lambda m: -m.score)[:k]
