"""Operator search storage and ranking for the selected backend profile."""
import hashlib
from functools import lru_cache

import cv2

from src import config
from src.search import gallery, live_index, store

get = store.get_search
results = store.results
decide = store.set_decision


@lru_cache(maxsize=8)
def _digest(path, size, modified_ns):
    with open(path, 'rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def run(con, kind, query, vector, column, cameras, k, encoder, query_en=None):
    if config.is_demo():
        matches = gallery.rank(gallery.load_gallery(con, column, cameras), vector, k) if cameras else []
    elif column == 'reid_vector':
        settings = config.load('thresholds')['reid']
        path = config.project_path(settings['weights'])
        stat = path.stat()
        namespace = f"osnet:{settings['model']}:{_digest(path, stat.st_size, stat.st_mtime_ns)}:rgb-v1"
        matches = live_index.rank(con, cameras, vector, k, encoder.embed, namespace)
    elif column == 'clip_vector':
        model = config.load('thresholds')['clip']['model']
        revision = getattr(encoder.model.config, '_commit_hash', None) or model
        matches = live_index.rank(con, cameras, vector, k, encoder.embed_images,
                                  f'clip:{model}:{revision}:square-rgb-v1')
    else:
        raise ValueError(f'Unknown search embedding: {column}')
    if config.is_demo():
        return store.save_search(con, kind, query, vector, matches, query_en)
    # Serialize the final presence check with expiry and the saved result rows.
    if not con.in_transaction:
        con.execute('BEGIN IMMEDIATE')
    with con:
        current = [m for m in matches if con.execute('''SELECT 1 FROM recorded_search_samples
            WHERE sample_id=? AND person_id=? AND camera_id=?''',
            (m.track_id, m.person_id, m.camera_id)).fetchone()]
        return store.save_search(con, kind, query, vector, current, query_en)


def cameras(con):
    if config.is_demo():
        return con.execute('''SELECT r.camera_id,r.frames/r.fps,
            (SELECT COUNT(DISTINCT COALESCE(t.stitched_id,t.track_id)) FROM tracks t
             WHERE t.camera_id=r.camera_id AND t.class='person') FROM runs r ORDER BY r.camera_id''').fetchall()
    live_index.prepare_index(con)
    # The archive can have gaps, so the elapsed span of samples is not a duration of video.
    return con.execute('''SELECT camera_id,NULL,COUNT(DISTINCT person_id)
        FROM recorded_search_samples GROUP BY camera_id ORDER BY camera_id''').fetchall()


def crop(con, result):
    camera, track = result['camera_id'], result['track_id']
    if config.is_demo():
        row = con.execute('SELECT crop_path FROM tracks WHERE camera_id=? AND track_id=?', (camera, track)).fetchone()
        return gallery.best_crop(row[0] if row else None, config.ROOT)
    live_index.prepare_index(con)
    row = con.execute('''SELECT crop_jpeg FROM recorded_search_samples
                      WHERE camera_id=? AND sample_id=? AND person_id=?''',
                      (camera, track, result['person_id'])).fetchone()
    return live_index.read_crop(row[0]) if row else None


def save_query_crop(con, search_id, image):
    settings = config.load('thresholds')['search']
    directory = config.project_path(settings['query_dir'])
    if not config.is_demo():
        directory = directory / 'live'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'search_{search_id:05d}.jpg'
    if not cv2.imwrite(str(path), image):
        raise OSError('Could not save the query crop.')
    store.set_query(con, search_id, str(path.relative_to(config.ROOT)))


def result_frames(con, camera, person):
    return con.execute('''SELECT d.frame,d.t,d.x1,d.y1,d.x2,d.y2 FROM detections d
        JOIN tracks t USING(camera_id,track_id) WHERE d.camera_id=? AND COALESCE(t.stitched_id,t.track_id)=?
        ORDER BY d.frame''', (camera, person)).fetchall()


def log(con):
    return con.execute('''SELECT s.search_id,s.kind,s.created_utc,s.query,COUNT(r.rank),
        COALESCE(SUM(r.decision='confirmed'),0),COALESCE(SUM(r.decision='rejected'),0)
        FROM searches s LEFT JOIN search_results r USING(search_id)
        GROUP BY s.search_id ORDER BY s.search_id DESC LIMIT 12''').fetchall()
