"""SQLite storage for the shared track record."""
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import psutil

SCHEMA = """
CREATE TABLE IF NOT EXISTS tracks (
    camera_id      TEXT    NOT NULL,
    track_id       INTEGER NOT NULL,      -- ID from the tracker (changes when a track breaks)
    class          TEXT    NOT NULL,      -- person | bag
    t_start        REAL    NOT NULL,
    t_end          REAL    NOT NULL,
    active         INTEGER NOT NULL,      -- 1 while the track is still being followed
    crop_path      TEXT,                  -- folder holding this track's crops
    reid_vector    BLOB,                  -- OSNet appearance, float32[512], mean of its crops
    clip_vector    BLOB,                  -- CLIP image vector, float32[512], mean of its crops (text search)
    stitched_id    INTEGER,               -- ID after reconnection (= first track of the chain)
    linked_from    INTEGER,               -- track this one was reconnected to (NULL = none)
    link_score     REAL,                  -- appearance similarity of that link
    is_child       INTEGER,
    child_score    REAL,
    pose_keypoints TEXT,
    PRIMARY KEY (camera_id, track_id)
);
CREATE TABLE IF NOT EXISTS detections (
    camera_id TEXT    NOT NULL,
    track_id  INTEGER NOT NULL,
    frame     INTEGER NOT NULL,           -- 0-based frame number in the source
    t         REAL    NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    conf      REAL
);
CREATE TABLE IF NOT EXISTS runs (           -- one row per processed camera (last run)
    camera_id TEXT PRIMARY KEY,
    source    TEXT,
    frames    INTEGER,                    -- number of frames processed
    fps       REAL,
    model     TEXT,
    imgsz     INTEGER,
    seconds   REAL,                       -- processing time
    tracker   TEXT,                       -- tracker settings file used
    width     INTEGER,                    -- image size in pixels
    height    INTEGER
);
CREATE TABLE IF NOT EXISTS link_candidates ( -- every reconnection comparison (for tuning/eval)
    camera_id    TEXT,
    new_track_id INTEGER,
    old_track_id INTEGER,
    t            REAL,                    -- when the new track started
    gap_s        REAL,                    -- time between old track's last and new track's first box
    jump         REAL,                    -- foot-point distance in box heights
    similarity   REAL,
    chosen       INTEGER                  -- 1 if this link was made
);
CREATE TABLE IF NOT EXISTS searches (        -- one row per operator search (photo, later text/voice)
    search_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc  REAL,
    kind         TEXT,                    -- photo | text | voice
    query        TEXT,                    -- saved query image path, or the Arabic text / transcript
    query_en     TEXT,                    -- English translation that was searched (text / voice)
    query_vector BLOB                     -- float32 vector used for matching
);
CREATE TABLE IF NOT EXISTS search_results (  -- what the system suggested and what the operator decided
    search_id   INTEGER,
    rank        INTEGER,                  -- 1 = most similar
    camera_id   TEXT,
    person_id   INTEGER,                  -- COALESCE(stitched_id, track_id)
    track_id    INTEGER,                  -- best-matching track of that person
    score       REAL,                     -- cosine similarity
    t_start     REAL,
    t_end       REAL,
    decision    TEXT,                     -- NULL (not decided) | confirmed | rejected
    decided_utc REAL,
    PRIMARY KEY (search_id, rank)
);
CREATE TABLE IF NOT EXISTS alerts (          -- raised by features through src/alerts (operator decides)
    alert_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    feature     TEXT,                     -- density | hazard | unaccompanied | ...
    camera_id   TEXT,
    subject     TEXT,                     -- what it is about: a zone (cam02_density_1) or a person
    severity    TEXT,                     -- low | medium | high (highest reached)
    t_start     REAL,                     -- condition first reported
    t_raised    REAL,                     -- alert shown to the operator (after the minimum duration)
    t_end       REAL,                     -- condition last reported
    details     TEXT,                     -- JSON from the feature, e.g. {"count": 14, "limit": 10}
    decision    TEXT,                     -- NULL (not decided) | confirmed | rejected
    decided_utc REAL
);
CREATE INDEX IF NOT EXISTS idx_det_cam_t     ON detections (camera_id, t);
CREATE INDEX IF NOT EXISTS idx_det_cam_track ON detections (camera_id, track_id);
CREATE INDEX IF NOT EXISTS idx_alerts_cam    ON alerts (camera_id, feature);
    CREATE TABLE IF NOT EXISTS operator_decision_history (
        event_id INTEGER PRIMARY KEY, kind TEXT NOT NULL, entity INTEGER NOT NULL,
        result_rank INTEGER, previous TEXT, decision TEXT, changed_utc REAL NOT NULL
    );
    CREATE TRIGGER IF NOT EXISTS log_alert_decision AFTER UPDATE OF decision ON alerts
    WHEN OLD.decision IS NOT NEW.decision BEGIN
      INSERT INTO operator_decision_history(kind,entity,previous,decision,changed_utc)
      VALUES ('alert',NEW.alert_id,OLD.decision,NEW.decision,(julianday('now') - 2440587.5)*86400.0);
    END;
    CREATE TRIGGER IF NOT EXISTS log_search_decision AFTER UPDATE OF decision ON search_results
    WHEN OLD.decision IS NOT NEW.decision BEGIN
      INSERT INTO operator_decision_history(kind,entity,result_rank,previous,decision,changed_utc)
      VALUES ('search',NEW.search_id,NEW.rank,OLD.decision,NEW.decision,(julianday('now') - 2440587.5)*86400.0);
    END;

"""

# Columns added after the first version, so older database files get them too.
_ADDED_COLUMNS = {
    "runs": {"tracker": "TEXT", "width": "INTEGER", "height": "INTEGER"},
    "tracks": {"stitched_id": "INTEGER", "linked_from": "INTEGER", "link_score": "REAL",
               "clip_vector": "BLOB"},
    "searches": {"query_en": "TEXT"},
}


def connect(path: Path) -> sqlite3.Connection:
    """Open the database and create tables if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    prepare(con)
    return con


def prepare(con: sqlite3.Connection) -> None:
    """Create missing tables, indexes and columns (older database files get them too)."""
    con.executescript(SCHEMA)
    for table, cols in _ADDED_COLUMNS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for name, kind in cols.items():
            if name not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


@contextmanager
def writer_lock(db_path: Path) -> Iterator[None]:
    """Only one pipeline or replay run may write the database at a time (two would mix results).

    A lock left behind by a crashed run is ignored, because its process no longer exists.
    """
    lock = db_path.with_suffix(".lock")
    if lock.exists():
        try:
            pid = int(lock.read_text())
        except ValueError:
            pid = None
        if pid and pid != os.getpid() and psutil.pid_exists(pid):
            raise SystemExit(f"Another pipeline or replay run (process {pid}) is writing {db_path.name}. "
                             f"Wait for it to finish or stop it. (Lock file: {lock})")
    lock.write_text(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def clear_camera(con: sqlite3.Connection, camera_id: str) -> None:
    """Remove old results for a camera before re-processing it.

    The `runs` row is removed too and only written back when processing finishes, so an
    interrupted run (Ctrl+C, closed terminal) is never mistaken for a complete one.
    """
    for table in ("detections", "tracks", "runs", "link_candidates"):
        con.execute(f"DELETE FROM {table} WHERE camera_id = ?", (camera_id,))
    con.commit()


def record_run(con: sqlite3.Connection, camera_id: str, source: str, frames: int,
               fps: float, model: str, imgsz: int, tracker: str, seconds: float,
               width: int, height: int) -> None:
    """Remember how a camera was processed (used by features, eval and for speed numbers)."""
    con.execute(
        """INSERT OR REPLACE INTO runs (camera_id, source, frames, fps, model, imgsz, tracker, seconds,
                                        width, height)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (camera_id, source, frames, fps, model, imgsz, tracker, seconds, width, height))
    con.commit()


def insert_detections(con: sqlite3.Connection, rows: list[tuple]) -> None:
    """rows: (camera_id, track_id, frame, t, x1, y1, x2, y2, conf)."""
    con.executemany("INSERT INTO detections VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def _blob(v: np.ndarray | None) -> bytes | None:
    return None if v is None else v.astype(np.float32).tobytes()


def upsert_track(con: sqlite3.Connection, camera_id: str, track_id: int, cls: str,
                 t_start: float, t_end: float, active: bool, crop_path: str | None,
                 reid_vector: np.ndarray | None = None, clip_vector: np.ndarray | None = None) -> None:
    """Insert a track or update its end time, class, state, crop folder and appearance vectors."""
    con.execute(
        """INSERT INTO tracks (camera_id, track_id, class, t_start, t_end, active, crop_path,
                               reid_vector, clip_vector)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (camera_id, track_id) DO UPDATE SET
               class = excluded.class, t_end = excluded.t_end,
               active = excluded.active, crop_path = excluded.crop_path,
               reid_vector = COALESCE(excluded.reid_vector, reid_vector),
               clip_vector = COALESCE(excluded.clip_vector, clip_vector)""",
        (camera_id, track_id, cls, t_start, t_end, int(active), crop_path,
         _blob(reid_vector), _blob(clip_vector)),
    )


def update_links(con: sqlite3.Connection, camera_id: str,
                 rows: list[tuple[int, int, int | None, float | None]]) -> None:
    """rows: (track_id, stitched_id, linked_from, link_score)."""
    con.executemany(
        """UPDATE tracks SET stitched_id = ?, linked_from = ?, link_score = ?
           WHERE camera_id = ? AND track_id = ?""",
        [(sid, parent, score, camera_id, tid) for tid, sid, parent, score in rows])


def insert_link_candidates(con: sqlite3.Connection, camera_id: str, rows: list[tuple]) -> None:
    """rows: (new_track_id, old_track_id, t, gap_s, jump, similarity, chosen)."""
    con.executemany("INSERT INTO link_candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [(camera_id, *r) for r in rows])


def vector_from_blob(blob: bytes | None) -> np.ndarray | None:
    """Read a reid_vector column back into numpy."""
    return None if blob is None else np.frombuffer(blob, dtype=np.float32)
