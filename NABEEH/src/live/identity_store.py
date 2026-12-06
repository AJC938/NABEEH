"""Durable, model-namespaced catalogue for accepted live Global IDs.

Only appearance vectors and confirmed location events are stored. Camera logins,
images, runtime track maps and a persisted "currently visible" flag have no place
in this catalogue. A separate SQLite lease supplies a crash-safe, portable
single-writer lock without platform-specific file-locking modules.
"""
from __future__ import annotations

import json
from itertools import islice
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any

import numpy as np


_GID = re.compile(r"P[0-9]{3,}")
_CAMERA = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_MAX_TEMPLATES = 8
_SCHEMA_VERSION = "1"
# The built-in lifetime of a number that nobody holds. A deployment sets its
# own with unbound_id_retention_seconds in config/live_identity.yaml.
TRACK_ID_RETENTION_SECONDS = 300
_configured_retention = None


def retention_seconds(settings=None) -> float:
    """How long a number nobody holds is kept before the catalogue deletes it."""
    value = (settings or {}).get("unbound_id_retention_seconds", TRACK_ID_RETENTION_SECONDS)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not 60 <= value <= 86400):
        raise ValueError("Unbound ID retention must be between one minute and one day.")
    return float(value)


def configured_retention_seconds() -> float:
    """The live deployment's retention, read once. Unreadable settings keep the built-in value."""
    global _configured_retention
    if _configured_retention is None:
        try:
            from src import config
            _configured_retention = retention_seconds(config.load("live_identity"))
        except Exception:
            _configured_retention = float(TRACK_ID_RETENTION_SECONDS)
    return _configured_retention


class IdentityStoreError(RuntimeError):
    """A catalogue cannot be used safely; its data must not be reset silently."""


class IdentityStoreBusy(IdentityStoreError):
    """The previous identity worker has not released its writer lease yet."""


class IdentityStore:
    """Thread-safe writer and snapshot API for one live identity catalogue.

    ``namespace`` must identify the exact model weights and preprocessing version,
    for example ``differ:<sha256>:preprocess-v1``. The caller owns that fingerprint.
    Reopening with a different namespace or feature dimension is refused.
    """

    def __init__(self, path: str | Path, namespace: str, vector_dim: int = 1024,
                 *, clock=time.time, retention: float = TRACK_ID_RETENTION_SECONDS):
        if (not isinstance(namespace, str) or not namespace.strip() or len(namespace) > 1024
                or any(ord(c) < 32 for c in namespace)):
            raise ValueError("An explicit model and preprocessing namespace is required.")
        if isinstance(vector_dim, bool) or not isinstance(vector_dim, int) or vector_dim < 1:
            raise ValueError("Feature dimension must be a positive integer.")
        self.path = Path(path).expanduser().resolve()
        self.namespace, self.vector_dim = namespace, vector_dim
        self.retention = self._number(retention, "Retention interval", minimum=0)
        if self.retention == 0:
            raise ValueError("Retention interval must be positive.")
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._con: sqlite3.Connection | None = None
        self._lease: sqlite3.Connection | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # The transaction is held for the writer's lifetime. SQLite releases
            # it if the process exits, including a crash; no stale PID to guess at.
            lease = sqlite3.connect(str(self.path) + ".writer.lock", timeout=0,
                                    isolation_level=None, check_same_thread=False)
            self._lease = lease
            try:
                lease.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError:
                raise IdentityStoreBusy("Another live identity catalogue writer is running.") from None
            self._con = sqlite3.connect(str(self.path), timeout=5, check_same_thread=False)
            self._con.row_factory = sqlite3.Row
            self._con.execute("PRAGMA foreign_keys=ON")
            self._con.execute("PRAGMA synchronous=FULL")
            self._prepare()
            self.records()  # Fail before publication if an existing gallery is invalid.
        except Exception:
            self.close()
            raise

    def _db(self) -> sqlite3.Connection:
        if self._closed or self._con is None:
            raise IdentityStoreError("The live identity catalogue is closed.")
        return self._con

    def _prepare(self) -> None:
        con = self._db()
        con.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS identities (
                global_id TEXT PRIMARY KEY,
                anchor BLOB NOT NULL,
                templates BLOB NOT NULL,
                template_count INTEGER NOT NULL,
                created_at REAL NOT NULL,
                last_camera TEXT NOT NULL,
                last_timestamp REAL NOT NULL,
                last_bbox TEXT,
                confidence REAL
            );
            CREATE TABLE IF NOT EXISTS sightings (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                global_id TEXT NOT NULL REFERENCES identities(global_id),
                track_key TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                bbox TEXT,
                confidence REAL,
                UNIQUE(global_id, track_key, camera_id, timestamp)
            );
            CREATE INDEX IF NOT EXISTS sightings_person_time
                ON sightings(global_id, timestamp, event_id);
            -- A tracker can acquire a number before there is a verified appearance.
            -- The two kinds of record share one allocator; a track never needs a
            -- dummy vector and cannot enter the DIFFER gallery as an impostor.
            CREATE TABLE IF NOT EXISTS track_identities (
                global_id TEXT PRIMARY KEY, created_at REAL NOT NULL,
                last_camera TEXT NOT NULL, last_timestamp REAL NOT NULL, last_bbox TEXT
            );
            CREATE INDEX IF NOT EXISTS track_last_seen ON track_identities(last_timestamp);
            CREATE INDEX IF NOT EXISTS identity_last_seen ON identities(last_timestamp);
            CREATE TABLE IF NOT EXISTS track_sightings (
                global_id TEXT NOT NULL, track_key TEXT NOT NULL, camera_id TEXT NOT NULL,
                timestamp REAL NOT NULL, bbox TEXT,
                PRIMARY KEY(global_id, track_key, camera_id, timestamp)
            );
            CREATE INDEX IF NOT EXISTS track_sightings_time ON track_sightings(global_id,timestamp);
            CREATE TABLE IF NOT EXISTS track_appearances (
                global_id TEXT NOT NULL, camera_id TEXT NOT NULL, captured_at REAL NOT NULL,
                views BLOB NOT NULL, PRIMARY KEY(global_id, camera_id)
            );
            CREATE TABLE IF NOT EXISTS track_reference_links (
                alias TEXT PRIMARY KEY, canonical TEXT NOT NULL
            );
            CREATE VIEW IF NOT EXISTS live_people AS
                SELECT global_id,created_at,last_camera,last_timestamp,last_bbox,confidence,
                       0 AS track_only FROM identities
                UNION ALL
                SELECT global_id,created_at,last_camera,last_timestamp,last_bbox,NULL,1
                FROM track_identities;
            CREATE TABLE IF NOT EXISTS initial_retention (
                global_id TEXT PRIMARY KEY, not_before REAL
            );
            CREATE TABLE IF NOT EXISTS pending_expirations (global_id TEXT PRIMARY KEY);
        """)
        with con:
            metadata = dict(con.execute("SELECT key, value FROM metadata").fetchall())
            required = {"schema_version": _SCHEMA_VERSION, "namespace": self.namespace,
                        "vector_dim": str(self.vector_dim)}
            if not metadata:
                if con.execute("SELECT 1 FROM live_people LIMIT 1").fetchone():
                    raise IdentityStoreError("The existing identity catalogue has no model namespace.")
                con.executemany("INSERT INTO metadata(key,value) VALUES (?,?)",
                                list(required.items()) + [("next_id", "1")])
            elif any(metadata.get(k) != v for k, v in required.items()):
                raise IdentityStoreError("Identity catalogue model, preprocessing or schema does not match.")
            metadata = dict(con.execute("SELECT key, value FROM metadata").fetchall())
            try:
                next_id = int(metadata["next_id"])
                numbers = []
                for row in con.execute("SELECT global_id FROM live_people"):
                    if not _GID.fullmatch(row[0]):
                        raise ValueError
                    numbers.append(int(row[0][1:]))
                if next_id < 1 or next_id <= max(numbers, default=0) or len(numbers) != len(set(numbers)):
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise IdentityStoreError("The identity catalogue counter is invalid; no IDs were reset.") from None

    def _vector(self, value: Any) -> np.ndarray:
        try:
            vector = np.asarray(value, dtype=np.float32)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("An appearance vector must contain finite numeric features.") from None
        if vector.shape != (self.vector_dim,) or not np.isfinite(vector).all():
            raise ValueError("An appearance vector has invalid features or dimension.")
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if not math.isfinite(norm) or norm <= 1e-12:
            raise ValueError("An appearance vector must be nonzero and finite.")
        return np.array(vector / norm, dtype="<f4", copy=True)

    def _templates(self, anchor: np.ndarray, values: Any) -> list[np.ndarray]:
        try:
            candidates = list(islice(iter(values), 257)) if values is not None else []
        except TypeError:
            raise ValueError("Appearance templates must be a sequence of vectors.") from None
        # Also bound iterators before they can grow an unbounded allocation.
        if len(candidates) > 256:
            raise ValueError("Too many appearance templates were supplied.")
        result = [anchor.copy()]
        for value in candidates:
            vector = self._vector(value)
            if not any(np.allclose(vector, old, rtol=0, atol=1e-6) for old in result):
                result.append(vector)
        return result[:1] + result[1:][-(_MAX_TEMPLATES - 1):]

    @staticmethod
    def _number(value: Any, label: str, *, minimum: float | None = None,
                maximum: float | None = None) -> float:
        if isinstance(value, (bool, str, bytes)):
            raise ValueError(f"{label} must be a finite number.")
        try:
            number = float(value)
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"{label} must be a finite number.") from None
        if (not math.isfinite(number) or (minimum is not None and number < minimum)
                or (maximum is not None and number > maximum)):
            raise ValueError(f"{label} is out of range.")
        return number

    def _location(self, location: Any) -> dict:
        if not isinstance(location, dict):
            raise ValueError("A confirmed camera location is required.")
        camera = location.get("camera_id")
        if not isinstance(camera, str) or not _CAMERA.fullmatch(camera):
            raise ValueError("A camera location has an invalid camera ID.")
        timestamp = self._number(location.get("timestamp"), "Sighting timestamp", minimum=0)
        bbox = location.get("bbox")
        if bbox is not None:
            if not isinstance(bbox, (list, tuple, np.ndarray)) or len(bbox) != 4:
                raise ValueError("A sighting box must contain four coordinates.")
            bbox = [self._number(v, "Box coordinate") for v in bbox]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise ValueError("A sighting box must have positive area.")
        return {"camera_id": camera, "timestamp": timestamp, "bbox": bbox}

    @staticmethod
    def _box_json(box: list | None) -> str | None:
        return None if box is None else json.dumps(box, allow_nan=False, separators=(",", ":"))

    def _person(self, row: sqlite3.Row) -> dict:
        try:
            if not isinstance(row["global_id"], str) or not _GID.fullmatch(row["global_id"]):
                raise ValueError
            location = self._location({"camera_id": row["last_camera"], "timestamp": row["last_timestamp"],
                                       "bbox": json.loads(row["last_bbox"]) if row["last_bbox"] else None})
            created_at = self._number(row["created_at"], "Creation timestamp", minimum=0)
            confidence = row["confidence"]
            if confidence is not None:
                confidence = self._number(confidence, "Identity similarity", minimum=0, maximum=1)
        except (ValueError, TypeError, KeyError, OverflowError):
            raise IdentityStoreError("The identity catalogue contains invalid appearance or location data.") from None
        return {"global_id": row["global_id"], "last_seen": location, "last_camera": location["camera_id"],
                "last_timestamp": location["timestamp"], "bbox": location["bbox"],
                "created_at": created_at, "confidence": confidence}

    def _decode(self, row: sqlite3.Row) -> dict:
        try:
            anchor = np.frombuffer(row["anchor"], dtype="<f4").copy()
            count = row["template_count"]
            if not isinstance(count, int) or not 1 <= count <= _MAX_TEMPLATES:
                raise ValueError
            matrix = np.frombuffer(row["templates"], dtype="<f4").reshape(count, self.vector_dim).copy()
            if anchor.shape != (self.vector_dim,) or not np.isfinite(anchor).all() or not np.isfinite(matrix).all():
                raise ValueError
            if not np.isclose(np.linalg.norm(anchor), 1, atol=1e-4):
                raise ValueError
            if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
                raise ValueError
            if not np.allclose(anchor, matrix[0], rtol=0, atol=1e-6):
                raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError):
            raise IdentityStoreError("The identity catalogue contains invalid appearance or location data.") from None
        # Independent snapshots; mutations by a reader never change accepted data.
        templates = [vector.copy() for vector in matrix]
        return dict(self._person(row), vector=anchor.copy(), anchor=anchor, templates=templates)

    def records(self) -> dict[str, dict]:
        with self._lock:
            return {row["global_id"]: self._decode(row)
                    for row in self._db().execute("SELECT * FROM identities ORDER BY global_id")}

    load_identities = records

    @staticmethod
    def _next_gid(con):
        # Caller commits the counter and the associated person in one transaction.
        next_id = int(con.execute("SELECT value FROM metadata WHERE key='next_id'").fetchone()[0])
        con.execute("UPDATE metadata SET value=? WHERE key='next_id'", (str(next_id + 1),))
        return f"P{next_id:03d}"

    def create_identity(self, vector: Any, templates: Any, last_seen: dict) -> str:
        anchor = self._vector(vector)
        gallery = self._templates(anchor, templates)
        location = self._location(last_seen)
        created_at = self._number(self._clock(), "Creation timestamp", minimum=0)
        with self._lock:
            con = self._db()
            with con:
                gid = self._next_gid(con)
                con.execute("""INSERT INTO identities VALUES (?,?,?,?,?,?,?,?,?)""",
                            (gid, anchor.tobytes(), np.stack(gallery).astype("<f4").tobytes(), len(gallery),
                             created_at, location["camera_id"], location["timestamp"],
                             self._box_json(location["bbox"]), None))
            # Both the number and its gallery have committed before publication.
            return gid

    def create_track_identity(self, camera_id, timestamp, bbox, key=None) -> str:
        location = self._location(dict(camera_id=camera_id, timestamp=timestamp, bbox=bbox))
        box = self._box_json(location["bbox"])
        timestamp = location["timestamp"]
        track_key = self._track_key(key)
        with self._lock:
            con = self._db()
            with con:
                gid = self._next_gid(con)
                con.execute("INSERT INTO track_identities VALUES (?,?,?,?,?)",
                            (gid, timestamp, camera_id, timestamp, box))
                con.execute("INSERT INTO track_sightings VALUES (?,?,?,?,?)",
                            (gid, track_key, camera_id, timestamp, box))
            return gid

    def touch_tracks(self, observations) -> None:
        """Persist a batch of current locations atomically. Late observations
        never resurrect an expired number or move the last location backwards.
        The tracking service selects the frequency of these history samples.
        """
        with self._lock:
            con = self._db()
            with con:
                for gid, key, camera, stamp, bbox in observations:
                    location = self._location(dict(camera_id=camera, timestamp=stamp, bbox=bbox))
                    box = self._box_json(location["bbox"])
                    stamp, key = location["timestamp"], self._track_key(key)
                    row = con.execute("SELECT track_only FROM live_people WHERE global_id=?", (gid,)).fetchone()
                    if row is None:
                        continue
                    con.execute("INSERT OR IGNORE INTO track_sightings VALUES (?,?,?,?,?)",
                                (gid,key,camera,stamp,box))
                    if row[0]:
                        con.execute("""UPDATE track_identities SET last_camera=?, last_timestamp=?, last_bbox=?
                                       WHERE global_id=? AND last_timestamp<=?""", (camera,stamp,box,gid,stamp))
                    else:
                        con.execute("""UPDATE identities SET last_camera=?,last_timestamp=?,last_bbox=?,confidence=NULL
                                       WHERE global_id=? AND last_timestamp<=?""", (camera,stamp,box,gid,stamp))
                    con.execute("DELETE FROM initial_retention WHERE global_id=? AND not_before IS NULL", (gid,))

    def save_track_appearance(self, gid, camera, captured_at, views):
        """Keep an actual coherent three-view reference per numbered person and camera."""
        location = self._location(dict(camera_id=camera, timestamp=captured_at))
        matrix = np.asarray(views)
        if matrix.shape != (3, self.vector_dim):
            raise ValueError("A track appearance requires three views.")
        matrix = np.stack([self._vector(row) for row in matrix])
        with self._lock:
            con = self._db()
            with con:
                con.execute("""INSERT INTO track_appearances
                    SELECT ?,?,?,? WHERE EXISTS (SELECT 1 FROM live_people WHERE global_id=?)
                    ON CONFLICT(global_id,camera_id) DO UPDATE SET
                    captured_at=excluded.captured_at,views=excluded.views
                    WHERE excluded.captured_at>track_appearances.captured_at""",
                    (gid, camera, location["timestamp"], matrix.tobytes(), gid))

    def save_assigned_gallery(self, gid, anchor, templates, last_seen) -> bool:
        """Attach verified DIFFER templates to an already issued number without renumbering it."""
        location = self._location(last_seen)
        anchor = self._vector(anchor)
        with self._lock:
            con = self._db()
            with con:
                owner = con.execute("SELECT * FROM live_people WHERE global_id=?", (gid,)).fetchone()
                if owner is None:
                    return False
                if not owner["track_only"]:
                    original = con.execute("SELECT anchor FROM identities WHERE global_id=?", (gid,)).fetchone()[0]
                    stored_anchor = np.frombuffer(original, dtype="<f4")
                    if not np.allclose(anchor, stored_anchor, rtol=0, atol=1e-6):
                        raise ValueError("A confirmed appearance anchor cannot be replaced.")
                    anchor = stored_anchor
                gallery = self._templates(anchor, templates)
                camera, stamp, box = location["camera_id"], location["timestamp"], self._box_json(location["bbox"])
                if owner["last_timestamp"] >= stamp:
                    camera, stamp, box = owner["last_camera"], owner["last_timestamp"], owner["last_bbox"]
                con.execute("""INSERT INTO identities
                    (global_id,anchor,templates,template_count,created_at,last_camera,last_timestamp,last_bbox,confidence)
                    VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(global_id) DO UPDATE SET templates=excluded.templates,
                    template_count=excluded.template_count,last_camera=excluded.last_camera,
                    last_timestamp=excluded.last_timestamp,last_bbox=excluded.last_bbox""",
                    (gid, anchor.tobytes(), np.stack(gallery).astype("<f4").tobytes(), len(gallery),
                     owner["created_at"], camera, stamp, box, owner["confidence"]))
                if owner["track_only"]:
                    con.execute("DELETE FROM track_identities WHERE global_id=?", (gid,))
                return True

    def track_appearances(self, since=0., limit=-1, *, include_linked=True):
        """Load reference packets for surviving owners; a long-visible person's clean crop can be old."""
        with self._lock:
            rows = self._db().execute("""SELECT COALESCE(r.canonical,a.global_id),a.camera_id,a.captured_at,a.views
                FROM track_appearances a JOIN live_people p USING(global_id)
                LEFT JOIN track_reference_links r ON r.alias=a.global_id
                WHERE a.captured_at>=? AND (? OR r.alias IS NULL) ORDER BY a.captured_at DESC LIMIT ?""",
                (since, include_linked, limit)).fetchall()
        return [(row[0], row[1], row[2], np.frombuffer(row[3], dtype="<f4").reshape(3,self.vector_dim))
                for row in rows]

    def recent_track_locations(self, since):
        """Last real per-camera sighting for each number in a short restart window."""
        with self._lock:
            con = self._db()
            rows = con.execute("""SELECT COALESCE(r.canonical,s.global_id),s.camera_id,s.timestamp,s.bbox
                FROM track_sightings s LEFT JOIN track_reference_links r ON r.alias=s.global_id
                WHERE s.timestamp>=? ORDER BY s.timestamp""", (since,)).fetchall()
        return {(gid, camera): (stamp, json.loads(box)) for gid, camera, stamp, box in rows if box}

    def link_track_reference(self, alias, canonical):
        """Use both reference views for matching. Keep original numbered sightings intact."""
        if not all(isinstance(g, str) and _GID.fullmatch(g) for g in (alias, canonical)):
            raise ValueError("Expected two tracking numbers.")
        if int(canonical[1:]) >= int(alias[1:]):
            raise ValueError("A verified recovery must restore an earlier tracking number.")
        with self._lock:
            con = self._db()
            with con:
                if not all(self.lookup(g) for g in (alias, canonical)):
                    raise ValueError("Both tracking numbers must still exist.")
                parent = con.execute("SELECT canonical FROM track_reference_links WHERE alias=?", (canonical,)).fetchone()
                canonical = parent[0] if parent else canonical
                old = con.execute("SELECT canonical FROM track_reference_links WHERE alias=?", (alias,)).fetchone()
                if old and old[0] != canonical:
                    raise ValueError("This reference is already linked to another number.")
                con.execute("UPDATE track_reference_links SET canonical=? WHERE canonical=?", (canonical, alias))
                con.execute("INSERT OR IGNORE INTO track_reference_links VALUES (?,?)", (alias, canonical))

    def begin_track_retention(self, now, ttl_seconds=None, *, existing_policy="grace") -> None:
        """Seed existing IDs once per retention interval, including after an upgrade."""
        now = self._number(now, "Retention start", minimum=0)
        ttl = self._number(self.retention if ttl_seconds is None else ttl_seconds, "Retention interval", minimum=0)
        if ttl == 0 or existing_policy not in {"grace", "immediate", "observed_only"}:
            raise ValueError("Invalid identity retention policy.")
        with self._lock:
            con = self._db()
            with con:
                policy = dict(con.execute("SELECT key, value FROM metadata WHERE key IN "
                                          "('track_retention_started','track_retention_seconds')"))
                # The original thirty-minute policy stored only its activation time.
                if "track_retention_started" in policy and float(policy.get("track_retention_seconds", 1800)) == ttl:
                    return
                con.execute("DELETE FROM initial_retention")
                if existing_policy != "immediate":
                    floor = now + ttl if existing_policy == "grace" else None
                    con.execute("INSERT INTO initial_retention SELECT global_id,? FROM live_people", (floor,))
                con.executemany("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)",
                                (("track_retention_started", str(now)), ("track_retention_seconds", str(ttl))))

    def expire_tracks(self, now, ttl_seconds=None, active_ids=(), *, queue_cleanup=False) -> set[str]:
        """Delete timed-out profiles, appearance vectors and visits in one commit."""
        now = self._number(now, "Expiry clock", minimum=0)
        ttl = self._number(self.retention if ttl_seconds is None else ttl_seconds, "Retention interval", minimum=0)
        if ttl == 0:
            raise ValueError("Retention interval must be positive.")
        active = set(active_ids)
        with self._lock:
            con = self._db()
            with con:
                if not con.execute("SELECT 1 FROM metadata WHERE key='track_retention_started'").fetchone():
                    raise IdentityStoreError("Initialize the retention policy before expiring identities.")
                expired = {row[0] for row in con.execute("""
                    SELECT p.global_id FROM live_people p WHERE p.last_timestamp<=?
                    AND NOT EXISTS (SELECT 1 FROM initial_retention r WHERE r.global_id=p.global_id
                                    AND (r.not_before IS NULL OR r.not_before>?))
                    """, (now - ttl, now)) if row[0] not in active}
                if queue_cleanup:
                    con.executemany("INSERT OR IGNORE INTO pending_expirations VALUES (?)",
                                    ((gid,) for gid in expired))
                # If a canonical number expires before an alias, its views must
                # not return as independent candidates after the next restart.
                for gid in expired:
                    con.execute("""DELETE FROM track_appearances WHERE global_id IN
                        (SELECT alias FROM track_reference_links WHERE canonical=?)""", (gid,))
                    con.execute("DELETE FROM track_reference_links WHERE alias=? OR canonical=?", (gid,gid))
                for table in ("sightings", "track_sightings", "track_appearances", "initial_retention",
                              "identities", "track_identities"):
                    con.executemany(f"DELETE FROM {table} WHERE global_id=?", ((gid,) for gid in expired))
            return expired

    def can_recover_track(self, gid, now) -> bool:
        """Apply the expiry boundary to matches even between two catalogue sweeps."""
        now = self._number(now, "Recovery clock", minimum=0)
        with self._lock:
            row = self._db().execute("""
                SELECT 1 FROM live_people p WHERE p.global_id=? AND (p.last_timestamp>? OR EXISTS (
                    SELECT 1 FROM initial_retention r WHERE r.global_id=p.global_id
                    AND (r.not_before IS NULL OR r.not_before>?)))
                """, (gid, now - self.retention, now)).fetchone()
            return row is not None

    def pending_expirations(self, limit=128) -> list[str]:
        """Numbers whose downstream data still needs cleanup after catalogue expiry."""
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("Expiry batch limit must be between 1 and 10000.")
        with self._lock:
            return [row[0] for row in self._db().execute(
                "SELECT global_id FROM pending_expirations ORDER BY rowid LIMIT ?", (limit,))]

    def ack_expirations(self, gids) -> None:
        with self._lock:
            con = self._db()
            with con:
                con.executemany("DELETE FROM pending_expirations WHERE global_id=?", ((gid,) for gid in gids))

    def _existing(self, gid: str) -> dict:
        if not isinstance(gid, str) or not _GID.fullmatch(gid):
            raise ValueError("Only confirmed Global IDs can be saved.")
        row = self._db().execute("SELECT * FROM identities WHERE global_id=?", (gid,)).fetchone()
        if row is None:
            raise ValueError("The confirmed Global ID is not in this catalogue.")
        return self._decode(row)

    def update_identity(self, gid: str, templates: Any, last_seen: dict) -> None:
        location = self._location(last_seen)
        with self._lock:
            con = self._db()
            old = self._existing(gid)
            gallery = self._templates(old["anchor"], templates)
            if location["timestamp"] < old["last_timestamp"]:
                location = old["last_seen"]
            with con:
                con.execute("""UPDATE identities SET templates=?, template_count=?, last_camera=?,
                               last_timestamp=?, last_bbox=? WHERE global_id=?""",
                            (np.stack(gallery).astype("<f4").tobytes(), len(gallery), location["camera_id"],
                             location["timestamp"], self._box_json(location["bbox"]), gid))

    @staticmethod
    def _track_key(key: Any) -> str:
        def valid(value, depth=0):
            if depth > 4:
                return False
            if value is None or isinstance(value, bool):
                return True
            if isinstance(value, (int, float)):
                return math.isfinite(value)
            if isinstance(value, str):
                return len(value) <= 256 and not any(ord(c) < 32 for c in value)
            return isinstance(value, (list, tuple)) and len(value) <= 16 and all(valid(v, depth + 1) for v in value)
        if not valid(key):
            raise ValueError("A sighting track key must contain bounded JSON values.")
        return json.dumps(key, allow_nan=False, separators=(",", ":"))

    def record_sighting(self, gid: str, key: Any, camera_id: str, timestamp: float,
                        bbox: Any, confidence: float | None = None) -> None:
        location = self._location({"camera_id": camera_id, "timestamp": timestamp, "bbox": bbox})
        track_key = self._track_key(key)
        if confidence is not None:
            confidence = self._number(confidence, "Identity similarity", minimum=0, maximum=1)
        with self._lock:
            con = self._db()
            old = self._existing(gid)
            with con:
                con.execute("""INSERT OR IGNORE INTO sightings
                               (global_id,track_key,camera_id,timestamp,bbox,confidence) VALUES (?,?,?,?,?,?)""",
                            (gid, track_key, camera_id, location["timestamp"], self._box_json(location["bbox"]), confidence))
                if location["timestamp"] >= old["last_timestamp"]:
                    con.execute("""UPDATE identities SET last_camera=?,last_timestamp=?,last_bbox=?,confidence=?
                                   WHERE global_id=?""", (camera_id, location["timestamp"],
                                   self._box_json(location["bbox"]), confidence, gid))

    def people(self, query: str = "") -> list[dict]:
        if not isinstance(query, str):
            raise ValueError("A Global ID search must be text.")
        needle = query.strip().casefold()
        with self._lock:
            rows = self._db().execute("""SELECT global_id,created_at,last_camera,last_timestamp,last_bbox,confidence
                                      FROM live_people ORDER BY global_id""")
            result = []
            for row in rows:
                gid = row["global_id"]
                if needle and needle not in gid.casefold():
                    continue
                result.append(self._person(row))
            return sorted(result, key=lambda person: int(person["global_id"][1:]))

    def lookup(self, gid: str) -> dict | None:
        with self._lock:
            if not isinstance(gid, str) or not _GID.fullmatch(gid):
                return None
            row = self._db().execute("SELECT * FROM live_people WHERE global_id=?", (gid,)).fetchone()
            return self._person(row) if row is not None else None

    def history(self, gid: str, limit: int = 200) -> list[dict]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("History limit must be between 1 and 10000.")
        with self._lock:
            if self.lookup(gid) is None:
                return []
            rows = self._db().execute("""
                SELECT camera_id,timestamp,bbox,confidence,event_id FROM sightings WHERE global_id=?
                UNION ALL SELECT camera_id,timestamp,bbox,NULL,rowid FROM track_sightings WHERE global_id=?
                ORDER BY timestamp DESC,event_id DESC LIMIT ?""", (gid, gid, limit))
            return [{"camera_id": row["camera_id"], "timestamp": row["timestamp"],
                     "bbox": json.loads(row["bbox"]) if row["bbox"] else None,
                     "confidence": row["confidence"]} for row in rows]

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._con is not None:
                self._con.close()
                self._con = None
            if self._lease is not None:
                self._lease.close()
                self._lease = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
