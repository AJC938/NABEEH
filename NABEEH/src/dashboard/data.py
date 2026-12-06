"""Storage and camera access used by the dashboard pages."""
from contextlib import closing
from pathlib import Path
import sqlite3
import threading

from src import config
from src.alerts import alerts
from src.features.child import load_references
from src.features.view import load_clocks
from src.features.zones import load_zones
from src.dashboard import recordings
from src.pipeline import db
from src.pipeline.video_source import open_source
from src.search import backend as search

TH = config.load("thresholds")
DB_PATH = config.project_path(TH["pipeline"]["db_path"])
_schema_lock = threading.Lock()
_prepared = None
_settings_lock = threading.RLock()


def connect():
    """Open a short-lived connection; migrate once per database file in this process."""
    global _prepared
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=5)
    try:
        with _schema_lock:
            stat = DB_PATH.stat()
            identity = (DB_PATH, stat.st_dev, stat.st_ino)
            if _prepared != identity:
                con.execute("PRAGMA journal_mode=WAL")
                db.prepare(con)
                if not config.is_demo():
                    from src.pipeline.live_archive import ensure_schema
                    ensure_schema(con)
                con.commit()
                _prepared = identity
        return con
    except BaseException:
        con.close()
        raise


def results_version():
    with closing(connect()) as con:
        return tuple(con.execute("SELECT camera_id, frames, fps, seconds FROM runs ORDER BY camera_id"))


def db_version():
    stamps = []
    for path in (DB_PATH, Path(str(DB_PATH) + "-wal")):
        try:
            stamps.append(path.stat().st_mtime_ns)
        except FileNotFoundError:
            pass
    return max(stamps, default=0)


def alert_snapshot(con, alert_id):
    """Read the immutable event picture independently of full-video recording."""
    from src.pipeline.alert_evidence import read_snapshot
    return read_snapshot(con, alert_id)


def delete_alert_snapshot(alert_id: int) -> bool:
    """Delete this alert's stored screenshot and report whether it existed."""
    with closing(connect()) as con, con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='alert_snapshots'").fetchone():
            return False
        return con.execute("DELETE FROM alert_snapshots WHERE alert_id = ?", (alert_id,)).rowcount == 1


def site():
    return config.load("cameras")


def zones():
    return config.load("zones").get("zones") or {}


def edit_site(change):
    with _settings_lock:
        value = site()
        value.setdefault("cameras", {})
        change(value)
        for name in ("groups", "default_limits"):
            if not value.get(name):
                value.pop(name, None)
        config.save("cameras", value)


def edit_zones(change):
    with _settings_lock:
        value = zones()
        change(value)
        config.save_zones(value)


def open_video(camera_id):
    cam = site()["cameras"][camera_id]
    if "://" in cam["source"]:
        raise ValueError("Choose a recorded day for this camera.")
    return open_source(str(config.project_path(cam["source"])), cam.get("start_time", 0.0))


def runtime():
    from src.dashboard.sentry_live import runtime as live_runtime
    return live_runtime()


def settings_image(cam, source):
    if config.is_demo():
        from src.dashboard.common import video
        return video(cam).frame_at(0)
    sample = runtime().latest(cam)
    return None if sample is None else sample.image


def check_live_source(cam, entry):
    from src.dashboard.sentry_live import camera_spec
    spec = camera_spec(cam, entry)
    return spec.host, spec.port, spec.channel


def recheck_limits(features):
    if config.is_demo():
        from src.features.runner import run
        return run(None, features, None, True)
    from src.pipeline.live_archive import recheck_recorded_limits
    return recheck_recorded_limits()


def processed_cameras(con):
    return {row[0] for row in con.execute("SELECT camera_id FROM runs")}


def undecided_count(con):
    return con.execute("SELECT COUNT(*) FROM alerts WHERE decision IS NULL").fetchone()[0]


def new_alert_notifications(con, after_id):
    """Use the monotonic alert IDs so reviews and episode updates cannot mask a new entry."""
    if after_id is None:
        return con.execute("SELECT COALESCE(MAX(alert_id), 0) FROM alerts").fetchone()[0], []
    rows = con.execute("""
        SELECT alert_id, feature, camera_id, CASE WHEN feature = 'restricted_entry' THEN details END
        FROM alerts WHERE alert_id > ? ORDER BY alert_id
    """, (after_id,)).fetchall()
    return rows[-1][0] if rows else after_id, rows


def undecided_by_camera(con):
    return dict(con.execute("SELECT camera_id, COUNT(*) FROM alerts WHERE decision IS NULL GROUP BY camera_id"))


def recent_search_choices(con):
    return con.execute("SELECT search_id, kind, query, query_en FROM searches ORDER BY search_id DESC LIMIT 30").fetchall()


def bag_starts(con, cam):
    return dict(con.execute("SELECT track_id, t_start FROM tracks WHERE camera_id = ? AND class = 'bag'", (cam,)))
