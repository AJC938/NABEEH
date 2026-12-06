"""Search log: every search, what the system suggested, and the operator's decision.

The decisions give the false-match numbers for the report, and later let live matching
(Phase 5) watch for people from searches.
"""
import sqlite3
import time

import numpy as np

from src.search.gallery import Match

DECISIONS = ("confirmed", "rejected")


def save_search(con: sqlite3.Connection, kind: str, query: str, vector: np.ndarray,
                matches: list[Match], query_en: str | None = None) -> int:
    """Store a search and its ranked results. Returns the search id.

    kind: photo | text | voice. query: photo path or the Arabic text / transcript.
    query_en: the English translation that was searched (text / voice).
    """
    cur = con.execute(
        "INSERT INTO searches (created_utc, kind, query, query_en, query_vector) VALUES (?, ?, ?, ?, ?)",
        (time.time(), kind, query, query_en, vector.astype(np.float32).tobytes()))
    search_id = cur.lastrowid
    con.executemany(
        """INSERT INTO search_results (search_id, rank, camera_id, person_id, track_id, score, t_start, t_end)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        [(search_id, i + 1, m.camera_id, m.person_id, m.track_id, m.score, m.t_start, m.t_end)
         for i, m in enumerate(matches)])
    con.commit()
    return search_id


def set_query(con: sqlite3.Connection, search_id: int, query: str) -> None:
    """Update where the query is stored (e.g. the saved photo path, known after the id)."""
    con.execute("UPDATE searches SET query = ? WHERE search_id = ?", (query, search_id))
    con.commit()


def set_decision(con: sqlite3.Connection, search_id: int, rank: int, decision: str | None) -> None:
    """Record the operator's decision on one result (None = undo)."""
    if decision is not None and decision not in DECISIONS:
        raise ValueError(decision)
    # SQLite records the previous and next values in operator_decision_history.
    with con:
        con.execute("""UPDATE search_results SET decision = ?, decided_utc = ?
            WHERE search_id = ? AND rank = ? AND decision IS NOT ?""",
            (decision, time.time() if decision else None, search_id, rank, decision))


def get_search(con: sqlite3.Connection, search_id: int) -> dict | None:
    row = con.execute("SELECT kind, query, query_en FROM searches WHERE search_id = ?", (search_id,)).fetchone()
    return dict(zip(["kind", "query", "query_en"], row)) if row else None


def results(con: sqlite3.Connection, search_id: int) -> list[dict]:
    """The stored results of one search, best first."""
    cols = ["rank", "camera_id", "person_id", "track_id", "score", "t_start", "t_end", "decision"]
    rows = con.execute(f"SELECT {', '.join(cols)} FROM search_results WHERE search_id = ? ORDER BY rank",
                       (search_id,)).fetchall()
    return [dict(zip(cols, r)) for r in rows]


def recent(con: sqlite3.Connection, n: int = 20) -> list[tuple]:
    """Latest decisions: (search_id, kind, created_utc, rank, camera_id, person_id, score, decision)."""
    return con.execute(
        """SELECT s.search_id, s.kind, s.created_utc, r.rank, r.camera_id, r.person_id,
                  ROUND(r.score, 3), r.decision
           FROM searches s JOIN search_results r USING (search_id)
           ORDER BY s.search_id DESC, r.rank LIMIT ?""", (n,)).fetchall()
