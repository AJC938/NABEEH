"""Alerts: the one way every feature raises an alert.

A feature calls `send_alert(...)` at every replay step while its condition holds (e.g. "this zone
is crowded"). The AlertManager turns those reports into alerts for the operator:
- minimum duration: the condition must be reported at every step for `min_duration_s` before an
  alert is raised; shorter episodes are dropped,
- one alert per episode: while the condition keeps being reported, the same alert grows
  (t_end, highest severity, latest details),
- cooldown: a report for the same feature + camera + subject within `cooldown_s` after the alert's
  last report extends that alert instead of raising a new one (a flickering condition gives one
  alert, not many); later reports start a new alert,
- the operator's confirm / reject decision is stored with the alert (false-alarm numbers).
Rules per feature live in config/thresholds.yaml `alerts`.
"""
import json
import sqlite3
import time
from dataclasses import dataclass

SEVERITIES = ("low", "medium", "high")
DECISIONS = ("confirmed", "rejected")
COLUMNS = ("alert_id", "feature", "camera_id", "subject", "severity",
           "t_start", "t_raised", "t_end", "details", "decision")

Key = tuple[str, str, str]   # (feature, camera_id, subject)


@dataclass
class _Episode:
    """Consecutive reports for one key; becomes an alert once it lasted long enough."""
    t_start: float
    t_last: float
    severity: str
    details: dict
    alert_id: int | None = None   # set once the alert is raised
    holding: bool = True          # reported at the latest step


class AlertManager:
    """Turns per-step condition reports into rows of the `alerts` table."""

    def __init__(self, con: sqlite3.Connection, rules: dict[str, dict], *, on_raised=None):
        self.con = con
        self.rules = rules    # feature -> {min_duration_s, cooldown_s}
        self._episodes: dict[Key, _Episode] = {}
        self._reported: set[Key] = set()
        self.on_raised = on_raised
        self.evidence_error = None

    def send_alert(self, now: float, feature: str, camera_id: str, subject: str,
                   severity: str, details: dict | None = None) -> int | None:
        """Report that `feature`'s condition holds for `subject` (a zone or person) at time `now`.

        Call it at every step while the condition holds. Returns the alert id once the alert is
        raised (None while the condition is still shorter than the minimum duration).
        """
        if severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
        rule = self._rule(feature)
        key = (feature, camera_id, subject)
        self._reported.add(key)
        ep = self._episodes.get(key)
        if ep is not None and not ep.holding and now - ep.t_last > rule["cooldown_s"]:
            ep = None                                   # cooldown over: this is a new alert
        if ep is None:
            ep = self._episodes[key] = _Episode(now, now, severity, details or {})
        else:
            ep.t_last, ep.holding = now, True
            ep.severity = max(ep.severity, severity, key=SEVERITIES.index)
            ep.details = details or {}

        if ep.alert_id is not None:
            self.con.execute("UPDATE alerts SET t_end = ?, severity = ?, details = ? WHERE alert_id = ?",
                             (now, ep.severity, _json(ep.details), ep.alert_id))
        elif now - ep.t_start >= rule["min_duration_s"] - 1e-9:
            ep.alert_id = self.con.execute(
                """INSERT INTO alerts (feature, camera_id, subject, severity, t_start, t_raised, t_end, details)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (feature, camera_id, subject, ep.severity, ep.t_start, now, now, _json(ep.details))).lastrowid
            if self.on_raised is not None:
                try:
                    self.on_raised(ep.alert_id, {"feature": feature, "camera_id": camera_id,
                        "subject": subject, "t_start": ep.t_start, "t_raised": now,
                        "details": ep.details})
                except Exception:
                    # Evidence is optional; an encoding failure must not erase
                    # or roll back the operator's newly raised alert.
                    self.evidence_error = "The alert screenshot could not be saved."
        return ep.alert_id

    def end_step(self, now: float) -> None:
        """Call after all features were updated for `now`: conditions not reported have ended."""
        for key, ep in list(self._episodes.items()):
            if key in self._reported:
                continue
            ep.holding = False
            if ep.alert_id is None or now - ep.t_last > self._rule(key[0])["cooldown_s"]:
                del self._episodes[key]    # too short to alert, or cooldown over
        self._reported.clear()
        self.con.commit()

    def _rule(self, feature: str) -> dict:
        if feature not in self.rules:
            raise KeyError(f"No alert rule for feature '{feature}': add it to config/thresholds.yaml `alerts`")
        return self.rules[feature]


def _json(details: dict) -> str:
    return json.dumps(details, default=float)    # numpy numbers -> plain floats


def _filter(cameras: list[str] | None, features: list[str] | None) -> tuple[str, list]:
    """WHERE clause for 'these cameras and these features' (None = all, [] = none)."""
    parts, args = ["1 = 1"], []
    for col, values in (("camera_id", cameras), ("feature", features)):
        if values is not None:
            parts.append(f"{col} IN ({', '.join('?' * len(values))})" if values else "0 = 1")
            args += values
    return " AND ".join(parts), args


def list_alerts(con: sqlite3.Connection, cameras: list[str] | None = None,
                features: list[str] | None = None) -> list[dict]:
    """Stored alerts in the order they were raised (details parsed from JSON)."""
    where, args = _filter(cameras, features)
    rows = con.execute(f"SELECT {', '.join(COLUMNS)} FROM alerts WHERE {where} ORDER BY t_raised, alert_id",
                       args).fetchall()
    out = [dict(zip(COLUMNS, r)) for r in rows]
    for a in out:
        a["details"] = json.loads(a["details"]) if a["details"] else {}
    return out


def count_decided(con: sqlite3.Connection, cameras: list[str] | None = None,
                  features: list[str] | None = None) -> int:
    """How many of these alerts the operator already confirmed or rejected."""
    where, args = _filter(cameras, features)
    return con.execute(f"SELECT COUNT(*) FROM alerts WHERE {where} AND decision IS NOT NULL", args).fetchone()[0]


def clear_alerts(con: sqlite3.Connection, cameras: list[str] | None, features: list[str] | None) -> int:
    """Delete these alerts (before replaying them). Returns how many were deleted."""
    where, args = _filter(cameras, features)
    n = con.execute(f"DELETE FROM alerts WHERE decision IS NULL AND {where}", args).rowcount
    con.commit()
    return n


def set_decision(con: sqlite3.Connection, alert_id: int, decision: str | None) -> None:
    """Record the operator's decision on an alert (None = undo)."""
    if decision is not None and decision not in DECISIONS:
        raise ValueError(decision)
    con.execute("UPDATE alerts SET decision = ?, decided_utc = ? WHERE alert_id = ?",
                (decision, time.time() if decision else None, alert_id))
    con.commit()
