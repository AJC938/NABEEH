"""Checks of the alert rules: minimum duration, cooldown, severity, decisions.

Usage: python -m tests.test_alerts      (plain asserts; also runs under pytest)
Uses an in-memory database; data/tracks.db is not touched.
"""
import sqlite3

from src.alerts.alerts import AlertManager, clear_alerts, count_decided, list_alerts, set_decision
from src.pipeline import db

RULES = {"demo": {"min_duration_s": 3, "cooldown_s": 5}}


def new_manager(rules: dict = RULES) -> tuple[sqlite3.Connection, AlertManager]:
    con = sqlite3.connect(":memory:")
    db.prepare(con)
    return con, AlertManager(con, rules)


def simulate(reports: dict[str, dict[int, str]], t_to: int, rules: dict = RULES) -> list[dict]:
    """Step a 1 s clock from 0 to t_to. reports: subject -> {step time: severity reported then}."""
    con, m = new_manager(rules)
    for now in range(t_to + 1):
        for subject, times in reports.items():
            if now in times:
                m.send_alert(float(now), "demo", "cam01", subject, times[now], {"at": now})
        m.end_step(float(now))
    return list_alerts(con)


def held(t_from: int, t_to: int, severity: str = "high") -> dict[int, str]:
    """The condition is reported at every step from t_from to t_to."""
    return {t: severity for t in range(t_from, t_to + 1)}


def test_short_condition_gives_no_alert():
    assert simulate({"z": held(0, 2)}, 10) == []            # lasted 2 s < 3 s


def test_alert_after_min_duration():
    [a] = simulate({"z": held(0, 6)}, 10)
    assert (a["t_start"], a["t_raised"], a["t_end"]) == (0, 3, 6)
    assert a["details"] == {"at": 6} and a["subject"] == "z" and a["decision"] is None


def test_gap_restarts_min_duration():
    [a] = simulate({"z": {**held(0, 1), **held(3, 6)}}, 10)  # missing at t=2: start again at 3
    assert (a["t_start"], a["t_raised"], a["t_end"]) == (3, 6, 6)


def test_report_within_cooldown_extends_alert():
    [a] = simulate({"z": {**held(0, 4), **held(9, 10)}}, 20)  # back 5 s after the last report
    assert (a["t_start"], a["t_raised"], a["t_end"]) == (0, 3, 10)


def test_after_cooldown_a_new_alert():
    first, second = simulate({"z": {**held(0, 4), **held(10, 13)}}, 20)   # back after 6 s
    assert (first["t_end"], second["t_start"], second["t_raised"]) == (4, 10, 13)
    assert len(simulate({"z": {**held(0, 4), **held(10, 11)}}, 20)) == 1   # new episode too short


def test_severity_is_highest_reached():
    [a] = simulate({"z": {**held(0, 2, "low"), **held(3, 4, "high"), **held(5, 6, "medium")}}, 10)
    assert a["severity"] == "high"


def test_subjects_are_independent():
    [a] = simulate({"a": held(0, 4), "b": held(2, 3)}, 10)
    assert a["subject"] == "a"


def test_zero_duration_and_cooldown():
    rules = {"demo": {"min_duration_s": 0, "cooldown_s": 0}}
    [a] = simulate({"z": held(0, 5)}, 10, rules)              # continuous = one alert, even with no cooldown
    assert (a["t_start"], a["t_raised"], a["t_end"]) == (0, 0, 5)
    assert len(simulate({"z": {**held(0, 1), **held(3, 3)}}, 10, rules)) == 2


def test_bad_input_is_refused():
    _, m = new_manager()
    for call, error in ((lambda: m.send_alert(0.0, "other", "cam01", "z", "high"), KeyError),
                        (lambda: m.send_alert(0.0, "demo", "cam01", "z", "urgent"), ValueError)):
        try:
            call()
        except error:
            continue
        raise AssertionError(f"expected {error.__name__}")


def test_decisions_and_clearing():
    con, m = new_manager({"demo": {"min_duration_s": 0, "cooldown_s": 0}})
    for cam in ("cam01", "cam02"):
        m.send_alert(0.0, "demo", cam, "z", "low")
    m.end_step(0.0)
    first, second = (a["alert_id"] for a in list_alerts(con))
    set_decision(con, first, "confirmed")
    assert count_decided(con) == 1 and count_decided(con, ["cam02"]) == 0
    set_decision(con, first, None)                            # undo
    assert count_decided(con) == 0
    assert clear_alerts(con, ["cam01"], []) == 0              # no features = nothing
    assert clear_alerts(con, ["cam01"], ["demo"]) == 1
    assert [a["alert_id"] for a in list_alerts(con)] == [second]


def main() -> None:
    tests = [(name, f) for name, f in globals().items() if name.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"all {len(tests)} alert checks passed")


if __name__ == "__main__":
    main()
