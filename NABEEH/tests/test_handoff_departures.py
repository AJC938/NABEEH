from types import SimpleNamespace

import numpy as np
import pytest

from src.live.handoff_match import HandoffGallery


def vectors(cosine):
    bank = np.zeros((3, 1024), np.float32)
    bank[:, 0], bank[:, 1] = cosine, np.sqrt(1 - cosine**2)
    return bank


def labels(*items):
    return {raw: {"global_id": gid, "segment": key} for raw, gid, key in items}


def detections(rows):
    return [SimpleNamespace(cls="person", conf=.92, track_id=raw, box=(100*raw, 3, 100*raw+60, 180))
            for raw in rows]


def walk(*, source=.903, historical=.956, extra=None, duration=.8, arrival=11., timing="after",
         coexist=False, blocked_transition=False, late=False):
    assoc = {"camera_relationships": {"A": {"B": "overlapping"}}}
    if blocked_transition:
        assoc["transitions"] = {"A": [], "B": []}
    g = HandoffGallery(["A", "B"], {"recovery_seconds": 2., "association": assoc})
    g.restore([("P001", "B", 1., vectors(historical))], 0.)
    old = labels((1, "P023", "source"))
    if extra is not None:
        old.update(labels((2, "P022", "peer")))
    if coexist:
        old.update(labels((3, "P001", "known-peer")))
    g.observe("A", 10., old, detections(old))
    g.observe("A", 10.+duration, old, detections(old))
    g.collect([("A", "source", 10.+duration, vectors(source))])
    if extra is not None:
        g.collect([("A", "peer", 10.+duration, vectors(extra))])
    retained = labels((3, "P001", "known-peer")) if coexist else {}
    if timing == "after":
        g.observe("A", 10.+duration+.1, retained, detections(retained))
        g.observe("A", 10.+duration+.3, retained, detections(retained))
    target = labels((4, "P030" if late else None, "incoming"))
    if late:
        target[4]["retry_appearance"] = True
    g.observe("B", arrival, target, detections(target))
    g.collect([("B", "incoming", arrival, vectors(1.))])
    return g, target


def choose(g, rows, stamp, raw=4):
    callback = g.callback("B", stamp, detections(rows), rows, lambda: stamp)
    item = rows[raw]
    return callback("B", item["segment"], g.entries[item["segment"]].first, stamp, set())


@pytest.mark.parametrize("late", [False, True])
def test_observed_departure_with_realistic_score_gap_resolves_older_unattached_lookalike(late):
    g, rows = walk(late=late)
    assert choose(g, rows, 11.2) == "P023"


def test_source_release_retries_a_late_fallback_even_if_no_new_encoded_packet_arrived():
    g, rows = walk(timing="before", arrival=10.6, late=True)
    assert g.needs_late_check("incoming")
    assert choose(g, rows, 10.85) is False
    g.observe("A", 10.9, {})
    assert not g.needs_late_check("incoming")
    g.observe("A", 11.1, {})
    assert g.needs_late_check("incoming")
    assert choose(g, rows, 11.15) == "P023"


@pytest.mark.parametrize("options", [
    {"source": .879, "historical": .91}, {"duration": .2}, {"timing": "before"},
    {"extra": .89}, {"arrival": 9.0}, {"arrival": 23.}, {"coexist": True},
])
def test_departure_priority_fails_closed_without_unambiguous_temporal_and_appearance_evidence(options):
    g, rows = walk(**options)
    assert not choose(g, rows, max(options.get("arrival", 11.), 11.)+.1)


def test_stronger_historical_reference_or_invalid_route_cannot_be_overridden():
    g, rows = walk(source=.90, historical=.99)
    assert choose(g, rows, 11.2) == "P001"
    g, rows = walk(blocked_transition=True)
    assert choose(g, rows, 11.2) != "P023"


def test_reacquired_source_new_connection_and_competing_destination_block_the_priority():
    g, rows = walk()
    g.observe("A", 11.15, labels((7, "P023", "returned")))
    assert choose(g, rows, 11.2) is False
    g, rows = walk()
    g.departures.begin_frame("A", 11.12, ("session", 1))
    g.departures.begin_frame("A", 11.15, ("session", 2))
    assert choose(g, rows, 11.2) is False
    g, rows = walk()
    rows.update(labels((5, None, "rival")))
    g.observe("B", 11.1, rows, detections(rows))
    g.collect([("B", "rival", 11.1, vectors(1.))])
    assert all(not choose(g, rows, 11.2, raw) for raw in rows)


def test_recent_unconfirmed_replacement_at_source_location_does_not_count_as_a_departure():
    g, rows = walk(timing="before")
    replacement = labels((1, None, "new-raw"))
    g.observe("A", 10.9, replacement, detections(replacement))
    g.observe("A", 11.1, replacement, detections(replacement))
    assert not choose(g, rows, 11.2)
