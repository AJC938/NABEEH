"""Incremental DIFFER evidence for continuously observed clean local tracks."""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from .global_identity import Evidence


@dataclass
class Continuity:
    since: float | None = None
    last_clean: float = float("-inf")
    interrupted: float = float("-inf")
    last_used: float = float("-inf")
    last_attempt: float = float("-inf")
    views: list = field(default_factory=list)

    def interrupt(self, timestamp):
        self.interrupted = max(self.interrupted, timestamp)
        self.since = None
        self.views.clear()

    def observe_clean(self, timestamp, max_gap):
        if timestamp <= self.interrupted or timestamp <= self.last_clean:
            return
        if self.since is None or timestamp - self.last_clean > max_gap:
            self.since = timestamp
            self.views.clear()
        self.last_clean = timestamp


@dataclass
class Participant:
    segment: object
    since: float
    required: int


class IncrementalCohort:
    """One round-robin group, one newest crop in flight, one joint decision."""

    def __init__(self, window, max_gap, minimum, maximum, limit, coherence, arrival_window):
        if not (0 < max_gap <= 1 and 3 <= minimum <= maximum <= 12 and limit >= 1
                and math.isfinite(coherence) and -1 <= coherence <= 1):
            raise ValueError("Invalid continuous appearance verification settings.")
        self.window, self.max_gap = window, max_gap
        self.minimum, self.maximum, self.limit = minimum, maximum, limit
        self.coherence = coherence
        self.arrival_window = arrival_window
        self.members = deque()
        self.began = float("-inf")

    def live(self, segment, since, now, current, last_input):
        return (current.get(segment.key) is segment and since is not None
                and segment.continuity.since == since and not segment.blocked
                and segment.last_seen == last_input.get(segment.key[0])
                and 0 <= now - segment.last_seen <= self.max_gap
                and 0 <= now - segment.continuity.last_clean <= self.max_gap)

    def complete(self, ticket, vector, now, ttl, current, last_input):
        """Bind a single computed vector to its original picture and continuity."""
        member, (timestamp, _, box) = ticket
        segment = member.segment
        if not self.live(segment, member.since, now, current, last_input):
            return
        if not 0 <= now - timestamp <= ttl:
            segment.expired_encodings += 1
            return
        vector = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vector.astype(np.float64)))
        if vector.ndim != 1 or not np.isfinite(norm) or norm <= 1e-9:
            raise ValueError("The encoded view must contain a finite appearance vector.")
        vector = vector / norm
        support = segment.continuity
        # All rolling views, including the fresh terminal view, must agree.
        # A mixed set cannot pass via a matching subset that omits the newest.
        support.views = [v for v in support.views if now - v[0] <= self.window]
        if any(float(v[1] @ vector) + 1e-6 < self.coherence for v in support.views):
            # A contradictory fresh view also suspends an existing displayed
            # identity. Re-establish continuity before considering another label.
            support.interrupt(timestamp)
            return
        support.views.append((timestamp, vector.copy(), box))
        del support.views[:-self.maximum]
        segment.expired_encodings = 0

    def plan(self, current, last_input, ready, coordinator, awaiting, now, ttl, offset, refresh):
        self.members = deque(m for m in self.members
                             if self.live(m.segment, m.since, now, current, last_input))
        if self.members and now - self.began >= self.window:
            # If this many simultaneous people exceed the hardware budget,
            # also give the next waiting group time on the encoder.
            self.members.clear()
        if not self.members:
            self.began = now
        members = {m.segment.key for m in self.members}
        for segment in ready:
            if len(self.members) >= self.limit:
                break
            since = segment.continuity.since
            if (segment.key in members or segment.key in awaiting or segment.first_seen > self.began + self.arrival_window
                    or not self.live(segment, since, now, current, last_input)
                    or not segment.crops or segment.crops[-1][0] < since):
                continue
            prior = coordinator.decision(segment.key)
            count = self.maximum if prior and prior.global_id is None and prior.state != "PENDING" else self.minimum
            self.members.append(Participant(segment, since, count))
            segment.encoding_target = count
            segment.last_embedding = now
            segment.version += 1
        if not self.members:
            return None

        complete = {}
        for member in self.members:
            support = member.segment.continuity
            support.views = [v for v in support.views if now - v[0] <= self.window]
            views = support.views[-member.required:]
            if (len(views) == member.required and views[-1][0] > support.last_used
                    and 0 <= now - views[-1][0] <= ttl):
                complete[member.segment.key] = views
        if len(complete) == len(self.members):
            for member in self.members:
                segment = member.segment
                views = complete[segment.key]
                latest, _, box = views[-1]
                evidence = Evidence(segment.key, latest + offset, np.stack([v[1] for v in views]),
                                    segment.version, box, allow_new=not segment.recovery_only,
                                    capture_times=tuple(v[0] + offset for v in views))
                awaiting[segment.key] = (evidence, min(latest + ttl, views[0][0] + self.window),
                                         member.since, frozenset(complete))
                segment.continuity.last_used = latest
                segment.next_embedding = now + refresh
            self.members.clear()
            return None
        for _ in range(len(self.members)):
            member = self.members[0]
            self.members.rotate(-1)
            segment = member.segment
            if segment.key in complete or not segment.crops:
                continue
            crop = segment.crops[-1]
            support = segment.continuity
            if (crop[0] < member.since or crop[0] <= support.last_attempt
                    or crop[0] > support.last_clean or now - crop[0] > ttl):
                continue
            support.last_attempt = crop[0]
            return member, crop
        return None
