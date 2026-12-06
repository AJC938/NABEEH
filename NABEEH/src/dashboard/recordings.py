"""Recording switches, recorded days and timestamped playback frames."""
from datetime import date, timedelta


def is_on(entry: dict) -> bool:
    """Is this camera's Recording switch on? (`entry` = its cameras.yaml entry)"""
    return bool(entry.get("recording"))


def switch(entry: dict, on: bool, today: date) -> None:
    """Turn a camera's Recording switch on or off (changes its cameras.yaml entry in place)."""
    periods = entry.setdefault("recorded", [])
    if on and not is_on(entry):
        periods.append([today.isoformat(), None])
    elif not on and is_on(entry) and periods and periods[-1][1] is None:
        periods[-1][1] = today.isoformat()
    if on:
        entry["recording"] = True
    else:
        entry.pop("recording", None)
    if not periods:
        entry.pop("recorded")


def days(entry: dict, today: date, clip_day: date | None = None) -> list[date]:
    """The days this camera has a recording, oldest first: every day its switch was on (up to
    today) and the day its stored clip is from."""
    found = {clip_day} if clip_day else set()
    for first, last in entry.get("recorded") or []:
        day, end = date.fromisoformat(str(first)), min(date.fromisoformat(str(last)) if last else today, today)
        while day <= end:
            found.add(day)
            day += timedelta(days=1)
    return sorted(found)


def frame_image(con, camera, key):
    """Owned BGR pixels of exactly one saved frame."""
    import cv2
    import numpy as np
    row = con.execute("SELECT jpeg FROM live_frames WHERE camera=? AND frame_key=?", (camera,key)).fetchone()
    if not row:
        return None
    return cv2.imdecode(np.frombuffer(row[0], np.uint8), cv2.IMREAD_COLOR)


def recorded_days(con, camera):
    return [date.fromisoformat(r[0]) for r in con.execute(
        "SELECT DISTINCT local_day FROM live_recorded_spans WHERE camera=? ORDER BY local_day", (camera,))]


def recorded_frames(con, camera, day):
    return con.execute("SELECT frame_key,t FROM live_frames WHERE camera=? AND local_day=? ORDER BY t,frame_key",
                       (camera,day.isoformat())).fetchall()


class ArchiveClock:
    """Seek by the decode timestamp stored with each image, scoped to one calendar day."""
    def __init__(self, con, camera, day):
        self.con, self.camera = con, camera
        self.day = day.isoformat() if day else ""
        self.intervals = con.execute("""SELECT first,last FROM live_recorded_spans
                                        WHERE camera=? AND local_day=? ORDER BY first""",
                                     (camera, self.day)).fetchall()
        self.start = self.intervals[0][0] if self.intervals else 0.
        self.end = self.intervals[-1][1] if self.intervals else self.start

    def interval_at(self, t):
        from bisect import bisect_right
        pos = bisect_right(self.intervals, (t, float("inf"))) - 1
        if pos >= 0 and self.intervals[pos][1] >= t:
            return self.intervals[pos]
        return None

    def time_of(self, key):
        row = self.con.execute("SELECT t FROM live_frames WHERE camera=? AND frame_key=?",(self.camera,key)).fetchone()
        return row[0] if row else self.start

    def frame_at(self, t):
        if self.interval_at(t) is None:
            return None
        row = self.con.execute("""SELECT frame_key FROM live_frames WHERE camera=? AND local_day=?
            AND t BETWEEN ? AND ? ORDER BY t DESC, frame_key DESC LIMIT 1""",
            (self.camera,self.day,t-1.0,t)).fetchone()
        return row[0] if row else None

    def frames_between(self, since, now):
        interval = self.interval_at(now)
        if not interval:
            return set()
        return {r[0] for r in self.con.execute("""SELECT frame_key FROM live_frames
            WHERE camera=? AND local_day=? AND boxes IS NOT NULL AND t>=? AND t>? AND t<=?""",
            (self.camera,self.day,interval[0],since,now))}

    def rows_between(self, since, now, cls):
        import json
        from src.pipeline.live_archive import frame_boxes
        interval = self.interval_at(now)
        if not interval or cls not in (None, "person"):
            return []
        rows = self.con.execute("""SELECT frame_key,t,boxes FROM live_frames
            WHERE camera=? AND local_day=? AND boxes IS NOT NULL AND t>=? AND t>? AND t<=? ORDER BY t""",
            (self.camera,self.day,interval[0],since,now))
        return [b for k,t,boxes in rows for b in frame_boxes(self.camera,k,t,json.loads(boxes))]

    def current_boxes(self, t, cls):
        key = self.frame_at(t)
        if key is None or cls not in (None,"person"):
            return []
        import json
        from src.pipeline.live_archive import frame_boxes
        row = self.con.execute("SELECT t,boxes FROM live_frames WHERE frame_key=?", (key,)).fetchone()
        return frame_boxes(self.camera,key,row[0],json.loads(row[1]) if row[1] else [])


def alert_frames(con, camera, start, end):
    return con.execute("""SELECT frame_key,t FROM live_frames WHERE camera=?
                          AND t BETWEEN ? AND ? ORDER BY t""", (camera,start,end)).fetchall()


def alert_boxes(con, camera, key):
    import json
    from src.pipeline.live_archive import frame_boxes
    row = con.execute("SELECT t,boxes FROM live_frames WHERE camera=? AND frame_key=?", (camera,key)).fetchone()
    boxes = frame_boxes(camera,key,row[0],json.loads(row[1])) if row and row[1] else ()
    return [(b.person_id, b.x1, b.y1, b.x2, b.y2) for b in boxes]


def alert_rows(con, camera, key):
    """Preserve local encounter keys when an alert predates a confirmed Global ID."""
    import json
    row = con.execute("SELECT boxes FROM live_frames WHERE camera=? AND frame_key=?",
                      (camera, key)).fetchone()
    return json.loads(row[0]) if row and row[0] else []


def demo_alert_boxes(con, camera, idx):
    return con.execute("""SELECT COALESCE(k.stitched_id,k.track_id), d.x1,d.y1,d.x2,d.y2
        FROM detections d JOIN tracks k USING(camera_id,track_id)
        WHERE d.camera_id=? AND d.frame=? AND k.class='person'""",(camera,idx)).fetchall()
