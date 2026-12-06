"""Temporal fall evidence, local encounter isolation and freshness regressions."""
from copy import deepcopy
import math

import pytest

from src.live.fall_detection import (DEFAULTS, FallDetector, DIAGNOSTIC_STAGES,
    DIAGNOSTIC_REASONS, DIAGNOSTIC_CONDITIONS, DIAGNOSTIC_NUMBERS)


def person(posture="upright", *, track=1, segment="one", gid="P001"):
    points = [[0., 0., 0.] for _ in range(17)]
    poses = {
        "upright": ((200, 100), (220, 100), (200, 200), (220, 200), (200, 350), (220, 350)),
        "lying": ((230, 295), (230, 315), (330, 295), (330, 315), (450, 295), (450, 315)),
        "curled": ((230, 295), (230, 315), (330, 295), (330, 315), (330, 340), (350, 340)),
        "sitting": ((200, 210), (220, 210), (200, 280), (220, 280), (270, 350), (290, 350)),
        "bending": ((290, 205), (310, 205), (200, 200), (220, 200), (200, 350), (220, 350)),
    }
    for index, xy in zip((5, 6, 11, 12, 15, 16), poses[posture]):
        points[index] = [*xy, .95]
    box = (170., 60., 250., 370.) if posture == "upright" else (150., 190., 480., 370.)
    if posture in {"lying", "curled"}:
        box = (210., 270., 480., 360.)
    return {"track_id": track, "segment": segment, "global_id": gid,
            "state": "CONFIRMED", "confidence": .9, "bbox": box,
            "keypoints": tuple(tuple(p) for p in points)}


def frame(detector, timestamp, rows, *, camera="A", session="s1", sequence=None, now=None):
    return detector.update(camera, session, int(round(timestamp * 100)) if sequence is None else sequence,
                           timestamp, tuple(rows), (640, 480), now=timestamp if now is None else now)


def arm(detector, *, start=10., camera="A", row=None, session="s1"):
    row = person() if row is None else row
    for offset in (0., .2, .4):
        assert "fall" not in frame(detector, start + offset, [row], camera=camera, session=session)[0]


def confirm(detector, *, start=10.6, camera="A", row=None, session="s1"):
    row = person("lying") if row is None else row
    results = [frame(detector, start + offset, [row], camera=camera, session=session)[0]
               for offset in (0., .2, .4, .6, .8)]
    assert results[0]["fall"]["state"] == "suspected"
    assert results[-1]["fall"]["state"] == "confirmed"
    return results[-1]


@pytest.mark.parametrize("posture", ["lying", "curled"])
def test_requires_upright_transition_then_sustained_support_and_keeps_one_episode(posture):
    detector = FallDetector()
    arm(detector)
    result = confirm(detector, row=person(posture))
    first = deepcopy(result["fall"])
    assert first["onset_at"] == 10.6
    assert first["confirmed_at"] == pytest.approx(11.4)
    assert first["event"]["track_id"] == 1
    assert first["event"]["global_id"] == "P001"
    for timestamp in (11.6, 11.8, 12.):
        result = frame(detector, timestamp, [person(posture, gid="P999")])[0]
        assert result["fall"]["episode_id"] == first["episode_id"]
        assert result["fall"]["observed_at"] == timestamp
        assert result["fall"]["event"] == first["event"]
    result["fall"]["event"]["evidence"].clear()
    assert frame(detector, 12.2, [person(posture)])[0]["fall"]["event"] == first["event"]


@pytest.mark.parametrize("posture", ["lying", "curled", "sitting", "bending"])
def test_first_seen_posture_never_invents_fall(posture):
    detector = FallDetector({"person_down_enabled": False})
    for step in range(30):
        assert "fall" not in frame(detector, 10 + step * .2, [person(posture)])[0]


@pytest.mark.parametrize("posture", ["sitting", "bending"])
def test_sitting_or_bending_after_upright_is_not_a_fall(posture):
    detector = FallDetector()
    arm(detector)
    for step in range(20):
        assert "fall" not in frame(detector, 10.6 + step * .2, [person(posture)])[0]


def test_slow_posture_change_and_single_horizontal_frame_do_not_confirm():
    detector = FallDetector()
    arm(detector)
    for step in range(12):
        assert "fall" not in frame(detector, 10.6 + step * .2, [person("sitting")])[0]
    assert "fall" not in frame(detector, 13., [person("lying")])[0]
    detector.reset()
    arm(detector)
    assert frame(detector, 10.6, [person("lying")])[0]["fall"]["state"] == "suspected"
    for step in range(8):
        assert "fall" not in frame(detector, 10.8 + step * .2, [person("upright")])[0]


@pytest.mark.parametrize("failure", ["missing", "confidence", "ankles", "shoulder", "nonfinite", "gap", "stale"])
def test_interrupted_evidence_hides_red_and_long_gap_never_realerts_still_lying(failure):
    detector = FallDetector()
    arm(detector)
    confirm(detector)
    row = person("lying")
    timestamp, now = 11.6, 11.6
    if failure == "missing":
        rows = []
    else:
        rows = [row]
        points = [list(p) for p in row["keypoints"]]
        if failure == "confidence":
            row["confidence"] = .1
        elif failure == "ankles":
            points[15][2] = points[16][2] = .1
        elif failure == "shoulder":
            points[5][2] = .1
        elif failure == "nonfinite":
            points[11][0] = math.nan
        elif failure == "gap":
            timestamp = now = 12.1
        elif failure == "stale":
            now = 12.5
        row["keypoints"] = tuple(tuple(p) for p in points)
    result = frame(detector, timestamp, rows, now=now)
    assert all("fall" not in row for row in result)
    for step in range(8):
        result = frame(detector, max(now, timestamp) + .6 + step * .2, [person("lying")])
        assert "fall" not in result[0]


@pytest.mark.parametrize("missing_row", [False, True])
def test_brief_pose_gap_hides_box_then_resumes_only_same_confirmed_episode(missing_row):
    detector = FallDetector()
    arm(detector)
    first = confirm(detector)["fall"]
    row = person("lying")
    row.pop("keypoints")
    result = frame(detector, 11.6, [] if missing_row else [row])
    assert all("fall" not in row for row in result)
    resumed = frame(detector, 11.8, [person("lying")])[0]["fall"]
    assert resumed["episode_id"] == first["episode_id"]
    assert resumed["event"] == first["event"]
    assert resumed["observed_at"] == 11.8
    assert resumed["state"] == "confirmed"


def test_interrupted_candidate_cannot_resume_confirmation_from_stale_support():
    detector = FallDetector()
    arm(detector)
    assert frame(detector, 10.6, [person("lying")])[0]["fall"]["state"] == "suspected"
    frame(detector, 10.8, [])
    for step in range(8):
        assert "fall" not in frame(detector, 11. + .2 * step, [person("lying")])[0]


def test_short_pose_gaps_preserve_recent_upright_but_never_count_as_support():
    detector = FallDetector()
    arm(detector)
    missing = person("lying")
    missing.pop("keypoints")
    assert "fall" not in frame(detector, 10.6, [missing])[0]
    start = frame(detector, 10.8, [person("lying")])[0]["fall"]
    assert start["state"] == "suspected"
    assert "fall" not in frame(detector, 11., [missing])[0]
    resumed = frame(detector, 11.2, [person("lying")])[0]["fall"]
    assert resumed["episode_id"] == start["episode_id"]
    assert resumed["evidence"]["supported_seconds"] == 0.
    for timestamp in (11.4, 11.6, 11.8):
        assert frame(detector, timestamp, [person("lying")])[0]["fall"]["state"] == "suspected"
    assert frame(detector, 12., [person("lying")])[0]["fall"]["state"] == "confirmed"


def test_rapid_motion_can_precede_settled_posture_with_raised_legs():
    detector = FallDetector()
    arm(detector)
    moving = person("lying")
    points = [list(p) for p in moving["keypoints"]]
    points[15][1] = points[16][1] = 180
    moving["keypoints"] = tuple(tuple(p) for p in points)
    moving["bbox"] = (210., 160., 480., 340.)
    for timestamp in (10.6, 10.8):
        assert "fall" not in frame(detector, timestamp, [moving])[0]
    result = confirm(detector, start=11.)
    assert result["fall"]["onset_at"] == 10.6


@pytest.mark.parametrize("absence", ["missing_row", "long_pose_gap", "expired_upright"])
def test_old_or_missing_encounter_cannot_start_new_candidate(absence):
    detector = FallDetector()
    arm(detector)
    missing = person("lying")
    missing.pop("keypoints")
    if absence == "missing_row":
        frame(detector, 10.6, [])
        resume = 10.8
    elif absence == "long_pose_gap":
        for timestamp in (10.6, 10.8, 11.):
            frame(detector, timestamp, [missing])
        resume = 11.2
    else:
        # Continuous valid nonupright evidence cannot extend upright recency.
        for step in range(10):
            frame(detector, 10.6 + step * .2, [person("sitting")])
        resume = 12.6
    for step in range(10):
        assert "fall" not in frame(detector, resume + step * .2, [person("lying")])[0]


def test_one_bent_leg_does_not_cancel_supported_horizontal_fallen_posture():
    detector = FallDetector({"person_down_enabled": False})
    arm(detector)
    first = confirm(detector)["fall"]["episode_id"]
    row = person("lying")
    points = [list(p) for p in row["keypoints"]]
    points[15][1], points[16][1] = 320, 410
    row["keypoints"] = tuple(tuple(p) for p in points)
    row["bbox"] = (210., 270., 480., 425.)
    assert frame(detector, 11.6, [row])[0]["fall"]["episode_id"] == first
    # The same permissive continuation rule cannot create a new fall: entry
    # still needs sustained settled lower-body evidence after rapid descent.
    detector.reset()
    arm(detector)
    for step in range(12):
        assert "fall" not in frame(detector, 10.6 + step * .2, [row])[0]


def test_suspended_episode_needs_full_upright_recovery_before_new_candidate():
    detector = FallDetector()
    arm(detector)
    old = confirm(detector)["fall"]["episode_id"]
    frame(detector, 11.6, [])
    for timestamp in (11.8, 12., 12.2):
        assert "fall" not in frame(detector, timestamp, [person()])[0]
    for timestamp in (12.4, 12.6, 12.8, 13., 13.2):
        assert "fall" not in frame(detector, timestamp, [person("lying")])[0]
    for step in range(7):
        assert "fall" not in frame(detector, 13.4 + step * .2, [person()])[0]
    assert confirm(detector, start=14.8)["fall"]["episode_id"] != old


def test_upright_recovery_rearms_new_episode_but_brief_upright_does_not():
    detector = FallDetector()
    arm(detector)
    old = confirm(detector)["fall"]["episode_id"]
    assert "fall" not in frame(detector, 11.6, [person()])[0]
    assert "fall" not in frame(detector, 11.8, [person("lying")])[0]
    for step in range(7):
        assert "fall" not in frame(detector, 12. + step * .2, [person()])[0]
    new = confirm(detector, start=13.4)["fall"]["episode_id"]
    assert new != old


def test_state_is_per_camera_session_local_track_segment_and_not_global_id():
    detector = FallDetector()
    arm(detector)
    for step in range(5):
        timestamp = 10.6 + step * .2
        rows = frame(detector, timestamp, [person("lying"), person("lying", track=2, segment="two")])
        assert "fall" not in rows[1]
        assert "fall" not in frame(detector, timestamp, [person("lying")], camera="B")[0]
    assert rows[0]["fall"]["state"] == "confirmed"
    assert "fall" not in frame(detector, 11.6, [person("lying", segment="replacement")])[0]
    assert "fall" not in frame(detector, 11.8, [person("lying")], session="reconnected")[0]
    detector.reset("A")
    assert "fall" not in frame(detector, 12., [person("lying")])[0]


@pytest.mark.parametrize("timestamp,sequence,now", [(math.nan, 1200, 12.), (math.inf, 1200, 12.),
    (12., 1200, 11.6), (11.4, 1200, 11.6), (11.6, 1100, 11.6), (-1., 1200, 12.)])
def test_invalid_or_out_of_order_time_never_emits_or_advances_state(timestamp, sequence, now):
    detector = FallDetector()
    arm(detector)
    first = confirm(detector)["fall"]["episode_id"]
    row = person("lying")
    row["fall"] = {"state": "confirmed", "episode_id": "stale"}
    before = deepcopy(row)
    assert "fall" not in frame(detector, timestamp, [row], sequence=sequence, now=now)[0]
    assert row == before
    assert frame(detector, 11.6, [person("lying")])[0]["fall"]["episode_id"] == first


def test_duplicate_local_keys_and_missing_keypoints_never_reuse_previous_fall():
    detector = FallDetector()
    arm(detector)
    confirm(detector)
    assert all("fall" not in row for row in frame(detector, 11.6, [person("lying"), person("lying")]))
    row = person("lying")
    row.pop("keypoints")
    assert "fall" not in frame(detector, 11.8, [row])[0]
    assert "fall" not in frame(detector, 12., [person("lying")])[0]


def test_pending_identity_can_fall_but_unaccepted_global_label_is_not_frozen():
    detector = FallDetector()
    row = person()
    row["state"] = "IDENTIFYING"
    arm(detector, row=row)
    row = person("lying", gid="UNTRUSTED")
    row["state"] = "IDENTIFYING"
    assert confirm(detector, row=row)["fall"]["event"]["global_id"] is None


def test_bounded_states_expire_and_cameras_are_bounded():
    detector = FallDetector({"max_states": 2, "state_ttl_seconds": 2.})
    for track in range(5):
        frame(detector, 10 + track * .1, [person(track=track)])
    assert len(detector._people) <= 2
    frame(detector, 13., [])
    assert not detector._people
    for camera in range(70):
        frame(detector, 20., [], camera=str(camera))
    assert len(detector._cameras) == 64


@pytest.mark.parametrize("setting", [{"horizontal_seconds": math.nan}, {"keypoint_confidence": 2},
    {"max_states": True}, {"min_observations": 1}, {"max_gap_seconds": 0},
    {"upright_angle_degrees": 70}, {"state_ttl_seconds": .1}])
def test_invalid_settings_fail_explicitly(setting):
    with pytest.raises(ValueError):
        FallDetector(setting)
    assert FallDetector().settings == DEFAULTS


def down(detector, *, start=10., row=None):
    row = person("lying") if row is None else row
    for step in range(10):
        result = frame(detector, start + step * .2, [row])[0]
        assert not result.get("fall", {}).get("state") == "confirmed"
        assert result["fall_diagnostic"]["reason"] == "down_collecting"
    result = frame(detector, start + 2., [row])[0]
    assert result["fall"]["state"] == "confirmed"
    assert result["fall"]["kind"] == result["fall"]["event"]["kind"] == "person_down"
    return result


def test_first_seen_lying_person_down_needs_two_fresh_seconds_and_one_episode():
    detector = FallDetector()
    first = down(detector)["fall"]
    assert first["onset_at"] == 10. and first["confirmed_at"] == 12.
    for step in range(10):
        result = frame(detector, 12.2 + step * .2, [person("lying", gid="P999")])[0]["fall"]
        assert result["kind"] == "person_down" and result["episode_id"] == first["episode_id"]
        assert result["event"] == first["event"]


def test_slow_descent_can_raise_person_down_without_inventing_a_rapid_fall():
    detector = FallDetector()
    arm(detector)
    for step in range(15):
        assert "fall" not in frame(detector, 10.6 + step * .2, [person("sitting")])[0]
    assert down(detector, start=13.6)["fall"]["kind"] == "person_down"


@pytest.mark.parametrize("posture", ["sitting", "bending", "upright", "curled"])
def test_person_down_does_not_alert_for_unsupported_or_upright_posture(posture):
    detector = FallDetector()
    for step in range(20):
        assert "fall" not in frame(detector, 10. + step * .2, [person(posture)])[0]


@pytest.mark.parametrize("gap", ["missing_pose", "missing_track", "different_segment", "time_gap"])
def test_person_down_timer_does_not_borrow_interrupted_support(gap):
    detector = FallDetector()
    for step in range(8):
        frame(detector, 10. + step * .2, [person("lying")])
    row, start = person("lying"), 11.8
    if gap == "missing_pose":
        missing = person("lying")
        missing.pop("keypoints")
        frame(detector, 11.6, [missing])
    elif gap == "missing_track":
        frame(detector, 11.6, [])
    elif gap == "different_segment":
        row["segment"] = "new-encounter"
    else:
        start = 12.2
    assert down(detector, start=start, row=row)["fall"]["onset_at"] == start


def test_rapid_fall_wins_and_never_emits_later_person_down_in_same_incident():
    detector = FallDetector()
    arm(detector)
    first = confirm(detector)["fall"]
    assert first["kind"] == first["event"]["kind"] == "fall"
    for step in range(20):
        result = frame(detector, 11.6 + step * .2, [person("lying")])[0]["fall"]
        assert result["kind"] == "fall" and result["episode_id"] == first["episode_id"]


def test_person_down_hides_on_sitting_and_brief_gap_keeps_original_episode():
    detector = FallDetector()
    first = down(detector)["fall"]
    frame(detector, 12.2, [])
    resumed = frame(detector, 12.4, [person("lying")])[0]["fall"]
    assert resumed["event"] == first["event"]
    assert resumed["episode_id"] == first["episode_id"]
    assert "fall" not in frame(detector, 12.6, [person("sitting")])[0]
    for step in range(10):
        assert "fall" not in frame(detector, 12.8 + step * .2, [person("lying")])[0]
    for step in range(7):
        frame(detector, 15. + step * .2, [person()])
    second = confirm(detector, start=16.4)["fall"]
    assert second["kind"] == "fall" and second["episode_id"] != first["episode_id"]


@pytest.mark.parametrize("failure,reason,condition", [("pose", "no_pose", "pose"),
    ("confidence", "low_detection", "detection_confidence"), ("shoulder", "torso_joints", "torso_joints"),
    ("ankles", "ankles", "ankle_joints"), ("small", "too_small", "body_size")])
def test_diagnostic_reports_actual_pose_gate_without_coordinates(failure, reason, condition):
    detector = FallDetector()
    row = person()
    points = [list(p) for p in row["keypoints"]]
    if failure == "pose":
        row.pop("keypoints")
    elif failure == "confidence":
        row["confidence"] = .1
    elif failure == "shoulder":
        points[6][2] = .1
    elif failure == "ankles":
        points[15][2] = points[16][2] = .1
    elif failure == "small":
        for p in points:
            p[0], p[1] = p[0] / 20, p[1] / 20
    if failure != "pose":
        row["keypoints"] = tuple(tuple(p) for p in points)
    diagnostic = frame(detector, 10., [row])[0]["fall_diagnostic"]
    assert diagnostic["reason"] == reason
    assert condition in diagnostic["unmet_conditions"]
    assert set(diagnostic) <= {"stage", "reason", "observed_at", "unmet_conditions", *DIAGNOSTIC_NUMBERS}
    assert diagnostic["stage"] in DIAGNOSTIC_STAGES and diagnostic["reason"] in DIAGNOSTIC_REASONS
    assert all(c in DIAGNOSTIC_CONDITIONS for c in diagnostic["unmet_conditions"])
    assert all(math.isfinite(value) for key, value in diagnostic.items() if key in DIAGNOSTIC_NUMBERS)


def test_diagnostic_tracks_fresh_collection_support_and_missing_encounter():
    detector = FallDetector({"person_down_enabled": False})
    initial = frame(detector, 10., [person()])[0]["fall_diagnostic"]
    assert initial["reason"] == "upright_collecting" and "upright_duration" in initial["unmet_conditions"]
    frame(detector, 10.2, [person()])
    armed = frame(detector, 10.4, [person()])[0]["fall_diagnostic"]
    assert armed["reason"] == "armed" and not armed["unmet_conditions"]
    supported = frame(detector, 10.6, [person("lying")])[0]["fall_diagnostic"]
    assert supported["reason"] == "confirming" and "support_duration" in supported["unmet_conditions"]
    assert supported["observed_at"] == 10.6
    frame(detector, 10.8, [])
    missing = frame(detector, 11., [person("lying")])[0]["fall_diagnostic"]
    assert missing["reason"] == "missingtrack" and "missingtrack" in missing["unmet_conditions"]


@pytest.mark.parametrize("settings", [{"person_down_enabled": "yes"}, {"person_down_seconds": 0},
    {"person_down_min_body_aspect": math.nan}, {"person_down_max_lower_body_ratio": 2}])
def test_invalid_person_down_settings_fail_explicitly(settings):
    with pytest.raises(ValueError):
        FallDetector(settings)
