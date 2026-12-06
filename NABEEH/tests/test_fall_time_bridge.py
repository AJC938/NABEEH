from src.dashboard.sentry_live import wall_time_rows


def test_fall_times_convert_once_without_mutating_shared_model_rows():
    row = {"track_id": 4, "global_id": None, "fall": {
        "state": "confirmed", "episode_id": "one", "onset_at": 100.,
        "confirmed_at": 101., "observed_at": 102., "evidence": {"height_ratio": .5},
        "event": {"onset_at": 100., "confirmed_at": 101., "observed_at": 101., "track_id": 4}}}
    unchanged = {"track_id": 5}
    out = wall_time_rows((row, unchanged), 1000.)
    assert out[0]["fall"]["observed_at"] == 1102.
    assert out[0]["fall"]["event"]["confirmed_at"] == 1101.
    assert out[0]["fall"]["event"]["track_id"] == 4
    assert out[0]["fall"]["evidence"] == {"height_ratio": .5}
    assert row["fall"]["observed_at"] == 102.
    assert row["fall"]["event"]["confirmed_at"] == 101.
    assert out[1] is unchanged
    assert wall_time_rows(None, 1000.) is None


def test_unconfirmed_time_stays_unset_for_alert_validation():
    row = {"fall": {"onset_at": 2., "confirmed_at": None, "observed_at": 3., "event": None}}
    value = wall_time_rows((row,), 10.)[0]["fall"]
    assert value == {"onset_at": 12., "confirmed_at": None, "observed_at": 13., "event": None}


def test_gate_diagnostics_follow_the_frame_time_without_mutating_model_rows():
    row = {"fall_diagnostic": {"reason": "torso_joints", "observed_at": 5., "visible_torso_joints": 2}}
    converted = wall_time_rows((row,), 1000.)[0]
    assert converted["fall_diagnostic"]["observed_at"] == 1005.
    assert row["fall_diagnostic"]["observed_at"] == 5.
