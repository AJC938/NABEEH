import json

import pytest

from src.live.overlap_map import OverlapMap, SharedStrip

SIZE = (960, 540)


def learned(path=None, shift=850, rise=40, pairs=4):
    """CAM_B shows each person ``shift`` pixels to the right of where CAM_A shows them."""
    overlap = OverlapMap([("A", "B")], path)
    for n in range(pairs):
        x = 20 + 10 * n
        assert overlap.learn("A", (x, 100, x + 80, 400), SIZE, "B", (x + shift, 100 + rise, x + shift + 80, 440), SIZE)
    return overlap


def test_offset_needs_four_agreeing_pairs_of_edges_that_both_frames_show_in_full():
    overlap = OverlapMap([("B", "A"), ("A", "A")])
    assert overlap.covers("A", "B") and overlap.covers("B", "A") and not overlap.covers("A", "C")
    # The person's left side is cut by CAM_A's frame and the right side by CAM_B's:
    # two similar views tell the vertical shift only, and a sliver tells nothing.
    assert overlap.learn("A", (0, 100, 200, 537), SIZE, "B", (800, 140, 960, 537), SIZE)
    assert not overlap.learn("A", (0, 100, 200, 537), SIZE, "B", (900, 300, 960, 537), SIZE)
    assert overlap.describe() == {"A>B": {"samples": 0, "offset": None}}
    assert not overlap.learn("A", (20, 100, 200, 400), SIZE, "C", (870, 140, 950, 440), SIZE)
    for n in range(3):
        assert overlap.learn("A", (20 + n, 100, 100, 400), SIZE, "B", (870 + n, 140, 955, 440), SIZE)
        assert overlap.offset("A", "B") is None
    # Given the other way round, and with both sides visible.
    assert overlap.learn("B", (872, 142, 940, 440), SIZE, "A", (20, 100, 92, 400), SIZE)
    assert overlap.offset("A", "B") == (850., 40.) and overlap.offset("B", "A") == (-850., -40.)
    assert overlap.offset("A", "C") is None and overlap.offset("A", "A") is None
    assert overlap.describe() == {"A>B": {"samples": 4, "offset": [850., 40.]}}


def test_scattered_pairs_or_mismatched_sides_never_become_an_offset():
    overlap = OverlapMap([("A", "B")])
    for shift in (600, 700, 780, 850, 900):
        assert overlap.learn("A", (20, 100, 60, 400), SIZE, "B", (20 + shift, 140, 60 + shift, 440), SIZE)
    assert overlap.describe()["A>B"] == {"samples": 5, "offset": None}
    # One box is a partial detection: its two sides disagree about the shift.
    assert not learned(pairs=0).learn("A", (20, 5, 300, 400), SIZE, "B", (40, 5, 120, 400), SIZE)
    for tolerance in (0, 500, True, "40"):
        with pytest.raises(ValueError):
            OverlapMap([("A", "B")], tolerance=tolerance)


def test_two_boxes_are_one_person_when_their_visible_sides_agree():
    overlap = learned()
    seated = (60, 250, 320, 537)
    # A sliver at CAM_B's right border, where the seated person's left side must be.
    assert overlap.error("A", seated, SIZE, "B", (912, 300, 960, 538), SIZE) == (pytest.approx(.05), 1)
    assert overlap.error("B", (912, 300, 960, 538), SIZE, "A", seated, SIZE) == (pytest.approx(.05), 1)
    # Inside CAM_B's frame nobody of CAM_A can be standing.
    error, _ = overlap.error("A", seated, SIZE, "B", (500, 300, 700, 538), SIZE)
    assert error > 3
    # A person further right in CAM_A cannot be the sliver either.
    assert overlap.error("A", (470, 250, 720, 537), SIZE, "B", (912, 300, 960, 538), SIZE)[0] > 3
    # Different heights in the picture: not comparable.
    assert overlap.error("A", (60, 20, 320, 150), SIZE, "B", (912, 400, 960, 538), SIZE) is None
    assert OverlapMap([("A", "B")]).error("A", seated, SIZE, "B", (912, 300, 960, 538), SIZE) is None
    assert overlap.error("A", seated, None, "B", (912, 300, 960, 538), SIZE) is None


def test_person_straddling_the_shared_strip_is_only_plausible_not_measured():
    overlap = learned()
    # Cut by CAM_A's left border and by CAM_B's right border.
    assert overlap.error("A", (0, 260, 230, 537), SIZE, "B", (806, 322, 960, 537), SIZE) == (0., 0)
    assert overlap.error("B", (806, 322, 960, 537), SIZE, "A", (0, 260, 230, 537), SIZE) == (0., 0)
    # The part CAM_B shows starts right of where CAM_A's picture ends: somebody else.
    assert overlap.error("A", (0, 260, 30, 537), SIZE, "B", (940, 322, 960, 537), SIZE)[0] > 1


def test_learned_pairs_survive_a_restart_and_a_damaged_file_is_ignored(tmp_path):
    path = tmp_path / "maps" / "overlap.json"
    overlap = learned(path)
    overlap.save(100.)
    stored = json.loads(path.read_text())
    assert stored["pairs"]["A|B"]["dx"] == [850.] * 4 and stored["pairs"]["A|B"]["dy"] == [40.] * 4
    # Within a minute nothing is written again.
    overlap.learn("A", (30, 100, 110, 400), SIZE, "B", (882, 140, 962, 440), SIZE)
    overlap.save(130.)
    assert len(json.loads(path.read_text())["pairs"]["A|B"]["dx"]) == 4
    overlap.save()
    assert len(json.loads(path.read_text())["pairs"]["A|B"]["dx"]) == 5
    assert OverlapMap([("A", "B")], path).offset("A", "B") == (850., 40.)
    assert OverlapMap([("A", "C")], path).offset("A", "C") is None
    path.write_text("{not json")
    assert OverlapMap([("A", "B")], path).offset("A", "B") is None


def strip(**options):
    """CAM_B shows a person 0.65 to 1.0 frame widths further right than CAM_A, depending on their distance."""
    return SharedStrip({("A", "B"): (.65, 1.)}, **options)


def apart(shared, a, b, size=SIZE, other_size=SIZE):
    """The answer must not depend on which camera asks."""
    answer = shared.apart("A", a, size, "B", b, other_size)
    assert shared.apart("B", b, other_size, "A", a, size) is answer
    return answer


def test_one_person_fits_some_shift_between_the_limits_whatever_their_distance():
    shared = strip()
    assert shared.covers("A", "B") and shared.covers("B", "A") and not shared.covers("A", "C")
    seated = (60, 250, 320, 537)
    # Far from the cameras the person is a sliver at CAM_B's right border, nearer a wide box.
    assert apart(shared, seated, (912, 300, 960, 538)) is False
    assert apart(shared, seated, (770, 250, 960, 537)) is False
    # Only a shift well inside the limits joins these two.
    assert apart(shared, (100, 250, 360, 537), (950, 300, 960, 538)) is False
    # Cut by CAM_A's left border and whole in CAM_B.
    assert apart(shared, (0, 250, 90, 537), (640, 250, 860, 537)) is False
    # Frame sizes may differ: positions count as fractions of the width.
    assert apart(shared, (120, 500, 640, 1074), (912, 300, 960, 538), size=(1920, 1080)) is False


def test_boxes_that_no_shift_can_join_are_two_people():
    shared = strip()
    seated = (60, 250, 320, 537)
    # CAM_B never shows what stands in the right half of CAM_A, and CAM_A
    # never shows what stands in the left half of CAM_B.
    for other in ((912, 300, 960, 538), (100, 250, 300, 537)):
        assert apart(shared, (500, 250, 700, 537), other) is True
    assert apart(shared, seated, (100, 250, 300, 537)) is True
    assert apart(shared, (0, 250, 90, 537), (300, 250, 500, 537)) is True
    # Inside the shared strip each camera must show all of the person that
    # lies in its frame: a narrow box where a wide one must be is somebody else.
    assert apart(shared, seated, (700, 250, 780, 537)) is True
    assert apart(shared, (1000, 500, 1400, 1074), (100, 250, 300, 537), size=(1920, 1080)) is True
    # The limit moves with the allowance for loose boxes.
    edge = (930, 250, 960, 537)
    assert apart(shared, (390, 250, 590, 537), edge) is False and apart(shared, (400, 250, 600, 537), edge) is True
    assert apart(strip(tolerance=.01), (350, 250, 550, 537), edge) is True


def test_nothing_is_said_about_unknown_cameras_or_frames_and_the_limits_are_checked():
    shared = strip()
    box = (60, 250, 320, 537)
    assert shared.apart("A", box, None, "B", box, SIZE) is None
    assert shared.apart("A", box, SIZE, "B", box, None) is None
    assert shared.apart("A", box, SIZE, "C", box, SIZE) is None
    for band in ((1., .65), (.65, .65), (.65,), (.65, float("nan")), (.65, True), (.65, "1"), (-4., 1.), ".65"):
        with pytest.raises(ValueError):
            SharedStrip({("A", "B"): band})
    with pytest.raises(ValueError):
        SharedStrip({("A", "A"): (.65, 1.)})
    for tolerance in (0, -.1, .6, True, "0.1"):
        with pytest.raises(ValueError):
            strip(tolerance=tolerance)
