import pytest

from segments import MAX_LEN, plan


@pytest.mark.parametrize("seconds", [1, 4, 23, 60])
@pytest.mark.parametrize("fps", [24, 25, 29.97, 30, 60])
def test_total_matches_clip_within_three_frames(seconds, fps):
    frames = round(seconds * fps)
    p = plan(frames)
    assert 0 <= p.shortfall <= 3
    assert p.total == frames - p.shortfall


@pytest.mark.parametrize("frames", range(1, 400))
def test_every_length_is_valid(frames):
    p = plan(frames)
    for L in p.lengths:
        assert L % 4 == 1
        assert 9 <= L <= MAX_LEN or len(p.lengths) == 1
        assert L <= MAX_LEN


def test_23s_at_25fps_is_seven_full_segments():
    # 565 frames = 85 + 6 * 80, the case the user tested in ComfyUI
    p = plan(565)
    assert p.lengths == [85] * 7
    assert p.total == 565 and p.shortfall == 0


def test_just_over_one_segment_needs_two():
    # 100 frames -> 97 target; one segment caps at 85, so a second (17) is added
    p = plan(100)
    assert p.lengths == [85, 17]
    assert p.total == 97 and p.shortfall == 3


def test_single_segment_up_to_85():
    p = plan(85)
    assert p.lengths == [85] and p.shortfall == 0


def test_tiny_clip():
    assert plan(17).lengths == [17]
    assert plan(1).lengths == [1]


def test_invalid_frames():
    with pytest.raises(ValueError):
        plan(0)
