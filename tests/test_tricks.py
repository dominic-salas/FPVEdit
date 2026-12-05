"""Naming fast turns from the camera's pitch, yaw and roll (degrees)."""

from __future__ import annotations

import numpy as np

from fpvedit.tricks import (
    half_yaw,
    name_fast_turn,
    name_turn,
    power_loop_frames,
    split_s_frames,
    tic_toc_frames,
    trippy_frames,
)


def test_turns_are_named_by_their_axis() -> None:
    # Measured values of labelled tricks (the backflip, side flip and trippy spin).
    assert name_turn(232, 13, 3) == "back flip"
    assert name_turn(-226, 0, -23) == "front flip"
    assert name_turn(0, -28, -194) == "roll"
    assert name_turn(12, 104, 167) == "roll"  # yaw and roll the same way: up-tilted roll
    assert name_turn(12, 167, 104) == "yaw spin"  # the same way, but as much yaw as roll
    assert name_turn(-50, -153, 91) == "yaw spin"  # opposite ways: a yaw spin
    assert name_turn(500, 10, 10) == "double back flip"
    assert name_turn(0, 200, 440) == "double roll"
    assert name_turn(100, 120, 20) == "flip"  # mixed axes, neither enough: no claim


def test_two_axes_turned_together_are_a_combo() -> None:
    assert name_turn(150, -10, 140) == "rodeo flip"  # a back flip and a roll at once
    assert name_turn(-150, 10, 140) == "hurricane flip"  # a front flip and a roll
    assert name_turn(180, -200, 60) == "inverted yaw spin"  # a back flip and a yaw spin
    assert name_turn(500, 10, 120) == "double back flip"  # a little roll is not a combo


def test_three_rolls_in_a_row_are_a_corkscrew() -> None:
    assert name_turn(0, 300, 700) == "corkscrew"
    assert name_turn(0, 200, 440) == "double roll"


def test_a_turn_is_named_without_the_turn_after_it() -> None:
    fps = 30
    rotation = np.zeros((90, 3))
    rotation[30:45, 0] = 600  # a back flip ...
    rotation[49:58, 1] = -500  # ... and a separate yaw a moment later
    assert name_fast_turn(rotation, np.ones(90), 44, fps) == "back flip"


def test_an_unsure_fit_keeps_the_plain_name() -> None:
    fps = 30
    rotation = np.zeros((60, 3))
    rotation[15:45, 0] = 300  # a clear back flip ...
    confident = np.ones(60)
    assert name_fast_turn(rotation, confident, 30, fps) == "back flip"
    assert name_fast_turn(rotation, confident * 0.2, 30, fps) == "flip"  # ... seen through blur


def test_a_slow_full_pitch_turn_is_a_power_loop_a_fast_one_is_not() -> None:
    fps = 30
    usable = np.ones(300, dtype=bool)
    slow = np.zeros((300, 3))
    slow[100:175, 0] = 130  # 325 degrees over 2.5 s, never 180 in one second
    assert float(np.max(power_loop_frames(slow, usable, fps))) > 0
    fast = np.zeros((300, 3))
    fast[100:130, 0] = 400  # a flip
    assert float(np.max(power_loop_frames(fast, usable, fps))) == 0
    usable[120] = False
    assert power_loop_frames(slow, usable, fps)[137] == 0  # not across unusable footage


def rocking(signs: list[int], gap: int, fps: int = 30) -> np.ndarray:
    """Quarter-ish rolls of 120 degrees in ``signs`` directions, ``gap`` frames apart."""
    rotation = np.zeros((300, 3))
    for k, sign in enumerate(signs):
        start = 30 + k * (9 + gap)
        rotation[start : start + 9, 2] = sign * 400
    return rotation


def test_rocking_back_and_forth_is_a_tic_toc() -> None:
    assert len(tic_toc_frames(rocking([1, -1, 1], gap=9), 30)) == 1
    assert tic_toc_frames(rocking([1, 1, 1], gap=9), 30) == []  # the same way: not rocking
    assert tic_toc_frames(rocking([1, -1], gap=9), 30) == []  # two is not enough
    assert tic_toc_frames(rocking([1, -1, 1], gap=60), 30) == []  # too far apart


def test_a_rock_that_mixes_in_pitch_still_rocks_back() -> None:
    # The gyro shows a rock back as mostly roll with some pitch, so its largest axis can
    # change from one rock to the next while it still points against the last one.
    rotation = rocking([1, -1, 1], gap=9)
    middle = slice(30 + 18, 30 + 27)
    rotation[middle] = [-420, 0, -380]  # pitch now the larger axis, still rolling back
    assert len(tic_toc_frames(rotation, 30)) == 1
    rotation[middle] = [-420, 0, 380]  # the same roll direction: not rocking back
    assert tic_toc_frames(rotation, 30) == []


def test_a_slow_steady_spin_about_the_lens_with_nothing_closing_in_is_a_trippy_spin() -> None:
    fps = 30
    spin = np.zeros((150, 3))
    spin[:, 2] = 130  # steady, about the lens axis
    sure, still = np.ones(150), np.zeros(150)
    assert trippy_frames(spin, sure, still, fps).any()
    assert not trippy_frames(spin, sure, np.full(150, 2.0), fps).any()  # closing in fast
    assert not trippy_frames(spin * 4, sure, still, fps).any()  # rolling fast
    assert not trippy_frames(spin, sure * 0.3, still, fps).any()  # the fit was unsure
    flip = np.zeros((150, 3))
    flip[:, 0] = 130
    assert not trippy_frames(flip, sure, still, fps).any()  # about another axis


def test_roll_with_yaw_is_no_combo_of_its_own() -> None:
    # A makita flip is a yaw spin on the quad's side, not roll and yaw mixed: only gravity
    # can tell (`attitude.side_yaw`), so the flow never names one.
    from fpvedit.tricks import TrickConfig, _combo

    assert _combo(300, 250, ("roll", "yaw spin"), TrickConfig()) is None
    assert _combo(400, 180, ("back flip", "roll"), TrickConfig()) == "rodeo flip"
    assert name_turn(0, 300, 250) != "makita flip"


def half_then_dive(pitch: float, fps: int = 30) -> np.ndarray:
    """A fast half roll (150 degrees in 9 frames), then ``pitch`` degrees over a second."""
    rotation = np.zeros((150, 3))
    rotation[30:39, 2] = 150 * fps / 9
    rotation[40:70, 0] = pitch
    return rotation


def test_a_half_roll_then_a_dive_under_is_a_split_s() -> None:
    fps, diving = 30, np.full(150, 2.0)
    assert [n for *_, n in split_s_frames(half_then_dive(90), diving, fps)] == ["split-S"]
    assert [n for *_, n in split_s_frames(half_then_dive(-90), diving, fps)] == ["split-S reverse"]
    assert split_s_frames(half_then_dive(0), diving, fps) == []  # no dive after it
    assert split_s_frames(half_then_dive(300), diving, fps) == []  # a flip of its own
    assert split_s_frames(half_then_dive(90), np.zeros(150), fps) == []  # nothing below


def test_a_half_yaw_turn_is_turning_round_not_a_trick() -> None:
    assert half_yaw((10.0, -110.0, -80.0))  # half a turn, mostly yaw
    assert not half_yaw((7.0, -30.0, 139.0))  # a half roll can be a trick
    assert not half_yaw((0.0, 283.0, 4.0))  # a whole yaw spin
    assert not half_yaw((150.0, 30.0, 20.0))  # mostly pitch
