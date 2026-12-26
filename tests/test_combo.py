"""Combo scoring and the replay overlay, on synthetic signals (no video, no model)."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from fpvedit.attitude import Attitude
from fpvedit.combo import (
    BAIL,
    COMBO_VERSION,
    MAX_MULTIPLIER,
    Combo,
    ComboConfig,
    ComboRun,
    Trick,
    is_clean,
    name_turns,
    run_from_json,
    run_to_json,
    score_combos,
    shorten_chain,
    size_points,
    trick_points,
    word_for,
)
from fpvedit.overlay import (
    CHAIN_EM,
    CHAIN_SIZES,
    OverlayConfig,
    _time,
    ass_filter,
    ass_for_segments,
    ass_script,
    fit_chain,
)
from fpvedit.rating import ClipSignals

FPS = 30.0


def flight(
    seconds: float = 30.0,
    flips: tuple[float, ...] = (),
    rate: float = 500.0,
    crashes: tuple[float, ...] = (),
    idle: tuple[tuple[float, float], ...] = (),
) -> ClipSignals:
    """Steady forward flight with half-second back flips starting at ``flips`` (seconds),
    and hovering (nothing turning, nothing moving) over the ``idle`` spans."""
    count = round(seconds * FPS)
    rotation = np.zeros((count, 3))
    for time in flips:
        start = round(time * FPS)
        rotation[start : start + round(0.5 * FPS), 0] = rate
    total = np.linalg.norm(rotation, axis=1) + 40.0
    speed = np.full(count, 0.5)
    for since, until in idle:
        total[round(since * FPS) : round(until * FPS)] = 0.0
        speed[round(since * FPS) : round(until * FPS)] = 0.0
    return ClipSignals(
        fps=FPS,
        rate=total,
        rotation=rotation,
        speed=speed,
        approach=np.zeros(count),
        confidence=np.full(count, 0.9),
        brightness=np.full(count, 0.6),
        crashes=crashes,
    )


def everywhere(signals: ClipSignals) -> np.ndarray:
    return np.ones(len(signals.rate), dtype=bool)


def scored(signals: ClipSignals, config: ComboConfig | None = None) -> ComboRun:
    return score_combos(signals, everywhere(signals), config)


def test_points_grow_with_the_size_of_the_turn() -> None:
    assert size_points(0.4) == 0
    assert size_points(0.5) == 100
    assert size_points(1.0) == 250
    assert size_points(2.1) == 600
    assert size_points(5.0) == 1200


@pytest.mark.parametrize(
    ("points", "word"),
    [
        (0, "OK!"),
        (499, "OK!"),
        (500, "NICE!"),
        (3999, "GREAT!"),
        (9999, "AWESOME!"),
        (10**6, "INSANE!!"),
    ],
)
def test_rating_word_follows_the_points(points: int, word: str) -> None:
    assert word_for(points)[0] == word


def test_one_smooth_rotation_is_clean_and_a_stalled_one_is_not() -> None:
    assert is_clean(np.array([100.0, 400, 600, 400, 100]), ComboConfig())
    assert not is_clean(np.array([100.0, 600, 100, 600, 100]), ComboConfig())


def test_a_quiet_flight_has_no_combos() -> None:
    assert scored(flight()).combos == ()


def test_one_flip_is_a_combo_of_one() -> None:
    run = scored(flight(flips=(5.0,)))
    assert len(run.combos) == 1
    (combo,) = run.combos
    assert len(combo.tricks) == 1
    assert combo.tricks[0].turns >= 1.0
    assert combo.points == combo.tricks[0].points > 0
    assert not combo.bailed


def test_linked_flips_multiply_and_far_ones_do_not() -> None:
    linked = scored(flight(flips=(5.0, 6.5)))
    apart = scored(flight(flips=(5.0, 12.0)))
    assert len(linked.combos) == 1
    assert len(apart.combos) == 2
    (combo,) = linked.combos
    assert combo.points == sum(t.points for t in combo.tricks) * 2
    assert linked.total > apart.total


def test_hovering_between_tricks_breaks_the_combo() -> None:
    run = scored(flight(flips=(5.0, 7.0), idle=((5.6, 6.9),)))
    assert len(run.combos) == 2


def test_a_crash_bails_the_combo() -> None:
    run = scored(flight(flips=(5.0, 6.5), crashes=(7.5,)))
    (combo,) = run.combos
    assert combo.bailed
    assert combo.points == 0
    assert combo.word == BAIL
    assert run.best is None


def test_every_trick_of_one_name_is_worth_the_same() -> None:
    run = scored(flight(seconds=60.0, flips=(5.0, 15.0, 25.0, 35.0, 45.0)))
    points = {t.points for c in run.combos for t in c.tricks}
    assert len(points) == 1


@pytest.mark.parametrize(
    ("name", "turns", "points"),
    [
        ("back flip", 1.0, 250),
        ("double back flip", 2.0, 600),
        ("half roll", 0.5, 100),
        ("1 1/2 rolls", 1.5, 400),
        ("3x roll", 3.0, 1200),
        ("rodeo flip", 1.0, 400),
        ("power loop", 1.0, 300),
    ],
)
def test_points_come_from_the_name(name: str, turns: float, points: int) -> None:
    assert name_turns(name) == turns
    assert trick_points(name) == points


def test_the_multiplier_is_capped() -> None:
    flips = tuple(5.0 + 1.0 * i for i in range(MAX_MULTIPLIER + 2))
    (combo,) = scored(flight(seconds=40.0, flips=flips)).combos
    assert len(combo.tricks) == MAX_MULTIPLIER + 2
    assert combo.multiplier == MAX_MULTIPLIER
    assert combo.points == sum(t.points for t in combo.tricks) * MAX_MULTIPLIER


def test_close_passes_are_not_tricks() -> None:
    signals = flight(flips=(5.0,))
    approach = np.zeros(len(signals.rate))
    for time in (10.0, 14.0, 18.0):
        approach[round(time * FPS) : round(time * FPS) + 6] = 5.0
    run = scored(dataclasses.replace(signals, approach=approach))
    assert [t.name for c in run.combos for t in c.tricks] == ["back flip"]


def test_same_signals_give_the_same_score() -> None:
    signals = flight(flips=(5.0, 6.5, 14.0))
    assert scored(signals) == scored(signals)


def test_tricks_outside_usable_footage_do_not_count() -> None:
    signals = flight(flips=(5.0,))
    usable = everywhere(signals)
    usable[: round(10 * FPS)] = False
    assert score_combos(signals, usable).combos == ()


def test_the_tally_counts_each_trick_once() -> None:
    tricks = tuple(
        Trick(float(i), i + 0.5, n, 1.0, True, 100)
        for i, n in enumerate(("back flip", "back flip", "roll"))
    )
    combo = Combo(tricks, 900, "NICE!", "57FF6B")
    assert combo.chain == "Back flip 100 x2 + Roll 100"
    assert combo.tally == (("back flip", 100, 2), ("roll", 100, 1))


def test_ass_times_are_centiseconds() -> None:
    assert _time(0.0) == "0:00:00.00"
    assert _time(61.257) == "0:01:01.26"
    assert _time(-3.0) == "0:00:00.00"


def test_overlay_shows_tricks_chain_word_and_total() -> None:
    run = scored(flight(flips=(5.0, 6.5)))
    script = ass_script(run)
    assert script.startswith("[Script Info]")
    assert "BACK FLIP" in script or "FLIP" in script
    assert run.combos[0].word in script
    assert f"SCORE {run.total:,}" in script
    events = [line for line in script.splitlines() if line.startswith("Dialogue:")]
    assert events


def test_overlay_is_timed_from_the_start_of_the_cut() -> None:
    run = scored(flight(flips=(20.0,)))
    whole = ass_script(run)
    cut = ass_script(run, start=15.0, end=30.0)
    assert "0:00:20.53" in whole  # the name pops in as the trick lands
    assert "0:00:05.53" in cut
    assert "0:00:20.53" not in cut


def test_overlay_skips_combos_outside_the_cut_but_counts_their_points() -> None:
    run = scored(flight(seconds=60.0, flips=(5.0, 40.0)))
    cut = ass_script(run, start=35.0, end=50.0)
    first = run.combos[0]
    assert f"SCORE {first.points:,}" in cut
    whole = ass_script(run)
    assert cut.count("Dialogue:") < whole.count("Dialogue:")
    assert run.combos[1].word in cut


def test_overlay_of_an_empty_run_still_shows_the_score() -> None:
    assert "SCORE 0" in ass_script(ComboRun(COMBO_VERSION), start=0.0, end=10.0)


def test_filter_escapes_windows_paths(tmp_path: Path) -> None:
    script = tmp_path / "it's.ass"
    text = ass_filter(script)
    assert text.startswith("ass=filename='")
    assert r"\'" in text
    assert ":fontsdir='" in text
    assert "\\:" in text or ":" not in script.resolve().as_posix()


def test_combos_survive_a_round_trip_as_text() -> None:
    run = scored(flight(flips=(5.0, 6.5, 14.0), crashes=(16.0,)))
    assert run_from_json(run_to_json(run)) == run


def test_combos_from_another_version_or_broken_text_are_ignored() -> None:
    run = scored(flight(flips=(5.0,)))
    other = run_to_json(run).replace(f'"version":{COMBO_VERSION}', '"version":99')
    assert run_from_json(other) is None
    assert run_from_json("not json") is None
    assert run_from_json('{"version": 1}') is None


def test_segments_are_cut_and_moved_to_where_they_land() -> None:
    trick = Trick(10.0, 10.5, "roll", 1.0, True, 250)
    run = ComboRun(COMBO_VERSION, (Combo((trick,), 250, "OK!", "7CF2FF"),))
    script = ass_for_segments(run, [(0.0, 2.0), (9.0, 12.0)], total=False)
    events = [line for line in script.splitlines() if line.startswith("Dialogue:")]
    # The trick at 10 s of the flight lands 1 s into the second segment, 3 s into the video.
    assert any(",0:00:03.50," in line and "ROLL" in line for line in events)
    assert all("SCORE" not in line for line in events)
    # Nothing is shown after the video ends (5 s).
    assert all(line.split(",")[2] <= "0:00:05.00" for line in events)


def test_a_long_chain_shows_its_end() -> None:
    chain = "Roll + Yaw spin + Back flip + Yaw spin + Back flip + Close pass"
    assert shorten_chain(chain, 100) == chain
    short = shorten_chain(chain, 36)
    assert len(short) <= 36
    assert short.startswith("... + ")
    assert short.endswith("Close pass")


def test_a_long_tally_shrinks_then_wraps() -> None:
    largest, smallest = CHAIN_SIZES
    assert fit_chain("Back flip 250", 1000) == (largest, "Back flip 250")
    size, text = fit_chain("Back flip 250 + Roll 250 + Yaw spin 250", 800)
    assert smallest <= size < largest and r"\N" not in text
    long = " + ".join(f"Trick number {i} 250" for i in range(12))
    size, text = fit_chain(long, 1000)
    assert size == smallest
    lines = text.split(r"\N")
    assert len(lines) > 1
    assert all(len(line) * CHAIN_EM * smallest <= 1000 for line in lines)


def test_everything_is_drawn_inside_a_4_3_picture() -> None:
    run = scored(flight(flips=(5.0, 6.5)))
    config = OverlayConfig(width=1920, height=1080, area=(240, 0, 1440, 1080))
    script = ass_script(run, config=config)
    xs = [int(x) for x in re.findall(r"\\pos\((\d+),", script)]
    assert xs and all(240 <= x <= 240 + 1440 for x in xs)
    assert any(x == 240 + 1440 - 40 for x in xs)  # the corner is the picture's corner


def test_the_points_show_the_capped_multiplier() -> None:
    flips = tuple(5.0 + 1.0 * i for i in range(MAX_MULTIPLIER + 2))
    script = ass_script(scored(flight(seconds=40.0, flips=flips)))
    assert f"  x{MAX_MULTIPLIER + 1}" not in script
    assert f"  x{MAX_MULTIPLIER}" in script


def test_a_stalled_roll_that_is_finished_is_one_trick() -> None:
    from fpvedit.combo import joined_turns

    rotation = np.zeros((300, 3))
    rotation[30:42, 2] = 450.0  # most of a roll, a stall, then the rest of it
    rotation[49:58, 2] = 400.0
    rotation[150:162, 2] = 450.0  # a roll, then a roll the other way: two tricks
    rotation[168:180, 2] = -450.0
    spans = [(30, 42), (49, 58), (150, 162), (168, 180)]
    joined = joined_turns(spans, rotation, FPS, ComboConfig())
    assert joined == [(30, 58, True), (150, 162, False), (168, 180, False)]


@pytest.mark.parametrize(
    ("look", "name"),
    [(0.6, "trippy spin"), (-0.5, "tornado dive"), (0.0, None), (None, None)],
)
def test_a_slow_lens_spin_is_named_only_from_where_gravity_saw_the_camera_look(
    look: float | None, name: str | None
) -> None:
    signals = flight(10.0)
    rotation = signals.rotation.copy()
    rotation[round(2.0 * FPS) : round(6.0 * FPS), 2] = 150.0  # 600 degrees about the lens
    looks = () if look is None else tuple((t, look) for t in np.arange(2.0, 6.0, 0.5))
    found = Attitude(20.0, (), looks=looks)
    run = scored(dataclasses.replace(signals, rotation=rotation, attitude=found))
    names = [trick.name for combo in run.combos for trick in combo.tricks]
    if name is None:
        assert not {"trippy spin", "tornado dive"} & set(names)  # a roll over the ground
    else:
        assert names == [name]
