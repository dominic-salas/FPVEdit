"""Combo scoring and the replay overlay, on synthetic signals (no video, no model)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fpvedit.combo import (
    BAIL,
    Combo,
    ComboConfig,
    ComboRun,
    Trick,
    is_clean,
    run_from_json,
    run_to_json,
    score_combos,
    size_points,
    word_for,
)
from fpvedit.overlay import _time, ass_filter, ass_for_segments, ass_script, starburst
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


def test_the_same_trick_is_worth_less_each_time() -> None:
    run = scored(flight(seconds=60.0, flips=(5.0, 15.0, 25.0, 35.0, 45.0)))
    points = [c.tricks[0].points for c in run.combos]
    assert points == sorted(points, reverse=True)
    assert points[0] > points[-1]


def test_the_multiplier_is_capped() -> None:
    flips = tuple(5.0 + 1.0 * i for i in range(6))
    capped = scored(flight(flips=flips), ComboConfig(max_multiplier=3))
    (combo,) = capped.combos
    assert combo.points == sum(t.points for t in combo.tricks) * 3


def test_same_signals_give_the_same_score() -> None:
    signals = flight(flips=(5.0, 6.5, 14.0))
    assert scored(signals) == scored(signals)


def test_tricks_outside_usable_footage_do_not_count() -> None:
    signals = flight(flips=(5.0,))
    usable = everywhere(signals)
    usable[: round(10 * FPS)] = False
    assert score_combos(signals, usable).combos == ()


def test_chain_groups_repeats() -> None:
    tricks = tuple(
        Trick(float(i), i + 0.5, n, 1.0, True, 100)
        for i, n in enumerate(("back flip", "back flip", "roll"))
    )
    combo = Combo(tricks, 900, "NICE!", "57FF6B")
    assert combo.chain == "Back flip x2 + Roll"


def test_ass_times_are_centiseconds() -> None:
    assert _time(0.0) == "0:00:00.00"
    assert _time(61.257) == "0:01:01.26"
    assert _time(-3.0) == "0:00:00.00"


def test_starburst_has_two_corners_per_point() -> None:
    drawing = starburst(points=7)
    assert drawing.startswith("m ")
    assert len(drawing.split(" l ")[1].split()) == 2 * (2 * 7 - 1)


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
    assert "0:00:19.85" in whole  # the name pops in just before the turn
    assert "0:00:04.85" in cut
    assert "0:00:19.85" not in cut


def test_overlay_skips_combos_outside_the_cut_but_counts_their_points() -> None:
    run = scored(flight(seconds=60.0, flips=(5.0, 40.0)))
    cut = ass_script(run, start=35.0, end=50.0)
    first = run.combos[0]
    assert f"SCORE {first.points:,}" in cut
    whole = ass_script(run)
    assert cut.count("Dialogue:") < whole.count("Dialogue:")
    assert run.combos[1].word in cut


def test_overlay_of_an_empty_run_still_shows_the_score() -> None:
    assert "SCORE 0" in ass_script(ComboRun(1), start=0.0, end=10.0)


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
    other = run_to_json(run).replace('"version":1', '"version":99')
    assert run_from_json(other) is None
    assert run_from_json("not json") is None
    assert run_from_json('{"version": 1}') is None


def test_segments_are_cut_and_moved_to_where_they_land() -> None:
    trick = Trick(10.0, 10.5, "roll", 1.0, True, 250)
    run = ComboRun(1, (Combo((trick,), 250, "OK!", "7CF2FF"),))
    script = ass_for_segments(run, [(0.0, 2.0), (9.0, 12.0)], total=False)
    events = [line for line in script.splitlines() if line.startswith("Dialogue:")]
    # The trick at 10 s of the flight lands 1 s into the second segment, 3 s into the video.
    assert any(",0:00:02.85," in line and "ROLL" in line for line in events)
    assert all("SCORE" not in line for line in events)
    # Nothing is shown after the video ends (5 s).
    assert all(line.split(",")[2] <= "0:00:05.00" for line in events)


def test_a_long_chain_shows_its_end() -> None:
    from fpvedit.overlay import _tail

    chain = "Roll + Yaw spin + Back flip + Yaw spin + Back flip + Close pass"
    assert _tail(chain, 100) == chain
    short = _tail(chain, 36)
    assert len(short) <= 36
    assert short.startswith("... + ")
    assert short.endswith("Close pass")
