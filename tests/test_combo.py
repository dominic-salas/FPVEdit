"""Combo scoring and the replay overlay, on synthetic signals (no video, no model)."""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from fpvedit.attitude import Attitude
from fpvedit.combo import (
    BAIL,
    COMBO_VERSION,
    MAX_MULTIPLIER,
    TRICK_FACTORS,
    Combo,
    ComboConfig,
    ComboRun,
    Trick,
    base_points,
    combo_points,
    flight_of,
    is_clean,
    name_turns,
    run_from_json,
    run_to_json,
    score_combos,
    shorten_chain,
    specific_name,
    tier_of,
    trick_points,
    word_for,
)
from fpvedit.media import find_tools
from fpvedit.overlay import (
    OverlayConfig,
    _time,
    ass_filter,
    ass_for_segments,
    ass_script,
)
from fpvedit.rating import ClipSignals
from media_fixtures import ffmpeg_available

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


def test_every_trick_is_rated_on_the_three_scales() -> None:
    assert all(len(f) == 3 and all(0 <= x <= 5 for x in f) for f in TRICK_FACTORS.values())
    assert base_points("hover") < base_points("back flip") == base_points("front flip") == 100


@pytest.mark.parametrize(
    ("harder", "easier"),
    [
        # Crash risk: trippy spins (camera at the sky, close to the object) and skids.
        ("trippy spin", "laser flip"),
        ("trippy spin", "makita flip"),
        ("prop skid", "Rubix cube"),
        ("skidding", "barrel roll"),
        ("fakie prop skid", "prop skid"),
        # Movement the gyro has to show: more axes at once is more.
        ("rodeo flip", "laser flip"),
        ("laser flip", "Rubix cube"),
        ("Rubix cube", "corkscrew"),
        ("corkscrew", "barrel roll"),
        # Precision: a loop timed over an object beats a half loop and half roll in the open.
        ("power loop", "Immelmann"),
        ("Matty flip", "power loop"),
        ("trippy spin back flip", "trippy spin"),
    ],
)
def test_points_follow_movement_precision_and_risk(harder: str, easier: str) -> None:
    assert base_points(harder) > base_points(easier)


def test_names_the_tricktionary_lacks_count_as_a_flip() -> None:
    assert base_points("flip") == base_points("something new") == 100


def _tricks(*names: str) -> tuple[Trick, ...]:
    return tuple(
        Trick(float(i), i + 0.5, name, 1.0, True, trick_points(name))
        for i, name in enumerate(names)
    )


def test_a_repeated_trick_is_worth_less_each_time() -> None:
    combo = Combo(_tricks(*["roll"] * 6), 0, "", "")
    assert combo.values == (100, 50, 25, 12, 6, 3)
    assert combo.multiplier == 1


def test_no_number_of_back_flips_adds_up_to_a_laser_flip() -> None:
    spam = combo_points(_tricks(*["back flip"] * 85))
    assert spam < 2 * trick_points("back flip") < trick_points("Immelmann")
    assert spam < trick_points("laser flip")


def test_a_trick_repeated_in_later_combos_keeps_halving() -> None:
    lone = [(_tricks("back flip"), False) for _ in range(85)]
    combos = flight_of(lone)
    assert [c.points for c in combos[:4]] == [100, 50, 25, 12]
    assert sum(c.points for c in combos) < 2 * trick_points("back flip")
    # A bailed combo's tricks did not land, so they do not count as done before.
    bailed = flight_of([(_tricks("back flip"), True), (_tricks("back flip"), False)])
    assert bailed[1].points == 100


def test_only_different_tricks_raise_the_multiplier() -> None:
    assert Combo(_tricks("roll", "back flip", "roll", "yaw spin"), 0, "", "").multiplier == 3


def test_three_of_one_hard_trick_lose_to_a_hard_an_easy_and_a_medium_one() -> None:
    same = combo_points(_tricks("inverted yaw spin", "inverted yaw spin", "inverted yaw spin"))
    mixed = combo_points(_tricks("inverted yaw spin", "back flip", "tic-toc"))
    assert mixed > same


def test_variety_beats_repeating_an_easy_trick() -> None:
    assert combo_points(_tricks("back flip", "roll", "yaw spin")) > 3 * combo_points(
        _tricks("back flip", "back flip", "back flip")
    )


def test_a_lone_trick_is_worth_only_its_points_and_gets_no_tier() -> None:
    (trick,) = _tricks("trippy spin")
    assert combo_points((trick,)) == trick.points
    assert tier_of(trick.points, (trick,)) == -1
    assert word_for(trick.points, (trick,))[0] == "JUST ONE"


def test_one_trick_over_and_over_gets_no_tier() -> None:
    flips = _tricks("back flip", "back flip", "back flip")
    assert word_for(combo_points(flips), flips) == ("SAME TRICK", word_for(0, flips[:1])[1])


@pytest.mark.parametrize(
    ("points", "word"),
    [
        (0, "GOOD"),
        (599, "GOOD"),
        (600, "GREAT"),
        (3_999, "AWESOME"),
        (9_999, "PERFECT"),
        (24_999, "INSANE"),
        (10**6, "UNREAL"),
    ],
)
def test_streak_word_follows_the_points(points: int, word: str) -> None:
    assert word_for(points, _tricks("back flip", "roll"))[0] == word


def test_tier_colours_sweep_from_cool_to_hot() -> None:
    from fpvedit.combo import TIER_COLOURS

    def hue(rgb: str) -> float:
        import colorsys

        r, g, b = (int(rgb[i : i + 2], 16) / 255 for i in (0, 2, 4))
        return colorsys.rgb_to_hsv(r, g, b)[0] * 360

    # Read round the wheel from cyan: blue, violet, magenta, then orange and gold.
    hues = [(hue(c) - 180) % 360 for c in TIER_COLOURS]
    assert hues == sorted(hues)
    # Neighbouring tiers stay close, so the colours that follow each other go together,
    # and the whole sweep spans most of the wheel, so the streak visibly changes colour.
    assert all(b - a <= 80 for a, b in itertools.pairwise(hues))
    assert hues[-1] - hues[0] >= 180


def test_one_smooth_rotation_is_clean_and_a_stalled_one_is_not() -> None:
    assert is_clean(np.array([100.0, 400, 600, 400, 100]), ComboConfig())
    assert not is_clean(np.array([100.0, 600, 100, 600, 100]), ComboConfig())


def test_a_quiet_flight_has_no_combos() -> None:
    assert scored(flight()).combos == ()


def test_one_flip_is_acombo_of_one() -> None:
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
    assert combo.values == (combo.tricks[0].points, round(combo.tricks[1].points * 0.5))
    assert combo.points == sum(combo.values) * combo.multiplier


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
        ("back flip", 1.0, 100),
        ("double back flip", 2.0, 200),
        ("half roll", 0.5, 50),
        ("1 1/2 rolls", 1.5, 150),
        ("3x roll", 3.0, 300),
        ("rodeo flip", 1.0, 540),
        ("power loop", 1.0, 400),
    ],
)
def test_points_come_from_the_name(name: str, turns: float, points: int) -> None:
    assert name_turns(name) == turns
    assert trick_points(name) == points


def test_a_tricktionary_name_starting_with_double_is_that_trick_once() -> None:
    assert trick_points("double flip Matty") == base_points("double flip Matty") == 520
    assert trick_points("double flip inverted yaw spin") == 540


def test_the_multiplier_is_capped() -> None:
    names = ("back flip", "roll", "yaw spin", "power loop", "split-S", "tic-toc")
    many = _tricks(*names, "Matty flip", "corkscrew", "rodeo flip", "makita flip", "trippy spin")
    combo = Combo(many, 0, "", "")
    assert len({t.name for t in many}) == MAX_MULTIPLIER + 1
    assert combo.multiplier == MAX_MULTIPLIER
    assert combo_points(many) == sum(combo.values) * MAX_MULTIPLIER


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


def test_the_chain_shows_what_each_trick_added() -> None:
    combo = Combo(_tricks("back flip", "back flip", "roll"), 0, "", "")
    assert combo.chain == "Back flip 100 + Back flip 50 + Roll 100"


def test_ass_times_are_centiseconds() -> None:
    assert _time(0.0) == "0:00:00.00"
    assert _time(61.257) == "0:01:01.26"
    assert _time(-3.0) == "0:00:00.00"


def _scores(script: str) -> list[int]:
    """The flight scores a script shows, in order: "SCORE 001370"."""
    shown = [
        (line.split(",")[1], int(line[-6:])) for line in script.splitlines() if ",Score," in line
    ]
    return [value for _, value in sorted(shown)]


def test_overlay_shows_tricks_chain_word_and_total() -> None:
    run = scored(flight(flips=(5.0, 6.5)))
    script = ass_script(run)
    assert script.startswith("[Script Info]")
    assert "BACK FLIP" in script or "FLIP" in script
    assert run.combos[0].word in script
    assert _scores(script)[-1] == run.total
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
    assert _scores(cut)[0] == first.points
    whole = ass_script(run)
    assert cut.count("Dialogue:") < whole.count("Dialogue:")
    assert run.combos[1].word in cut


def test_overlay_of_an_empty_run_still_shows_the_score() -> None:
    assert _scores(ass_script(ComboRun(COMBO_VERSION), start=0.0, end=10.0)) == [0]


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH")
def test_filter_reads_a_script_whose_path_has_quotes_and_graph_characters(
    tmp_path: Path,
) -> None:
    # A Windows user folder like C:\Users\O'Brien, plus every character the filter graph
    # treats specially, must still reach the ass filter as one file name.
    folder = tmp_path / "O'Brien [x], y; z"
    folder.mkdir()
    script = folder / "it's.ass"
    script.write_text(ass_script(ComboRun(COMBO_VERSION), start=0.0, end=1.0), encoding="utf-8")
    graph = folder / "graph.txt"
    graph.write_text(f"[0:v]{ass_filter(script)}[v]", encoding="utf-8")
    result = subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=320x240:d=1"),
            *(find_tools().filter_script_option, str(graph), "-map", "[v]"),
            *("-frames:v", "1", "-f", "null", "-"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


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


def test_the_panel_lists_the_last_tricks_newest_first() -> None:
    from fpvedit.overlay import PANEL_ROWS

    run = _run(BIGGER)
    script = ass_script(run)
    last = run.combos[0].tricks[-1].end
    rows = [
        line
        for line in script.splitlines()
        if line.startswith("Dialogue:") and ",Row," in line and line.split(",")[1] == _time(last)
    ]
    names = [re.sub(r"{[^}]*}", "", line.split(",,0,0,0,,")[1]).split("  +")[0] for line in rows]
    names = [n for n in names if not n.startswith("+")]  # what the newest added
    expected = [t.name.upper() for t in run.combos[0].tricks[-PANEL_ROWS:]][::-1]
    assert names == expected


def test_everything_is_drawn_inside_a_4_3_picture() -> None:
    from fpvedit.overlay import PAD

    run = scored(flight(flips=(5.0, 6.5)))
    config = OverlayConfig(width=1920, height=1080, area=(240, 0, 1440, 1080))
    script = ass_script(run, config=config)
    xs = [int(x) for x in re.findall(r"\\pos\((\d+),", script)]
    assert xs and max(xs) <= 240 + 1440
    assert any(x == 240 + PAD for x in xs)  # the panel hugs the picture's left edge
    # Whatever slides in from outside the picture is clipped to it.
    outside = [
        line
        for line in script.splitlines()
        if any(int(x) < 240 for x in re.findall(r"\\pos\((-?\d+),", line))
    ]
    assert outside and all(r"\clip(240,0,1680,1080)" in line for line in outside)


def _run(*combos: tuple[str, ...], gap: float = 10.0) -> ComboRun:
    from fpvedit.combo import combo_of

    built = []
    for k, names in enumerate(combos):
        tricks = tuple(
            Trick(k * gap + i, k * gap + i + 0.5, name, 1.0, True, trick_points(name))
            for i, name in enumerate(names)
        )
        built.append(combo_of(tricks, False))
    return ComboRun(COMBO_VERSION, tuple(built))


BIG = ("back flip", "power loop", "rodeo flip", "tic-toc", "split-S", "makita flip")
BIGGER = (*BIG, "trippy spin", "inverted yaw spin", "corkscrew", "Matty flip", "roll")


def test_the_points_show_the_capped_multiplier() -> None:
    script = ass_script(_run(BIGGER))
    assert f"  x{MAX_MULTIPLIER + 1}" not in script
    assert f"  x{MAX_MULTIPLIER}" in script


def test_the_streak_word_changes_on_the_banner_as_tricks_land() -> None:
    run = _run(BIGGER)
    script = ass_script(run)
    banner = [line for line in script.splitlines() if ",Banner," in line]
    words = [
        w
        for w in ("GOOD", "GREAT", "AWESOME", "PERFECT", "INSANE", "UNREAL")
        if any(line.endswith("}" + w) for line in banner)
    ]
    assert len(words) >= 4  # it climbs through the tiers trick by trick
    assert run.combos[0].word == "UNREAL"


def test_a_lone_trick_gets_no_banner_until_it_says_so() -> None:
    run = _run(("trippy spin",))
    script = ass_script(run)
    banner = [line for line in script.splitlines() if ",Banner," in line]
    assert banner and all(line.endswith("}JUST ONE") for line in banner)
    landed = _time(run.combos[0].tricks[0].end)
    assert not any(line.split(",")[1] == landed for line in banner)


def test_a_lone_trick_says_so_in_grey() -> None:
    script = ass_script(_run(("trippy spin",)))
    from fpvedit.combo import LONE_COLOUR
    from fpvedit.overlay import _colour

    assert "JUST ONE" in script
    assert _colour(LONE_COLOUR) in script


def _heat(run: ComboRun) -> list[tuple[float, float, int]]:
    lines = ass_script(run).splitlines()
    return [
        (float(a), float(b), int(tier))
        for _, _, a, b, tier in (line.split() for line in lines if line.startswith("; heat "))
    ]


def test_heat_only_burns_for_big_streaks_and_grows_with_them() -> None:
    assert _heat(_run(("back flip", "roll"))) == []
    assert _heat(_run(("back flip", "roll", "yaw spin", "power loop"))) == []
    big, bigger = _heat(_run(BIG)), _heat(_run(BIGGER))
    assert big and min(tier for *_, tier in big) >= 3
    assert max(tier for *_, tier in bigger) > max(tier for *_, tier in big)
    # One span after another, never two at once.
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(bigger))


def test_the_heat_is_left_out_of_what_libass_draws() -> None:
    script = ass_script(_run(BIGGER))
    drawn = [line for line in script.splitlines() if line.startswith("Dialogue")]
    assert all(",Heat," not in line for line in drawn)


def test_the_filter_burns_the_heat_the_script_asks_for(tmp_path: Path) -> None:
    script = tmp_path / "o.ass"
    script.write_text(ass_script(_run(BIGGER)), encoding="utf-8")
    text = ass_filter(script)
    assert "geq=" in text and "overlay=" in text
    assert text.index("overlay=") < text.index("ass=")  # under the words
    first = _heat(_run(BIGGER))[0]
    assert f"between(t,{first[0]:.3f}," in text
    calm = tmp_path / "calm.ass"
    calm.write_text(ass_script(_run(("back flip", "roll"))), encoding="utf-8")
    assert ass_filter(calm).startswith("ass=")


def _frame(video: Path, number: int, size: tuple[int, int]) -> np.ndarray:
    import subprocess

    raw = subprocess.run(
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-i", str(video)),
            *("-vf", f"select='eq(n,{number})'", "-frames:v", "1"),
            *("-f", "rawvideo", "-pix_fmt", "rgb24", "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout
    width, height = size
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).astype(int)


@pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg")
def test_the_heat_glow_renders_warm_edges_only_while_it_lasts(tmp_path: Path) -> None:
    """A grey picture with the heat burned in: during the streak its bottom edge turns
    warm (red above blue) and its middle stays grey; before it, nothing changes."""
    import subprocess

    from fpvedit.overlay import heat_filter

    graph = "[0:v]" + heat_filter([(1.0, 2.0, 5)], (0.0, 0.0, 1.0, 1.0)) + "null[v]"
    video = tmp_path / "heat.mkv"
    subprocess.run(
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-y"),
            *("-f", "lavfi", "-i", "color=c=gray:s=320x240:r=10:d=2"),
            *("-filter_complex", graph, "-map", "[v]", "-c:v", "ffv1", str(video)),
        ],
        check=True,
    )
    before, during = _frame(video, 5, (320, 240)), _frame(video, 15, (320, 240))
    grey = int(before[120, 160, 0])
    assert np.abs(before - grey).max() <= 6  # still plain grey
    bottom, middle = during[-6:, 40:-40], during[100:140, 120:200]
    assert (bottom[..., 0] - bottom[..., 2]).mean() > 40  # warm
    assert np.abs(middle - grey).max() <= 6  # the middle is left alone


def test_each_kind_of_trick_lands_with_its_own_effect() -> None:
    from fpvedit.overlay import _sparks

    def shape(name: str) -> tuple[object, ...]:
        """What the burst does, not where its random sparks fall: whether they circle the
        name, stream sideways, stand still or start one after another."""
        sparks = _sparks(name, 2, (960, 800), "FF9A1F", "seed")

        def reach(path: Callable[[float], tuple[float, float]], u: float) -> float:
            x, y = path(u)
            return math.hypot(x - 960, y - 800)

        circles = all(0.9 < reach(s.path, 1.0) / reach(s.path, 0.0) < 1.5 for s in sparks)
        level = all(abs(s.path(1.0)[1] - s.path(0.0)[1]) < 1 for s in sparks)
        still = all(math.dist(s.path(0.0), s.path(1.0)) < 60 for s in sparks)
        starts = len({round(s.delay_s, 3) for s in sparks})
        return circles, level, still, starts

    names = ("back flip", "roll", "yaw spin", "power loop", "tic-toc", "trippy spin")
    shapes = {shape(name) for name in names}
    assert len(shapes) == len(names)


def test_bigger_streaks_land_with_bigger_bursts() -> None:
    from fpvedit.overlay import _landing

    small = _landing(5.0, "roll", 0, (960, 800), "FFE29A", OverlayConfig())
    big = _landing(5.0, "roll", 5, (960, 800), "E0123F", OverlayConfig())
    assert len(big) > len(small)


def test_the_overlay_uses_one_palette_and_no_diamonds() -> None:
    from fpvedit.combo import BAIL_COLOUR, LONE_COLOUR, TIER_COLOURS
    from fpvedit.overlay import GOLD, INK, PANEL, TINT, WHITE, _colour, _mix

    script = ass_script(_run(("roll",), ("back flip", "roll"), BIGGER))
    allowed = {
        _colour(c).upper() for c in (*TIER_COLOURS, GOLD, INK, LONE_COLOUR, BAIL_COLOUR, "FFFFFF")
    }
    # The panel's glass is tinted with the streak's colour.
    allowed |= {
        _colour(_mix(PANEL, c, TINT)).upper() for c in (*TIER_COLOURS, LONE_COLOUR, BAIL_COLOUR)
    }
    # The banner is lit along its top and shaded along its bottom (white as it blinks), and
    # the chain bar's spent blocks are lighter glass.
    lit = (*TIER_COLOURS, LONE_COLOUR, WHITE)
    allowed |= {_colour(_mix(c, WHITE, 0.45)).upper() for c in lit}
    allowed |= {_colour(_mix(c, INK, 0.35)).upper() for c in lit}
    allowed.add(_colour(_mix(PANEL, WHITE, 0.2)).upper())
    used = {f"&H00{m.upper()}" for m in re.findall(r"\\[13]c&H00([0-9A-Fa-f]{6})", script)}
    used |= {m.upper() for m in re.findall(r"\\[13]c(&H[0-9A-Fa-f]{8})", script)}
    assert used <= allowed
    # Square pixels only: no curves, slanted edges, blur or fades.
    assert not re.search(r"\\(blur|fad|frz|fax|move|t\()", script)
    for drawing in re.findall(r"\\p1}(.*)", script):
        for corners in drawing.split("m ")[1:]:
            values = [float(v) for v in corners.replace("l", " ").split()]
            points = list(zip(values[::2], values[1::2], strict=True))
            assert all(
                a[0] == b[0] or a[1] == b[1] for a, b in itertools.pairwise([*points, points[0]])
            )


@pytest.mark.parametrize("version", [2, 3, 4])
def test_old_combos_are_scored_by_the_new_rules(version: int) -> None:
    old = run_to_json(_run(("back flip", "back flip", "roll"))).replace(
        f'"version":{COMBO_VERSION}', f'"version":{version}'
    )
    assert f'"version":{version}' in old
    run = run_from_json(old)
    assert run is not None
    assert run.version == COMBO_VERSION
    (combo,) = run.combos
    assert combo.points == (100 + 50 + 100) * 2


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
    ("name", "turn", "named"),
    [
        ("flip", (330.0, 20.0, 40.0), "back flip"),
        ("flip", (-300.0, 10.0, 60.0), "front flip"),
        ("flip", (-200.0, 10.0, 250.0), "roll"),
        ("flip", (40.0, 340.0, 20.0), "yaw spin"),
        ("double flip", (700.0, 10.0, 30.0), "double back flip"),
        ("back flip", (10.0, 0.0, 350.0), "back flip"),  # a named trick keeps its name
        ("rodeo flip", (300.0, 0.0, 200.0), "rodeo flip"),
        ("flip", None, "flip"),  # nothing measured to go by
    ],
)
def test_a_plain_flip_is_named_by_its_strongest_axis(
    name: str, turn: tuple[float, float, float] | None, named: str
) -> None:
    assert specific_name(name, turn) == named


def test_a_blurred_back_flip_is_the_same_trick_as_a_clear_one() -> None:
    from fpvedit.combo import combo_of

    clear = Trick(1.0, 1.5, "back flip", 1.0, True, 100, (350.0, 5.0, 10.0))
    blurred = Trick(2.0, 2.5, "flip", 1.0, True, 100, (320.0, 30.0, 40.0))
    stored = run_to_json(ComboRun(COMBO_VERSION, (combo_of([clear, blurred]),)))
    run = run_from_json(stored)
    assert run is not None
    tricks = run.combos[0].tricks
    assert [t.name for t in tricks] == ["back flip", "back flip"]
    assert run.combos[0].multiplier == 1  # one trick, repeated


def test_every_combo_name_the_recognizer_gives_scores_from_the_tricktionary() -> None:
    from fpvedit.tricks import COMBOS, LASER, MAKITA, PATTERNS, REVERSE_S, RODEO

    names = {LASER, RODEO, MAKITA, *COMBOS.values(), *PATTERNS, "corkscrew", REVERSE_S}
    # Each is found in the Tricktionary, not scored as a plain flip.
    assert all(base_points(name) > base_points("back flip") for name in names)
    assert base_points(LASER) > base_points("roll")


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


def _panel_rect(config: OverlayConfig) -> tuple[float, float, float, float]:
    from fpvedit.overlay import PANEL_H, _panel_at

    panel = _panel_at(config)
    return panel.left, panel.banner, panel.left + panel.width, panel.banner + PANEL_H


def _hits(rect: tuple[float, ...], config: OverlayConfig) -> bool:
    from fpvedit.overlay import _osd_rects

    left, top, right, bottom = rect
    return any(
        min(right, r) > max(left, a) and min(bottom, b) > max(top, t)
        for a, t, r, b in _osd_rects(config)
    )


# OSD layouts pilots fly with: items in the corners, a crowded left side, a crowded right
# side, a column down the middle-left, and none.
LAYOUTS = {
    "corners": ((0.03, 0.03, 0.2, 0.05), (0.77, 0.03, 0.2, 0.05), (0.03, 0.9, 0.2, 0.06)),
    "left side": tuple((0.02, t / 10, 0.25, 0.06) for t in range(1, 9)),
    "right side": tuple((0.73, t / 10, 0.25, 0.06) for t in range(1, 9)),
    "middle left": ((0.05, 0.42, 0.15, 0.06), (0.05, 0.55, 0.15, 0.06)),
    "none": (),
}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_the_panel_and_score_keep_clear_of_any_osd_layout(layout: str) -> None:
    from fpvedit.overlay import _panel_at

    config = OverlayConfig(width=1920, height=1080, area=(240, 0, 1440, 1080), osd=LAYOUTS[layout])
    panel = _panel_at(config)
    assert not panel.shade and not _hits(_panel_rect(config), config)
    align, x, y = panel.score
    right, bottom = align in (3, 9), align in (1, 3)
    from fpvedit.overlay import SCORE_H, SCORE_W

    score = (x - SCORE_W if right else x, y - SCORE_H if bottom else y)
    assert not _hits((*score, score[0] + SCORE_W, score[1] + SCORE_H), config)


def test_the_panel_goes_to_the_right_when_the_left_is_taken() -> None:
    from fpvedit.overlay import _panel_at

    left = OverlayConfig(osd=LAYOUTS["left side"])
    assert _panel_at(left).right
    assert not _panel_at(OverlayConfig(osd=LAYOUTS["right side"])).right
    # Drawn on the right, it slides in from the right edge.
    script = ass_script(_run(BIGGER), config=left)
    panel = [line for line in script.splitlines() if re.search(r",(Row|Banner|Points),", line)]
    xs = [int(x) for line in panel for x in re.findall(r"\\pos\((\d+),", line)]
    assert len(xs) == len(panel) and all(1920 - 600 <= x <= 1920 + 600 for x in xs)
    assert max(xs) - min(xs) > 300  # its first step is most of the way out


def test_a_crowded_osd_gets_a_near_solid_panel_as_a_last_resort() -> None:
    from fpvedit.overlay import PANEL_ALPHA, SHADE_ALPHA, _panel_at

    crowded = tuple((s / 10, t / 10, 0.08, 0.08) for s in range(10) for t in range(10))
    config = OverlayConfig(osd=crowded)
    assert _panel_at(config).shade
    script = ass_script(_run(BIGGER), config=config)
    assert f"\\1a&H{SHADE_ALPHA:02X}&" in script
    clear = ass_script(_run(BIGGER), config=OverlayConfig())
    assert f"\\1a&H{PANEL_ALPHA:02X}&" in clear and f"\\1a&H{SHADE_ALPHA:02X}&" not in clear


@pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg")
def test_washes_and_bursts_leave_the_osd_alone(tmp_path: Path) -> None:
    """A grey picture with an OSD item in it: a tier's colour wash, burned in by libass,
    tints the picture but not the item's box."""
    import subprocess

    from fpvedit.overlay import Event, _flash

    config = OverlayConfig(width=320, height=240, osd=((0.1, 0.1, 0.25, 0.1),))
    flash = _flash(0.0, "38D9FF", 5, config)[0]
    long = Event(flash.layer, 0.0, 2.0, flash.style, flash.text)
    header = ass_script(ComboRun(COMBO_VERSION), end=0.0, total=False, config=config)
    script = tmp_path / "wash.ass"
    script.write_text(
        header + f"Dialogue: 0,0:00:00.00,0:00:02.00,{long.style},,0,0,0,,{long.text}\n"
    )
    video = tmp_path / "wash.mkv"
    subprocess.run(
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-y"),
            *("-f", "lavfi", "-i", "color=c=gray:s=320x240:r=10:d=1"),
            *("-vf", ass_filter(script), "-c:v", "ffv1", str(video)),
        ],
        check=True,
    )
    frame = _frame(video, 5, (320, 240))
    grey = 128
    item = frame[28:46, 38:110]  # inside the item's box (32..112 x 24..48), clear of its margin
    outside = frame[150:200, 150:250]
    assert np.abs(item - grey).max() <= 8  # the OSD item is untouched
    assert np.abs(outside - grey).max() > 20  # the rest of the picture is washed


def _boxes_in(line: str) -> list[tuple[float, float, float, float]]:
    """The boxes (left, top, right, bottom) a line of the script draws, on its canvas."""
    x, y = (int(v) for v in re.findall(r"\\pos\((-?\d+),(-?\d+)\)", line)[0])
    boxes = []
    for part in line.split("\\p1}")[1].split("m ")[1:]:
        values = [float(v) for v in part.replace("l", " ").split()]
        xs, ys = values[::2], values[1::2]
        boxes.append((x + min(xs), y + min(ys), x + max(xs), y + max(ys)))
    return boxes


@pytest.mark.parametrize("layout", LAYOUTS)
def test_no_spark_touches_the_osd_or_leaves_the_picture(layout: str) -> None:
    from fpvedit.overlay import _landing

    config = OverlayConfig(width=1920, height=1080, area=(240, 0, 1440, 1080), osd=LAYOUTS[layout])
    for name in ("back flip", "roll", "yaw spin", "power loop", "tic-toc", "split-S"):
        boxes = [
            box
            for event in _landing(5.0, name, 5, (540, 700), "FF6B2C", config)
            for box in _boxes_in(event.text)
        ]
        assert boxes
        assert not any(_hits(box, config) for box in boxes)
        assert all(a >= 240 and b >= 0 and c <= 1680 and d <= 1080 for a, b, c, d in boxes)


def test_a_vertical_clip_knows_where_the_osd_ends_up() -> None:
    from fpvedit.overlay import filled

    # 1920x1080 fills 1080x1920 at 16/9 its size: 3413 wide, 1167 cut off on each side.
    items = ((0.45, 0.1, 0.1, 0.05), (0.02, 0.5, 0.1, 0.05), (0.3, 0.8, 0.1, 0.05))
    seen = filled(OverlayConfig(osd=items))
    assert (seen.width, seen.height, seen.area) == (1080, 1920, None)
    middle, cut = seen.osd  # the one at the far left is outside the frame
    assert middle == pytest.approx((0.342, 0.1, 0.316, 0.05), abs=0.001)
    assert cut == pytest.approx((0.0, 0.8, 0.184, 0.05), abs=0.001)
    # Black bars at the sides are cut off; bars above and below stay, and stay undrawn on.
    sides = filled(OverlayConfig(area=(240, 0, 1440, 1080), osd=((0.4, 0.1, 0.2, 0.05),)))
    assert sides.area is None
    assert sides.osd[0] == pytest.approx((0.263, 0.1, 0.474, 0.05), abs=0.001)
    assert filled(OverlayConfig(area=(0, 108, 1920, 864))).area == (0, 192, 1080, 1536)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("area", [None, (240, 0, 1440, 1080), (0, 108, 1920, 864)])
def test_a_vertical_clip_keeps_clear_of_any_osd_layout(
    layout: str, area: tuple[int, int, int, int] | None
) -> None:
    from fpvedit.overlay import _landing, _panel_at, filled

    # The layouts' items, and what sits in the middle of most: warnings, a timer, crosshairs.
    centre = ((0.4, 0.06, 0.2, 0.05), (0.47, 0.48, 0.06, 0.05), (0.38, 0.85, 0.24, 0.05))
    config = filled(OverlayConfig(area=area, osd=(*LAYOUTS[layout], *centre)))
    panel = _panel_at(config)
    assert not panel.shade and not _hits(_panel_rect(config), config)
    x, y, width, height = config.box
    left, top, right, bottom = _panel_rect(config)
    assert x <= left and y <= top and right <= x + width and bottom <= y + height
    for event in _landing(5.0, "roll", 5, (540, 900), "FF6B2C", config):
        assert not any(_hits(box, config) for box in _boxes_in(event.text))


def test_everything_lands_on_whole_pixels_of_a_720p_and_a_1080p_picture() -> None:
    from fpvedit.overlay import PX, canvas_for

    assert (PX * 720 / 1080).is_integer()
    script = ass_script(_run(BIGGER, ("roll",)), config=canvas_for(1280, 720))
    places = [int(v) for at in re.findall(r"\\pos\((-?\d+),(-?\d+)\)", script) for v in at]
    assert places and all(place % PX == 0 for place in places)
    sizes = [int(size) for size in re.findall(r"\\fs(\d+)", script)]
    assert sizes and all(size % (20 * PX) == 0 for size in sizes)


def test_the_chain_bar_empties_when_the_time_to_link_runs_out() -> None:
    from fpvedit.overlay import BAR_BLOCKS, _chain_bar

    events = [e for e in _chain_bar(10.0, (10.0, 20.0), (0, 0), 528, "38D9FF", "") if e.layer == 6]
    blocks = [len(_boxes_in(e.text)) for e in events]
    assert blocks == list(range(BAR_BLOCKS, 0, -1))
    assert events[-1].end == pytest.approx(10.0 + ComboConfig().link_gap_s)
    # A trick that lands sooner fills it again.
    cut = _chain_bar(10.0, (10.0, 11.0), (0, 0), 528, "38D9FF", "")
    assert max(e.end for e in cut) == 11.0


@pytest.mark.parametrize("name", sorted(TRICK_FACTORS))
def test_every_trick_name_fits_the_panel(name: str) -> None:
    from fpvedit.overlay import PAD, PANEL_W, _lines_of, text_width

    inner = PANEL_W - 2 * PAD
    size, lines = _lines_of(name.upper(), inner)
    assert " ".join(lines) == name.upper()  # nothing is cut off
    assert max(text_width(line) for line in lines) * size <= inner


@pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg")
def test_the_words_are_drawn_in_the_pixel_font(tmp_path: Path) -> None:
    """The score burned into a grey 720p picture is hard pixels: nearly every one is the
    grey, the outline's dark or a word's own colour (libass places letters to an eighth of a
    pixel, so a few edges mix). A missing font falls back to a smooth one and fails."""
    import subprocess

    from fpvedit.overlay import canvas_for

    script = tmp_path / "score.ass"
    script.write_text(ass_script(ComboRun(COMBO_VERSION), config=canvas_for(1280, 720)))
    video = tmp_path / "score.mkv"
    subprocess.run(
        [
            *("ffmpeg", "-nostdin", "-v", "error", "-y"),
            *("-f", "lavfi", "-i", "color=c=gray:s=1280x720:r=10:d=1,format=gbrp"),
            *("-vf", ass_filter(script), "-c:v", "ffv1", str(video)),
        ],
        check=True,
    )
    corner = _frame(video, 5, (1280, 720))[:60, :300].reshape(-1, 3)
    grey = corner[0]
    drawn = corner[np.abs(corner - grey).max(axis=1) > 12]
    wanted = np.array([(0x16,) * 3, (0xFF,) * 3, (0xB9, 0xB7, 0xCC)])
    off = np.abs(drawn[:, None] - wanted[None]).max(axis=2).min(axis=1)
    assert len(drawn) > 2000
    assert (off <= 12).mean() > 0.85
