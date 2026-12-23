"""The trick reader: attitude track, strokes, dictionary and whole-flight decoder.

Most checks fly simulated flights (`trickreader.simulate`): a quad flying ordinary
stretches and scripted tricks with pilot sloppiness, logged by a tilted action camera
with noise. They prove the reader follows its dictionary through that noise; real
flights check the dictionary itself.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from fpvedit.combo import read_tricks
from fpvedit.trickreader import (
    decode,
    from_gyro,
    from_picture,
    perches,
    read_track,
    simulate,
    strokes,
)
from fpvedit.trickreader.decode import strictness
from fpvedit.trickreader.dictionary import TRICKS, Step, TrickDef
from fpvedit.trickreader.strokes import Stroke
from fpvedit.trickreader.track import Track, body_from_camera, uptilt_from_turns


def _read(names: list[str], seed: int) -> tuple[simulate.Flight, list[tuple[str, float, float]]]:
    flight = simulate.flight(names, seed=seed, gap_s=3.0)
    track = from_gyro(flight.times, flight.gyro, flight.accel)
    reading = read_track(track)
    return flight, [(r.name, r.start, r.end) for r in reading.tricks]


def _names_at(read: list[tuple[str, float, float]], start: float, end: float) -> list[str]:
    return [name for name, a, b in read if a < end + 0.3 and b > start - 0.3]


@pytest.mark.parametrize("seed", [11, 12])
def test_every_scripted_trick_is_read_by_name(seed: int) -> None:
    names = list(simulate.SCRIPTS)
    order = list(np.random.default_rng(seed).permutation(names))
    flight, read = _read(order, seed)
    right = sum(name in _names_at(read, a, b) for name, a, b in flight.tricks)
    # The simulated pilot is sloppy on purpose; nearly every trick must still be named.
    assert right >= len(names) - 2, (flight.tricks, read)


def test_ordinary_flying_names_no_tricks() -> None:
    sim = simulate.Simulator(seed=5, uptilt=28.0)
    sim.cruise(1.5)
    sim.ordinary(90.0)
    flight = sim.log()
    track = from_gyro(flight.times, flight.gyro, flight.accel)
    assert read_track(track).tricks == ()


def test_gravity_from_the_push_tracks_the_true_attitude() -> None:
    sim = simulate.Simulator(seed=7, uptilt=25.0)
    sim.cruise(2.0)
    for name in ("Rubix cube", "power loop", "makita flip"):
        sim.ordinary(4.0)
        sim.trick(name)
    flight = sim.log()
    track = from_gyro(flight.times, flight.gyro, flight.accel)
    # The simulator's true upright cosine at every sample, resampled to the track's rate.
    true_up = []
    orientation = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    for rate in sim.rates:
        true_up.append(float((orientation @ simulate.BODY_UP) @ simulate.UP))
        orientation = orientation @ simulate._rotation(np.radians(rate) * sim.dt)
    picks = (np.arange(len(track)) * sim.rate / track.rate_hz).astype(np.int64)
    picks = picks[picks < len(true_up)]
    truth = np.asarray(true_up)[picks]
    error = np.abs(track.upright[: len(truth)] - truth)
    assert float(np.nanmedian(error)) < 0.05
    assert float(np.nanpercentile(error, 95)) < 0.3


def test_uptilt_is_found_from_rolls_and_spins() -> None:
    flight = simulate.flight(["roll", "yaw spin", "double roll", "yaw spin"], seed=3)
    found = uptilt_from_turns(flight.gyro, 500.0)
    assert found is not None
    assert abs(found - flight.uptilt) < 4.0


def test_a_rubix_cube_is_three_strokes_and_a_laser_flip_one() -> None:
    _, read = _read(["Rubix cube", "laser flip"], seed=21)
    assert [name for name, _, _ in read] == ["Rubix cube", "laser flip"]


def test_left_and_right_versions_read_the_same() -> None:
    for seed in (31, 32, 33, 34):
        flight, read = _read(["roll", "tic-toc", "makita flip"], seed)
        for name, a, b in flight.tricks:
            assert name in _names_at(read, a, b), (seed, name, read)


def _stroke(axis: tuple[float, float, float], degrees: float, start: float, **kw: float) -> Stroke:
    seconds = kw.pop("seconds", 0.5)
    values = {
        "push": 0.5,
        "up_start": 1.0,
        "up_end": 1.0,
        "up_mid": 1.0,
        "side": 0.0,
        "nose": 0.0,
        "look": 0.0,
        "axis_elevation": 0.0,
        "sure": 1.0,
    }
    values.update(kw)
    size = math.sqrt(sum(a * a for a in axis))
    unit = (axis[0] / size, axis[1] / size, axis[2] / size)
    return Stroke(
        start, start + seconds, unit, degrees, degrees / seconds, degrees / seconds * 1.5, **values
    )


def test_unexplained_turning_gets_no_name() -> None:
    half_flip = _stroke((1, 0, 0), 180, 0.0)
    assert decode([half_flip]).tricks == ()


def test_a_trick_must_start_and_end_upright_when_gravity_says() -> None:
    upside_down = _stroke((1, 0, 0), 360, 0.0, up_start=-0.9, up_end=-0.9)
    level = _stroke((1, 0, 0), 360, 2.0)
    names = [r.name for r in decode([upside_down, level]).tricks]
    assert names == ["back flip"]


def test_tolerances_tighten_with_points() -> None:
    assert strictness(100) > strictness(400) > strictness(600)
    sloppy = [
        _stroke((1, 0, 0), 180, 0.0, seconds=0.3),
        _stroke((0, 0, 1), 300, 0.3, seconds=0.45),
        _stroke((1, 0, 0), 180, 0.75, seconds=0.3),
    ]
    # 60 degrees short on the roll: fine for a plain roll's tolerance, too loose for a
    # rubix cube's.
    assert [r.name for r in decode(sloppy).tricks] != ["Rubix cube"]
    clean = [*sloppy[:1], _stroke((0, 0, 1), 350, 0.3, seconds=0.45), sloppy[2]]
    assert [r.name for r in decode(clean).tricks] == ["Rubix cube"]


def test_a_makita_needs_the_quad_on_its_side() -> None:
    flat = _stroke((0, 1, 0), 360, 0.0, axis_elevation=85.0)
    side = _stroke((0, 1, 0), 360, 2.0, axis_elevation=10.0, up_start=0.1, up_end=-0.1)
    assert [r.name for r in decode([flat, side]).tricks] == ["yaw spin", "makita flip"]


def test_a_power_loop_needs_the_push() -> None:
    punched = _stroke((1, 0, 0), 360, 0.0, seconds=1.4, push=2.2)
    cut = _stroke((1, 0, 0), 360, 3.0, seconds=0.55, push=0.4)
    assert [r.name for r in decode([punched, cut]).tricks] == ["power loop", "back flip"]


def test_a_half_turn_counts_by_where_it_took_the_quad() -> None:
    # As flown on 2026-12-08 at 1:35: 231 degrees of pitch to get upside down, a turn and a
    # third of yaw there, and 122 degrees of roll to come out.
    flown = [
        _stroke((1, 0, 0), 231, 0.0, up_start=0.77, up_end=-0.92),
        _stroke((0, 1, 0), 483, 0.5, seconds=0.7, up_start=-0.91, up_end=-0.91),
        _stroke((0, -38, 116), 122, 1.2, seconds=0.3, up_start=-0.89, up_end=0.62),
    ]
    assert [r.name for r in decode(flown).tricks] == ["inverted yaw spin"]
    level = [replace(s, up_start=1.0, up_end=1.0) for s in flown]
    assert "inverted yaw spin" not in [r.name for r in decode(level).tricks]


def test_a_yaw_through_upright_is_not_a_makita() -> None:
    # As read on 2026-12-08's goggles: on its side at both ends, upright in between.
    flown = [
        _stroke((-61, -99, 0), 116, 0.0, seconds=0.27, up_start=-0.51, up_end=0.84),
        _stroke((0, -1, 0), 273, 0.27, seconds=0.35, up_start=0.84, up_end=0.2),
    ]
    assert "makita flip" not in [r.name for r in decode(flown).tricks]


def test_a_trippy_spin_looks_clearly_up() -> None:
    spin = _stroke((0, 231, -235), 330, 0.0, seconds=2.0, look=12.0)
    up = _stroke((0, 231, -235), 330, 0.0, seconds=2.0, look=32.0)
    assert decode([spin]).tricks == ()
    assert [r.name for r in decode([up]).tricks] == ["trippy spin"]


def test_a_spin_looking_at_the_ground_is_not_a_roll() -> None:
    # 2026-12-08 at 80.5 s: a yaw spin flown on the roll stick, facing the ground.
    down = {"up_start": 0.46, "up_mid": 0.1, "up_end": 0.1, "look": -70.0}
    spin = _stroke((21, 82, -430), 438, 0.0, seconds=1.9, spin=419.0, up_low=-0.6, **down)
    roll = _stroke((0, 0, 1), 360, 4.0, seconds=0.5, spin=30.0, up_low=-0.9)
    assert [r.name for r in decode([replace(spin, peak=801.0), roll]).tricks] == [
        "yaw spin",
        "roll",
    ]


def test_a_half_yaw_and_a_roll_are_a_vanny_roll() -> None:
    steps = [_stroke((0, -1, 0), 170, 0.0), _stroke((0, 0, 1), 370, 0.5, push=1.5, seconds=1.4)]
    assert [r.name for r in decode(steps).tricks] == ["Vanny roll"]


def test_a_split_s_has_to_drop() -> None:
    steps = [
        _stroke((0, 0, 1), 178, 0.0, up_end=-0.9),
        _stroke((1, 0, 0), 175, 0.5, up_start=-0.9, push=2.0),
    ]
    flat = np.zeros((400, 3))
    up = np.tile([0.0, -1.0, 0.0], (400, 1))
    ones = np.ones(400)
    track = Track(200.0, 0.0, flat, up, ones, ones, "gyro", climb=-3.0 * ones)
    assert [r.name for r in decode(steps, track).tricks] == ["split-S"]
    assert decode(steps, replace(track, climb=ones)).tricks == ()


def test_height_is_read_from_the_push() -> None:
    sim = simulate.Simulator(seed=60, uptilt=28.0)
    sim.cruise(2.0)
    for name in ("split-S", "back flip", "split-S"):
        sim.ordinary(3.0)
        sim.cruise(1.0)
        sim.trick(name)
    sim.ordinary(3.0)
    flight = sim.log()
    track = from_gyro(flight.times, flight.gyro, flight.accel)
    drops = [track.rise(start, end) for _, start, end in flight.tricks]
    assert drops[0] < -2 and drops[2] < -2 and drops[1] > 0


def test_a_punched_flip_is_not_a_power_loop() -> None:
    # As flown on 2026-12-06: 4 g just before, then snapped round at 830 deg/s.
    snapped = _stroke((1, 0, 0), 382, 0.0, seconds=0.65, push=2.0)
    assert [r.name for r in decode([snapped]).tricks] == ["back flip"]


def test_a_roll_in_fast_flight_is_not_a_tornado_dive() -> None:
    # The nose is 50 degrees down in fast flight; the up-tilted camera still looks ahead.
    roll = _stroke((0, 0, 1), 360, 0.0, seconds=0.5, nose=-50.0, look=-25.0, push=2.2)
    assert [r.name for r in decode([roll]).tricks] == ["roll"]


def test_an_accelerometer_logged_the_other_way_round_is_put_right() -> None:
    flight = simulate.flight(["back flip", "roll", "power loop"], seed=9)
    usual = from_gyro(flight.times, flight.gyro, flight.accel)
    turned = from_gyro(flight.times, flight.gyro, flight.accel * np.array([-1.0, 1.0, -1.0]))
    assert np.allclose(usual.up, turned.up)


def test_dictionary_steps_are_well_formed() -> None:
    known_axes = {
        "pitch",
        "roll",
        "yaw",
        "pitch+roll",
        "pitch+yaw",
        "roll+yaw",
        "lens",
        "spin",
        "pause",
    }
    for trick in TRICKS:
        assert isinstance(trick, TrickDef)
        for number, step in enumerate(trick.steps, start=1):
            assert isinstance(step, Step)
            assert step.axis in known_axes, trick.name
            if step.sign.startswith(("same", "opposite")):
                assert int(step.sign.split()[1]) < number, trick.name


def test_picture_track_carries_gravity_near_its_readings() -> None:
    fps = 60.0
    rotation = np.zeros((600, 3))
    rotation[300:330, 0] = 360 * 0.8 / 0.5  # a back flip, in the flow's scale
    up_camera = (0.0, -1.0, 0.0)
    track = from_picture(rotation, fps, gravity=[(4.0, up_camera, 2.0), (6.0, up_camera, 2.0)])
    assert np.isnan(track.up[0]).all()  # no reading near the start
    upright = track.upright
    assert upright[int(4.0 * fps)] > 0.95
    assert upright[int(5.25 * fps)] < -0.5  # halfway round the flip: inverted
    found = [s for s in strokes(track) if s.degrees > 200]
    assert len(found) == 1 and abs(found[0].degrees - 360) < 20


def test_body_axes_take_out_the_camera_tilt() -> None:
    roll_in_camera = np.array([[0.0, math.sin(math.radians(30)), math.cos(math.radians(30))]])
    body = body_from_camera(roll_in_camera, 30.0)
    assert np.allclose(body, [[0.0, 0.0, 1.0]], atol=1e-9)


def test_a_slow_steady_spin_down_is_a_tornado_dive() -> None:
    # 2026-12-08 at 170.5 s, against the snapped spins at the ground on the same flight.
    down = {"up_start": 0.46, "up_mid": 0.1, "up_end": -0.2, "look": -49.0}
    slow = _stroke((55, 13, 306), 311, 0.0, seconds=1.74, spin=-289.0, **down)
    assert [r.name for r in decode([slow]).tricks] == ["tornado dive"]


def _sitting(
    touchdown: float, after: float = 200.0, shake: float = 0.001, punch: float = 2.5
) -> Track:
    """Ten seconds: flying, a touchdown at 4 s, sitting until 7 s, then flying again."""
    rng = np.random.default_rng(3)
    rate, push = np.full(2000, 100.0), 1.0 + rng.normal(0, 0.2, 2000)
    rate[1400:] = after
    rate[800:1400], push[800:1400] = 0.3, 1.0 + rng.normal(0, shake, 600)
    push[100:400] = punch
    push[780:800] = touchdown
    rates = np.column_stack([rate, 0 * rate, 0 * rate])
    up = np.tile([0.0, -1.0, 0.0], (2000, 1))
    return Track(200.0, 0.0, rates, up, push, np.ones(2000), "gyro")


def test_sitting_still_mid_flight_is_a_perch() -> None:
    found = perches(_sitting(1.8))
    assert len(found) == 1
    assert found[0][0] == pytest.approx(4.0, abs=0.3)
    assert perches(_sitting(1.8, shake=0.03)) == []  # hovering
    assert perches(_sitting(4.0)) == []  # a crash
    assert perches(_sitting(1.8, after=0.3)) == []  # landed for good
    assert perches(_sitting(1.8, punch=1.0)) == []  # carried, not flown yet


def test_a_perch_counts_though_idle_footage_is_cut() -> None:
    fps = 60.0
    usable = np.ones(600, dtype=bool)
    usable[round(4.0 * fps) : round(7.0 * fps)] = False  # idle
    # The steady turning around it reads as flips; only the perch matters here.
    found = [trick[2] for trick in read_tricks(_sitting(1.8), usable, fps)]
    assert found.count("perch") == 1
    assert read_tricks(_sitting(1.8), np.zeros(600, dtype=bool), fps) == []


def test_a_simulated_flight_has_no_perches() -> None:
    flight = simulate.flight(["roll", "back flip"], seed=4)
    assert perches(from_gyro(flight.times, flight.gyro, flight.accel)) == []


def test_a_turn_out_of_upside_down_is_not_a_yaw_spin() -> None:
    # 2026-12-08 at 173.1 s: over an object on pitch, a half roll and a half yaw. The last
    # three turns alone add up to a full turn about the vertical.
    steps = [
        _stroke((-122, 1, -23), 124, 0.0, up_start=0.87, up_mid=0.1, up_end=-0.85, spin=28.0),
        _stroke((-42, 66, -156), 175, 0.5, up_start=-0.86, up_mid=-0.1, up_end=0.49, spin=117.0),
        _stroke((-2, -76, -110), 134, 1.0, up_start=0.49, up_mid=0.5, up_end=0.61, spin=119.0),
        _stroke((58, 5, -131), 143, 1.5, up_start=0.6, up_mid=0.1, up_end=-0.1, spin=124.0),
    ]
    assert [r.name for r in decode(steps).tricks] == ["juicy flick"]


def test_gravity_from_the_picture_steers_the_gyro_track() -> None:
    sim = simulate.Simulator(seed=9, uptilt=25.0)
    sim.cruise(2.0)
    sim.ordinary(40.0)
    flight = sim.log()
    true_up, east, orientation = [], [], np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    for rate in sim.rates:
        true_up.append(orientation.T @ simulate.UP)
        east.append(orientation.T @ np.array([1.0, 0.0, 0.0]))
        orientation = orientation @ simulate._rotation(np.radians(rate) * sim.dt)
    truth = np.asarray(true_up)
    # Mid-flight a long pull one way, which the accelerometer cannot tell from gravity.
    accel = flight.accel.copy()
    middle = slice(len(accel) // 3, 2 * len(accel) // 3)
    pull = body_from_camera(0.35 * np.asarray(east), -25.0) * sim.accel_signs
    accel[middle] += pull[middle]
    # The picture sees the true up, through a lens leaning 6 degrees off the sensors.
    readings = []
    for k in range(250, len(truth), 1000):
        camera = body_from_camera(truth[k], -25.0 + 6.0)
        readings.append((k / 500.0, (camera[0], camera[1], camera[2]), 2.0))
    signs = (float(sim.accel_signs[0]), 1.0, float(sim.accel_signs[2]))
    args = (flight.times, flight.gyro, accel)

    def error(track: Track) -> float:
        picks = np.minimum(np.arange(len(track)) * 500 // 200, len(truth) - 1)
        near = np.clip(np.einsum("ni,ni->n", track.up, truth[picks]), -1, 1)
        return float(np.degrees(np.median(np.arccos(near[len(near) // 3 : 2 * len(near) // 3]))))

    alone = from_gyro(*args, uptilt=25.0, accel_signs=signs)
    steered = from_gyro(*args, uptilt=25.0, accel_signs=signs, gravity=readings)
    assert error(alone) > 10
    assert error(steered) < 5
