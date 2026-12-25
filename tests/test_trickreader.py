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
    orbits,
    perches,
    read_track,
    simulate,
    strokes,
)
from fpvedit.trickreader.circles import Circle, flown_round, reverse_orbits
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


def test_circling_a_pole_for_long_does_not_tilt_the_camera() -> None:
    # Two of the dictionary's orbits go round for 8 s; the camera saw them as one turn about
    # an axis 60 degrees off its own, which rolls and spins with a tilt of 60 would give too.
    axis = np.array([0.0, math.sin(math.radians(60)), math.cos(math.radians(60))])
    still = np.zeros((400, 3))
    pole = np.concatenate([still, np.tile(300.0 * axis, (1700, 1)), still])
    assert uptilt_from_turns(pole, 200.0) is None
    # Ten turns that say so are another matter.
    turns = np.concatenate([np.concatenate([still, np.tile(300.0 * axis, (240, 1))])] * 10)
    assert uptilt_from_turns(turns, 200.0) == pytest.approx(59.0, abs=2.0)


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
    turned = np.zeros((400, 3))  # comes out facing the way it came from
    turned[:200, 1] = 180.0
    up = np.tile([0.0, -1.0, 0.0], (400, 1))
    ones = np.ones(400)
    track = Track(200.0, 0.0, turned, up, ones, ones, "gyro", climb=-3.0 * ones)
    assert [r.name for r in decode(steps, track).tricks] == ["split-S"]
    assert decode(steps, replace(track, climb=ones)).tricks == ()


def test_without_the_height_the_way_flown_tells_a_drop() -> None:
    lying = {"up_start": 0.46, "up_mid": 0.3, "up_end": 0.4, "look": -49.0}
    spin = _stroke((0, 0, 1), 420, 0.0, seconds=4.0, spin=-400.0, **lying)
    nose_down = np.radians(60.0)
    up = np.tile([0.0, -np.cos(nose_down), -np.sin(nose_down)], (1000, 1))
    ones = np.ones(1000)
    track = Track(200.0, 0.0, np.zeros((1000, 3)), up, ones, ones, "picture")

    def flying(way: list[float]) -> list[str]:
        ways = np.tile(way, (1000, 1))
        return [r.name for r in decode([spin], replace(track, way=ways)).tricks]

    down = (-up[0]).tolist()
    assert flying(down) == ["tornado dive"]
    assert "tornado dive" not in flying([1.0, 0.0, 0.0])  # sideways, round something
    assert "tornado dive" not in flying(up[0].tolist())
    assert "tornado dive" not in flying([0.0, 0.0, 0.0])  # nothing near to tell it by


def test_a_split_s_seen_to_climb_is_none() -> None:
    steps = [
        _stroke((0, 0, 1), 178, 0.0, up_end=-0.9),
        _stroke((1, 0, 0), 175, 0.5, up_start=-0.9, push=2.0),
    ]
    turned = np.zeros((400, 3))
    turned[:200, 1] = 180.0
    up, ones = np.tile([0.0, -1.0, 0.0], (400, 1)), np.ones(400)
    track = Track(200.0, 0.0, turned, up, ones, ones, "picture")
    for way, names in ((up, []), (-up, ["split-S"]), (np.zeros((400, 3)), ["split-S"])):
        assert [r.name for r in decode(steps, replace(track, way=way)).tricks] == names


def test_without_the_push_the_way_flown_tells_a_flip_from_a_loop() -> None:
    turned = np.zeros((600, 3))
    turned[100:500, 0] = 180.0  # once round in 2 s
    up = np.zeros((600, 3))
    angle = np.radians(np.concatenate([[0.0], np.cumsum(turned[:-1, 0]) / 200.0]))
    up[:, 1], up[:, 2] = -np.cos(angle), np.sin(angle)
    ones = np.ones(600)
    track = Track(200.0, 0.0, turned, up, ones, ones, "picture")
    stroke = _stroke((1, 0, 0), 360, 0.5, seconds=2.0, push=math.nan)
    onwards = np.stack([np.zeros(600), np.sin(angle), np.cos(angle)], axis=1)
    round_with_it = np.tile([0.0, 0.0, 1.0], (600, 1))
    for way, names in ((onwards, ["back flip"]), (round_with_it, ["power loop"])):
        flown = replace(track, way=way)
        assert np.sign(flown.carried(0.5, 2.5)) == (1 if names == ["power loop"] else -1)
        assert [r.name for r in decode([stroke], flown).tricks] == names
    assert math.isnan(replace(track, way=np.zeros((600, 3))).carried(0.5, 2.5))


def test_half_a_flip_and_a_corkscrew_flown_tail_first_are_a_vanny_roll() -> None:
    # As the picture showed one on 2026-12-03 at 3:33: half a front flip, then 460 degrees in
    # 1.6 s with things drawing away.
    half = _stroke((-1, 0, 0), 107, 0.4, seconds=0.6, push=math.nan)
    leant = {"up_start": 0.5, "up_low": -0.9, "spin": 60.0}
    rolls = _stroke((0, 0.25, -0.97), 460, 1.0, seconds=1.6, push=math.nan, **leant)
    ones = np.ones(1000)
    up = np.tile([0.0, -1.0, 0.0], (1000, 1))
    track = Track(200.0, 0.0, np.zeros((1000, 3)), up, ones, ones, "picture")
    for closing, name in ((-1.6, "Vanny roll"), (0.0, "corkscrew"), (math.nan, "corkscrew")):
        seen = replace(track, closing=np.full(1000, closing))
        assert [r.name for r in decode([half, rolls], seen).tricks] == [name]


def test_leaning_back_after_a_spin_at_the_ground_makes_no_corkscrew() -> None:
    # As the picture showed one on 2026-12-01 at 2:21, named a tornado dive.
    down = {"up_start": 0.26, "up_end": 0.07, "up_mid": 0.16, "up_low": -0.66, "spin": 290.0}
    spin = _stroke(
        (0.1, -0.36, 0.93), 347, 1.0, seconds=1.15, push=math.nan, nose=-67.0, look=-67.0, **down
    )
    leant = {"up_start": 0.08, "up_end": 0.55, "up_mid": 0.3, "up_low": 0.08, "spin": 60.0}
    back = _stroke(
        (0.12, 0.47, 0.87), 187, 2.2, seconds=1.8, push=math.nan, nose=-26.0, look=-26.0, **leant
    )
    ones = np.ones(1000)
    up = np.tile([0.0, -1.0, 0.0], (1000, 1))
    track = Track(200.0, 0.0, np.zeros((1000, 3)), up, ones, ones, "picture")
    assert [r.name for r in decode([spin, back], track).tricks] == ["tornado dive"]


def test_a_flip_and_a_roll_run_together_are_a_rubix_cube() -> None:
    # As the camera showed one on 2026-11-30 at 0:49: half a flip, then 422 degrees of roll
    # with 106 of the flip's other half on top. A roll without them is no Rubix cube.
    over = {"up_start": 0.26, "up_end": -0.5, "up_low": -0.5, "up_mid": 0.6}
    half = _stroke((0.99, 0.07, 0.15), 186, 0.32, seconds=0.63, push=math.nan, **over)
    round_ = {"up_start": -0.52, "up_end": 0.05, "up_low": -0.98, "up_mid": 0.3}
    for pitch, wanted in ((0.25, True), (0.0, False)):
        roll = _stroke((pitch, 0.1, -0.96), 422, 0.95, seconds=1.02, push=math.nan, **round_)
        names = [r.name for r in decode([half, roll]).tricks]
        assert (names == ["Rubix cube"]) is wanted


def test_a_lazy_turn_long_after_a_split_s_makes_no_juicy_flick() -> None:
    for seconds, wanted in ((0.8, True), (5.0, False)):
        half = _stroke((1, 0, 0), 180, 1.0, up_start=1.0, up_end=-1.0, up_low=-1.0, up_mid=0.0)
        roll = _stroke((0, 0, 1), 180, 1.55, up_start=-1.0, up_end=1.0, up_low=-1.0, up_mid=0.0)
        yaw = _stroke((0, 1, 0), 180, 2.1, seconds=seconds)
        names = [r.name for r in decode([half, roll, yaw]).tricks]
        assert ("juicy flick" in names) is wanted, names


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
    rotation = np.zeros((900, 3))
    rotation[600:630, 0] = 360 * 0.8 / 0.5  # a back flip, in the flow's scale
    up_camera = (0.0, -1.0, 0.0)
    track = from_picture(rotation, fps, gravity=[(9.0, up_camera, 2.0), (11.0, up_camera, 2.0)])
    assert np.isnan(track.up[0]).all()  # no reading near the start
    upright = track.upright
    assert upright[int(9.0 * fps)] > 0.95
    assert upright[int(10.25 * fps)] < -0.5  # halfway round the flip: inverted
    found = [s for s in strokes(track) if s.degrees > 200]
    assert len(found) == 1 and abs(found[0].degrees - 360) < 20


def _tilted(pitch_deg: float) -> tuple[float, float, float]:
    """The camera's up vector after pitching back ``pitch_deg`` from level."""
    pitch = math.radians(pitch_deg)
    return (0.0, -math.cos(pitch), math.sin(pitch))


def test_a_picture_taken_upside_down_is_told_by_the_turning() -> None:
    """The gravity model takes every picture for an upright one: over the top of a loop it
    says the mirror of the truth. The flow, which reads the loop a third short, still tells
    that the quad went over, and the readings say how far it really turned."""
    fps, start, end = 60.0, 120, 210
    truth = np.zeros(420)
    truth[start:end] = 360.0 / (end - start)
    angle = np.cumsum(truth)
    rotation = np.zeros((420, 3))
    rotation[:, 0] = truth * fps * 0.8 * 0.67
    gravity = []
    for frame in range(6, 420, 15):
        up = np.array(_tilted(float(angle[frame - 1])))
        gravity.append((frame / fps, tuple(up if up[1] < 0 else -up), 6.0))
    sure = np.where(truth > 0, 0.35, 0.9)  # blurred while it turns
    track = from_picture(rotation, fps, confidence=sure, gravity=gravity)
    true = np.stack([_tilted(float(a)) for a in np.concatenate([[0.0], angle[:-1]])])
    off = np.degrees(np.arccos(np.clip(np.sum(track.up * true, axis=1), -1.0, 1.0)))
    assert np.nanmax(off) < 20
    assert track.upright[165] < -0.9
    turned = track.rates[:, 0].sum() / fps
    assert abs(turned - 360) < 36  # the flow alone says 240


def test_looking_straight_up_is_told_by_the_turning() -> None:
    """The model never says more than about 40 degrees up. Rolling at the sky, its horizon
    would have to roll too: that it does not says the camera faced straight up."""
    fps = 60.0
    rotation = np.zeros((360, 3))
    rotation[:, 2] = 150 * 0.8
    gravity = [(t, _tilted(39.0), 11.0) for t in np.arange(0.1, 5.9, 0.25)]
    track = from_picture(rotation, fps, gravity=gravity)
    assert np.nanmedian(track.nose) > 70


def test_simulated_footage_is_read_without_a_gyro() -> None:
    """The picture of a simulated flight: the flow reads turns short and loses blurred
    frames, and the gravity readings are mirrored, capped or made up, as the model's are."""
    names = ["back flip", "yaw spin", "roll", "orbit", "front flip", "split-S"]
    flown = simulate.flight(names, seed=7, gap_s=2.0)
    seen = simulate.film(flown, seed=7)
    track = from_picture(
        seen.rotation,
        seen.fps,
        confidence=seen.confidence,
        gravity=seen.gravity,
        turned_gravity=seen.turned_gravity,
        uptilt=flown.uptilt,
    )
    at = np.searchsorted(flown.times, np.arange(len(track)) / seen.fps)
    true = body_from_camera(flown.up[at], flown.uptilt)
    off = np.degrees(np.arccos(np.clip(np.sum(track.up * true, axis=1), -1.0, 1.0)))
    assert np.nanpercentile(off, 95) < 20
    assert [r.name for r in read_track(track).tricks] == names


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


def test_a_perch_shows_in_the_picture_too() -> None:
    felt = _sitting(1.8)
    unknown = np.full(len(felt), np.nan)
    rng = np.random.default_rng(5)

    def seen(drift: float) -> Track:
        way = np.tile([0.0, 0.0, 2.0], (len(felt), 1))
        way[800:1400] = [drift, 0.0, 0.0]
        way += rng.normal(0, 0.02, way.shape)
        return replace(felt, source="picture", push=unknown, way=way)

    found = perches(seen(0.0))
    assert len(found) == 1
    assert found[0][0] == pytest.approx(4.0, abs=0.5)
    assert perches(seen(0.3)) == []  # drifting in a hover
    assert perches(replace(seen(0.0), way=None)) == []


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


def test_a_spin_flown_upside_down_is_an_inverted_yaw_spin() -> None:
    low = {"up_start": -0.8, "up_mid": -0.95, "up_end": -0.8}
    spin = _stroke((20, 350, 10), 350, 0.0, spin=340.0, **low)
    assert [r.name for r in decode([spin]).tricks] == ["inverted yaw spin"]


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


def _circling(ahead_deg: float, bank_deg: float, degrees: float, seconds: float) -> Track:
    """A steady right turn between straight flying, leaning ``ahead_deg`` towards the nose
    and ``bank_deg`` into the turn."""
    lean = np.array([math.tan(math.radians(bank_deg)), 0.0, math.tan(math.radians(ahead_deg))])
    up = np.array([0.0, -1.0, 0.0]) - lean  # the quad's top tips the way it leans
    up /= np.linalg.norm(up)
    count, edge = round(seconds * 200), 400
    rates = np.zeros((count + 2 * edge, 3))
    rates[edge:-edge] = -up * degrees / seconds
    size = len(rates)
    ups = np.tile(up, (size, 1))
    return Track(200.0, 0.0, rates, ups, np.ones(size), np.ones(size), "gyro")


def test_sliding_round_what_the_nose_faces_is_an_orbit() -> None:
    # As the flagpole orbit of 2026-12-08: 295 degrees in 4.3 s.
    found = orbits(_circling(40, 5, 295, 4.3))
    assert [name for name, _, _ in found] == ["orbit"]
    assert found[0][1] == pytest.approx(2.0, abs=0.3)
    assert orbits(_circling(40, 5, 230, 4.3)) == []  # not far enough round
    assert orbits(_circling(2, 2, 400, 4.3)) == []  # turning on the spot


def test_going_round_with_the_camera_at_the_sky_is_a_trippy_spin() -> None:
    def named(track: Track) -> list[str]:
        return [trick.name for trick in read_track(track).tricks]

    # As the four of 2026-10-09: nose about 20 up, 330-600 degrees round in 3-6.5 s.
    leaning_back = replace(_circling(-25, 5, 560, 5.5), uptilt=23.5)
    assert named(leaning_back) == ["trippy spin"]
    # A level quad's camera looks up too, by its tilt.
    assert reverse_orbits(replace(_circling(0, 3, 560, 5.5), uptilt=23.5)) == []
    # Half way round, it only turned back.
    assert reverse_orbits(replace(_circling(-25, 5, 200, 2.0), uptilt=23.5)) == []


def test_an_orbit_is_told_from_a_spin_at_the_ground() -> None:
    assert [name for name, _, _ in orbits(_circling(40, 5, 420, 3.6))] == ["orbit"]
    # Nosed down as far but spinning: the circle would be under a metre wide.
    assert orbits(_circling(25, 5, 900, 3.6)) == []


def _watching(track: Track, stayed: float) -> Track:
    """``track`` with the picture's middle moving as turning alone would move it, less the
    share ``stayed``."""
    camera = body_from_camera(track.rates, -track.uptilt)
    swung = np.stack([-camera[:, 1], camera[:, 0]], axis=1)
    return track.seeing(track.rate_hz, np.zeros(len(track)), (1.0 - stayed) * swung)


def test_what_stays_in_the_middle_of_the_picture_was_circled() -> None:
    # 2026-11-30 at 20.5 s: 334 degrees in 1.95 s round a parked car. Its turning is a spin
    # at the ground's; only the picture shows the car staying where it was.
    spin = _circling(50, 5, 334, 1.95)
    assert orbits(spin) == []
    seen = _watching(spin, 0.9)
    assert seen.held(1.9, 3.9) == pytest.approx(0.9, abs=0.02)
    assert [name for name, _, _ in orbits(seen)] == ["orbit"]
    assert [t.name for t in read_track(seen).tricks] == ["orbit"]
    # Turning on the spot, however much it leans like an orbit.
    assert orbits(_watching(_circling(40, 5, 420, 3.6), 0.3)) == []
    # Turning about the way the camera faces moves the middle either way: not known.
    roll = replace(spin, rates=np.tile([0.0, 0.0, 300.0], (len(spin), 1)))
    assert math.isnan(_watching(roll, 0.9).held(1.0, 2.0))


def test_an_orbit_may_go_round_as_fast_as_a_spin() -> None:
    # One of the dictionary's goes round a tree seven times, at 300 degrees a second.
    round_ = _circling(40, 5, 2600, 8.0)
    assert orbits(round_) == []
    assert [name for name, _, _ in orbits(_watching(round_, 0.95))] == ["orbit"]
    assert orbits(_watching(round_, 0.3)) == []


def test_flying_sideways_all_the_way_round_is_an_orbit() -> None:
    turn = _circling(10, 5, 330, 3.0)  # to the right
    nothing = np.full((len(turn), 2), np.nan)
    level = body_from_camera(np.array([0.0, 0.0, 1.0]), turn.uptilt)

    def flying(right: float, ahead: float) -> list[str]:
        way = 2.0 * np.tile(right * np.array([1.0, 0.0, 0.0]) + ahead * level, (len(turn), 1))
        seen = turn.seeing(200.0, np.zeros(len(turn)), nothing, way)
        return [name for name, _, _ in orbits(seen)]

    assert flying(-1.0, 0.0) == ["orbit"]
    assert flying(-0.8, 0.4) == ["orbit"]
    assert flying(1.0, 0.0) == []  # outwards in: it turned its back on the middle
    assert flying(-0.2, 1.0) == []  # a banked turn


def test_nearly_twice_round_a_thin_post_is_an_orbit() -> None:
    # As 2026-10-09 at 2:57, round a lamp post: too thin to hold the picture's middle, but the
    # quad leant towards it and was seen to fly 35 degrees off its nose all the way.
    def named(bank: float, degrees: float, off: float) -> list[str]:
        turn = _circling(40, bank, degrees, degrees / 80.0)
        camera = body_from_camera(turn.rates, -turn.uptilt)
        swung = 0.7 * np.stack([-camera[:, 1], camera[:, 0]], axis=1)
        up = body_from_camera(turn.up[0], -turn.uptilt)
        level = np.array([0.0, 0.0, 1.0]) - up[2] * up  # ahead, neither climbing nor falling
        level /= np.linalg.norm(level)
        aside = math.radians(off)
        way = math.cos(aside) * level + math.sin(aside) * np.cross(up, level)
        seen = turn.seeing(200.0, np.zeros(len(turn)), swung, np.tile(2.0 * way, (len(turn), 1)))
        return [name for name, _, _ in orbits(seen)]

    assert named(-5, 700, 35) == ["orbit"]
    assert named(-5, 450, 35) == []  # once round and a bit: a carve
    assert named(-5, 700, 10) == []  # it flew where its nose pointed
    assert named(25, 700, 35) == []  # it leant into the turn


def test_one_second_round_something_near_makes_a_quick_orbit() -> None:
    # As 2026-11-30 at 141.7 s: round in 2 s, only the middle second with the nose on it.
    turn = _circling(50, 5, 330, 2.0)
    camera = body_from_camera(turn.rates, -turn.uptilt)
    stayed = np.where(np.abs(np.arange(len(turn)) / 200.0 - 3.0) < 0.6, 0.9, 0.2)[:, None]
    middle = (1.0 - stayed) * np.stack([-camera[:, 1], camera[:, 0]], axis=1)
    for grew, names in ((3.0, ["orbit"]), (1.0, [])):  # near, and far away
        seen = turn.seeing(200.0, np.full(len(turn), grew), middle)
        assert seen.held(2.0, 4.0) < 0.7
        assert [name for name, _, _ in orbits(seen)] == names


def test_a_slow_part_of_a_wide_circle_is_not_a_yaw_spin() -> None:
    # 2026-11-30 at 52 s: 334 degrees in 2.3 s, a part of 870 degrees round 9.3 m.
    wide = Circle(start=51.0, end=61.2, degrees=870, facing=53, lean=64, radius=9.3)
    assert flown_round(wide, 52.0, 54.3, 334)
    assert not flown_round(wide, 52.0, 53.0, 334)  # quick: a spin on the way round
    assert not flown_round(wide, 65.0, 67.3, 334)
    # The same flight at 117.5 s, a yaw spin: hardly wider than the quad's own turning.
    assert not flown_round(replace(wide, degrees=409, radius=2.3), 52.0, 54.3, 280)
    assert not flown_round(replace(wide, degrees=400), 52.0, 54.3, 334)  # all of it


def test_a_banked_turn_is_not_an_orbit() -> None:
    # As the weave between poles later on the same flight.
    assert orbits(_circling(32, 38, 320, 3.1)) == []


def test_two_circles_opposite_ways_are_a_figure_8() -> None:
    one = _circling(40, 5, 260, 4.0)
    up, rates = one.up.copy(), one.rates.copy()
    mirrored = up * np.array([-1.0, 1.0, 1.0])
    back = np.where(rates.any(axis=1)[:, None], mirrored * 65.0, 0.0)
    keep = slice(0, len(rates) - 300)
    both = replace(
        one,
        rates=np.concatenate([rates[keep], back[300:]]),
        up=np.concatenate([up[keep], mirrored[300:]]),
        push=np.ones(2 * len(rates) - 600),
        sure=np.ones(2 * len(rates) - 600),
    )
    assert [name for name, _, _ in orbits(both)] == ["figure 8"]


def test_ordinary_carves_are_not_orbits() -> None:
    sim = simulate.Simulator(seed=11, uptilt=28.0)
    sim.cruise(2.0)
    for _ in range(12):
        sim.carve()
        sim.cruise(1.5)
    flight = sim.log()
    assert orbits(from_gyro(flight.times, flight.gyro, flight.accel)) == []


def test_an_orbit_reaches_the_score() -> None:
    track = _circling(40, 5, 295, 4.3)
    found = read_tricks(track, np.ones(round(track.stop * 60) + 1, dtype=bool), 60.0)
    assert [trick[2] for trick in found] == ["orbit"]


def test_a_loose_split_s_is_judged_by_where_it_went() -> None:
    # 2026-12-08 at 201 s: the half roll stops on its side, the pull finishes it.
    side = _stroke((-24, 4, 148), 150, 0.0, seconds=1.29, up_start=0.74, up_end=-0.13)
    pull = _stroke((118, 33, 89), 151, 1.29, seconds=1.67, up_start=-0.13, up_end=0.82)
    # ... and at 150 s: over with pitch in the roll, then only 102 degrees of pull.
    over = _stroke((119, 53, 147), 196, 0.0, seconds=1.12, up_start=0.73, up_end=-0.60)
    short = _stroke((102, 11, 3), 103, 1.12, seconds=1.29, up_start=-0.60, up_end=0.86)
    for steps in ([side, pull], [over, short]):
        assert [r.name for r in decode(steps).tricks] == ["split-S"]
    # A half roll and back out of it is none.
    out = _stroke((0, 0, -1), 150, 1.29, seconds=0.8, up_start=-0.13, up_end=0.82)
    assert "split-S" not in [r.name for r in decode([side, out]).tricks]


def test_the_way_flown_is_told_from_what_slides_by() -> None:
    rolled = np.radians(90.0)  # on its right side, camera tilted up by 30 degrees
    up = np.tile([-np.sin(rolled), -np.cos(rolled), 0.0], (400, 1))
    ones = np.ones(400)
    track = Track(200.0, 1.0, np.zeros((400, 3)), up, ones, ones, "picture", 30.0)
    assert np.isnan(track.flown(1.5, 2.0)).all()
    level = np.array([0.0, np.sin(np.radians(30)), np.cos(np.radians(30))])  # camera axes
    down = np.array([1.0, 0.0, 0.0])
    fps = 60.0
    for way, expected in ((level, [1, 0, 0]), (down, [0, 0, -1]), (-level, [-1, 0, 0])):
        seen = track.seeing(fps, np.zeros(240), None, np.tile(2.0 * way, (240, 1)))
        assert seen.flown(1.5, 2.0) == pytest.approx(expected, abs=1e-6)
    far = track.seeing(fps, np.zeros(240), None, np.tile(0.1 * level, (240, 1)))
    assert np.isnan(far.flown(1.5, 2.0)).all()
