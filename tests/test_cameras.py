"""One flight filmed by two cameras is read from both."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from fpvedit.montage import CutMap
from fpvedit.pairing import Alignment, Pair
from fpvedit.pipeline import picture_tracks
from fpvedit.rating import ClipSignals
from fpvedit.trickreader import simulate
from fpvedit.trickreader.cameras import View, mount, tilt_of, together
from fpvedit.trickreader.track import UP_BODY, USUAL_TILT, body_from_camera, off_the_ground

TRICKS = ["back flip", "roll", "yaw spin", "split-S", "front flip", "rodeo flip"]
APART = 18.0  # deg the second camera is tilted up less
LATE = 1.5  # s the second camera started after the first


def _views(seed: int) -> tuple[simulate.Flight, View, View]:
    flight = simulate.flight(TRICKS, seed=seed, gap_s=2.0)
    skipped = int(np.searchsorted(flight.times, LATE))
    lower = replace(
        flight,
        times=flight.times[skipped:] - flight.times[skipped],
        gyro=body_from_camera(flight.gyro[skipped:], APART),
        up=body_from_camera(flight.up[skipped:], APART),
        uptilt=flight.uptilt - APART,
    )
    views = []
    for number, filmed in enumerate((flight, lower)):
        film = simulate.film(filmed, seed + 100 * number)
        views.append(
            View(
                film.rotation,
                film.fps,
                film.confidence,
                film.gravity,
                film.turned_gravity,
                uptilt=filmed.uptilt,
            )
        )
    return flight, views[0], views[1]


def test_the_mount_between_two_cameras_is_found_from_their_turning() -> None:
    turning = np.random.default_rng(1).normal(0, 200, (100, 3))
    onto = mount(body_from_camera(turning, 25.0), turning)
    assert onto @ np.array([0.0, 0.0, 1.0]) == pytest.approx(
        body_from_camera(np.array([0.0, 0.0, 1.0]), 25.0), abs=1e-6
    )


def test_two_cameras_read_a_flight_better_than_one() -> None:
    flight, own, other = _views(5)
    both = together(own, other, -LATE)
    assert both is not None
    count = len(own.rotation)
    edges = np.searchsorted(flight.times, np.arange(count) / own.fps + 0.5 / own.fps)
    true = flight.gyro[edges.clip(0, len(flight.gyro) - 1)]
    fast = np.linalg.norm(true, axis=1) > 400

    def off(view: View) -> float:
        return float(np.linalg.norm(view.turning - true, axis=1)[fast].mean())

    assert off(both) < 0.8 * off(own)

    def tilted(view: View) -> float:
        up = view.track().up
        there = body_from_camera(flight.up[edges.clip(0, len(flight.up) - 1)], view.uptilt)
        wrong = np.degrees(np.arccos(np.clip(np.sum(up * there, axis=1), -1, 1)))
        return float(np.nanpercentile(wrong, 90))

    assert tilted(both) <= tilted(own)
    assert len(both.gravity) == len(own.gravity) + len(other.gravity)


def test_a_camera_whose_clock_runs_fast_is_followed() -> None:
    # As on 2026-11-30: 0.2 s apart after 200 s. This flight is shorter, so its clock is worse.
    _, own, other = _views(5)
    gain = 0.0025
    fast = replace(
        other,
        fps=other.fps / (1.0 + gain),
        gravity=[(t * (1.0 + gain), up, unsure) for t, up, unsure in other.gravity],
        turned_gravity=[(t * (1.0 + gain), up, unsure) for t, up, unsure in other.turned_gravity],
    )
    straight, bent = together(own, other, -LATE), together(own, fast, -LATE + 0.05)
    assert straight is not None and bent is not None
    turning = np.linalg.norm(straight.turning, axis=1) > 200
    apart = np.linalg.norm(straight.turning - bent.turning, axis=1)[turning]
    assert apart.mean() < 0.12 * np.linalg.norm(straight.turning, axis=1)[turning].mean()
    times = [t for t, _, _ in straight.gravity]
    assert [t for t, _, _ in bent.gravity] == pytest.approx(times, abs=0.02)


def test_the_other_cameras_throttle_and_lost_ends_are_filled_in() -> None:
    _, own, other = _views(6)
    throttle = np.full(len(other.rotation), 40.0)
    blind = replace(own, confidence=np.where(np.arange(len(own.rotation)) < 600, 0.0, 0.9))
    both = together(blind, replace(other, throttle=throttle), -LATE)
    assert both is not None and both.throttle is not None
    before = round(LATE * own.fps)
    assert np.isnan(both.throttle[: before - 1]).all()  # the other had not started
    assert both.throttle[before + 1 : 2 * before] == pytest.approx(40.0)
    assert both.confidence[: before - 1].max() == 0.0
    assert np.median(both.confidence[before + 1 : 600]) > 0.5


def test_recordings_that_share_no_turning_are_not_joined() -> None:
    _, own, other = _views(7)
    assert together(own, other, 1e4) is None
    still = replace(other, rotation=np.zeros_like(other.rotation))
    assert together(own, still, -LATE) is None
    assert math.isfinite(own.uptilt)


def test_paired_recordings_share_what_they_saw_and_others_stay_alone() -> None:
    _, own, other = _views(6)
    goggles = replace(own, throttle=np.full(len(own.rotation), 40.0))
    views = {0: goggles, 1: other, 2: own}
    cuts = {index: _cuts(view) for index, view in views.items()}
    pair = Pair(0, 1, Alignment(-LATE, 0.9, 0.5))  # camera time = goggle time - LATE
    tracks = picture_tracks(views, cuts, [pair, Pair(2, 9, Alignment(0.0, 0.9, 0.5))])
    alone = picture_tracks(views, cuts, [])
    assert set(tracks) == {0, 1, 2}
    assert np.isnan(alone[1].push).all() and not np.isnan(tracks[1].push).all()
    for index in (0, 1):
        assert not np.array_equal(tracks[index].rates, alone[index].rates)
    assert np.array_equal(tracks[2].rates, alone[2].rates)


def _cuts(view: View) -> CutMap:
    count = len(view.rotation)
    signals = ClipSignals(
        fps=view.fps,
        rate=np.linalg.norm(view.rotation, axis=1),
        rotation=view.rotation,
        speed=np.full(count, 0.5),
        approach=np.zeros(count),
        confidence=view.confidence,
        brightness=np.full(count, 0.5),
        crashes=(),
    )
    return CutMap(np.ones(count, bool), np.zeros(count), np.zeros(count, bool), signals)


def test_a_level_reading_puts_right_what_the_picture_as_it_was_misread() -> None:
    fps, count = 60.0, 240
    side = (1.0, 0.0, 0.0)  # the quad hangs on its side, and the model makes something up
    still = np.zeros((count, 3))
    sure = np.ones(count)
    times = [k / 4 for k in range(1, 15)]
    wrong = [(t, (0.3, -0.9, 0.3), 8.0) for t in times]
    alone = View(still, fps, sure, gravity=wrong)
    levelled = View(still, fps, sure, gravity=wrong, level_gravity=[(t, side, 6.0) for t in times])
    assert alone.track().up[count // 2] @ side < 0.5
    assert levelled.track().up[count // 2] @ side > 0.95
    asked = dict(levelled.guesses([1.0, 2.0, 99.0]))
    assert set(asked) == {1.0, 2.0} and np.asarray(asked[1.0]) @ side > 0.95


def test_two_cameras_find_the_tilt_one_alone_cannot() -> None:
    names = ["roll", "yaw spin", "roll", "back flip", "yaw spin"]
    flight = simulate.flight(names, seed=3, gap_s=1.0)
    film = simulate.film(flight, 3)
    own = View(film.rotation, film.fps, film.confidence, film.gravity, uptilt=15.0)
    found, told = tilt_of(own.turning, own.confidence, own.fps)
    assert told and found == pytest.approx(flight.uptilt, abs=4)
    dim = replace(own, confidence=np.minimum(own.confidence, 0.45))
    assert tilt_of(dim.turning, dim.confidence, dim.fps) == (USUAL_TILT[0], False)
    both = together(replace(own, uptilt=15.0), own, 0.0)
    assert both is not None and both.uptilt == pytest.approx(flight.uptilt, abs=4)


def test_the_ground_flown_over_tells_which_way_is_up() -> None:
    fps, count = 60.0, 240
    still, sure = np.zeros((count, 3)), np.ones(count)
    side = np.array([0.6, -0.8, 0.0])
    onto = np.full((count, 4), np.nan)
    onto[60:180] = [*(-3.0 * side), 0.9]  # low over the ground for two seconds
    onto[180:] = [0.0, 0.0, 0.4, 0.9]  # then high above it
    ground = off_the_ground(onto, sure, fps)
    assert len(ground) == 10 and all(0.99 < t < 3.0 for t, _, _ in ground)
    assert off_the_ground(onto, 0.2 * sure, fps) == []
    # It leant over in a blur that the flow read nothing of.
    before = [(k / 4, (0.0, -1.0, 0.0), 8.0) for k in range(1, 4)]
    view = View(still, fps, sure, gravity=before)
    assert view.track().up[120] @ side < 0.85
    assert replace(view, ground=ground).track().up[120] @ side > 0.98
    # A wall flown along does not turn a calm flight on its side.
    level = [(k / 4, (0.0, -1.0, 0.0), 6.0) for k in range(1, 15)]
    wall = [(t, (1.0, 0.0, 0.0), 8.0) for t, _, _ in ground]
    beside = View(still, fps, sure, gravity=level, ground=wall)
    assert beside.track().up[120] @ UP_BODY > 0.97
