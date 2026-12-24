"""One flight filmed by two cameras is read from both."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from fpvedit.trickreader import simulate
from fpvedit.trickreader.cameras import View, mount, together
from fpvedit.trickreader.track import FLOW_READS, body_from_camera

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
        return float(np.linalg.norm(view.rotation / FLOW_READS - true, axis=1)[fast].mean())

    assert off(both) < 0.8 * off(own)

    def tilted(view: View) -> float:
        up = view.track().up
        there = body_from_camera(flight.up[edges.clip(0, len(flight.up) - 1)], view.uptilt)
        wrong = np.degrees(np.arccos(np.clip(np.sum(up * there, axis=1), -1, 1)))
        return float(np.nanpercentile(wrong, 90))

    assert tilted(both) <= tilted(own)
    assert len(both.gravity) == len(own.gravity) + len(other.gravity)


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
