"""Turning told apart from flying past things (made-up points around a camera)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from fpvedit.motion import solve_rotation
from fpvedit.travel import Travel, TravelFit

FPS = 60.0
PIXEL = np.radians(110 / 240)  # what a pixel spans


def _pair(
    turn: list[float],
    speed: list[float],
    seed: int,
    down_deg: float = 45.0,
    ground: float = 1.5,
    noise: float = 0.2,
    points: int = 350,
) -> tuple[np.ndarray, np.ndarray]:
    """The viewing rays of points before and after a frame of turning (deg/s) and flying (m/s,
    camera axes) over the ground, looking down on it by ``down_deg``, trees far off."""
    rng = np.random.default_rng(seed)
    look = np.column_stack(
        [rng.uniform(-1.4, 1.4, points), rng.uniform(-0.8, 0.8, points), np.ones(points)]
    )
    tilt = np.radians(down_deg)
    down = look @ [0.0, np.cos(tilt), np.sin(tilt)] / np.linalg.norm(look, axis=1)
    far = np.where(down > 0.05, np.minimum(ground / np.maximum(down, 1e-3), 40.0), 40.0)
    before = look / np.linalg.norm(look, axis=1)[:, None]
    there = before * far[:, None] - np.array(speed) / FPS
    camera, _ = cv2.Rodrigues(np.radians(turn) / FPS)
    after = there @ camera + rng.normal(0, noise * PIXEL, there.shape) * far[:, None]
    return before, after / np.linalg.norm(after, axis=1)[:, None]


def _turned(travel: Travel) -> np.ndarray:
    """deg/s of the camera."""
    return np.asarray(-np.degrees(cv2.Rodrigues(travel.rotation)[0].ravel()) * FPS)


@pytest.mark.parametrize(
    ("turn", "speed"),
    [([0, 0, 0], [6, 0, 8]), ([0, 90, 0], [-9, 0, 3]), ([90, 0, 120], [6, -5, 3])],
)
@pytest.mark.parametrize("down_deg", [30.0, 60.0, 80.0])
def test_flying_low_over_the_ground_is_not_a_turn(
    turn: list[float], speed: list[float], down_deg: float
) -> None:
    fit = TravelFit(PIXEL, FPS)
    rng = np.random.default_rng(0)
    plain, both, ways = [], [], []
    for seed in range(10):
        a, b = _pair(turn, speed, seed, down_deg)
        first = solve_rotation(a, b, 2.5 * PIXEL, 100, rng)
        assert first is not None
        travel = fit(a, b, first[0])
        fit.keep(travel)
        plain.append(-np.degrees(cv2.Rodrigues(first[0])[0].ravel()) * FPS - turn)
        both.append(_turned(travel) - turn)
        ways.append(travel.way @ np.array(speed) / np.linalg.norm(speed))
    off = np.median(np.linalg.norm(both, axis=1))
    assert off < 40
    if down_deg > 45:  # the ground fills the picture: the plain fit is hundreds of deg/s off
        assert off < 0.25 * np.median(np.linalg.norm(plain, axis=1))
    assert np.median(ways) > np.cos(np.radians(15))


def test_with_nothing_near_the_turn_is_that_of_the_plain_fit() -> None:
    fit = TravelFit(PIXEL, FPS)
    a, b = _pair([200, 100, -300], [0, 0, 10], 1, ground=1000.0)
    first = solve_rotation(a, b, 2.5 * PIXEL, 100, np.random.default_rng(0))
    assert first is not None
    travel = fit(a, b, first[0])
    assert _turned(travel) == pytest.approx([200, 100, -300], abs=6)
    assert travel.slide * FPS < 0.6
    assert travel.inliers > 0.9 * travel.points


def test_points_that_agree_on_nothing_are_not_trusted() -> None:
    rng = np.random.default_rng(4)
    a, _ = _pair([0, 0, 0], [0, 0, 1], 2)
    b = a + rng.normal(0, 15 * PIXEL, a.shape)
    travel = TravelFit(PIXEL, FPS)(a, b / np.linalg.norm(b, axis=1)[:, None], np.eye(3))
    assert travel.inliers < 0.3 * travel.points
