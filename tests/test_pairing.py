"""Goggle recordings line up with the camera file they were filmed with, by their turning."""

from __future__ import annotations

import numpy as np
import pytest

from fpvedit.pairing import PairConfig, Recording, align, correlation, pair_recordings, resample


def flight(seconds: float, seed: int, fps: float = 100.0) -> np.ndarray:
    """A turning rate (deg/s) at ``fps``: bursts of turns of random size and length."""
    rng = np.random.default_rng(seed)
    count = round(seconds * fps)
    rate = np.abs(rng.normal(30.0, 10.0, count))
    time = 0.0
    while time < seconds:
        time += rng.uniform(0.5, 3.0)
        start, length = round(time * fps), round(rng.uniform(0.2, 0.8) * fps)
        rate[start : start + length] += rng.uniform(150, 700)
        time += length / fps
    return np.convolve(rate, np.ones(5) / 5, mode="same")


def sampled(rate: np.ndarray, fps: float, start: float, seconds: float, at: float) -> np.ndarray:
    """``rate`` (at ``fps``) seen by a camera starting ``start`` s in, at ``at`` frames/s."""
    times = start + np.arange(0.0, seconds, 1.0 / at)
    return np.asarray(np.interp(times, np.arange(len(rate)) / fps, rate))


def test_correlation_finds_a_known_lag() -> None:
    rng = np.random.default_rng(1)
    b = rng.normal(size=500)
    a = b[120:320] + rng.normal(scale=0.1, size=200)
    pearson, first = correlation(a, b, 50)
    assert int(np.argmax(pearson)) + first == 120
    assert pearson.max() > 0.95


def test_resample_keeps_the_duration() -> None:
    assert len(resample(np.ones(600), 60.0, 10.0)) == 100


@pytest.mark.parametrize(
    ("goggle_fps", "camera_fps"), [(60.0, 59.94), (30.0, 59.94), (59.94, 30.0)]
)
def test_goggle_recording_is_found_inside_the_camera_file(
    goggle_fps: float, camera_fps: float
) -> None:
    truth = flight(200.0, seed=3)
    camera = sampled(truth, 100.0, 0.0, 190.0, camera_fps)
    noise = np.random.default_rng(4).normal(scale=15.0, size=round(120 * goggle_fps))
    goggle = sampled(truth, 100.0, 37.25, 120.0, goggle_fps)[: len(noise)] + noise
    found = align(goggle, goggle_fps, camera, camera_fps)
    assert found is not None
    assert found.offset == pytest.approx(37.25, abs=1.5 / min(goggle_fps, camera_fps))
    assert found.peak > 0.7


def test_a_goggle_recording_that_starts_first_is_found_too() -> None:
    truth = flight(200.0, seed=5)
    camera = sampled(truth, 100.0, 20.0, 150.0, 59.94)
    goggle = sampled(truth, 100.0, 0.0, 100.0, 60.0)
    found = align(goggle, 60.0, camera, 59.94)
    assert found is not None
    assert found.offset == pytest.approx(-20.0, abs=0.05)


def test_different_flights_do_not_pair() -> None:
    camera = sampled(flight(200.0, seed=6), 100.0, 0.0, 180.0, 59.94)
    goggle = sampled(flight(200.0, seed=7), 100.0, 0.0, 120.0, 60.0)
    assert align(goggle, 60.0, camera, 59.94) is None


def recording(
    index: int, rate: np.ndarray, fps: float, camera: bool, start: float | None
) -> Recording:
    return Recording(index, camera, start, len(rate) / fps, rate, fps)


def test_each_goggle_recording_gets_its_own_camera_file() -> None:
    one, two = flight(200.0, seed=8), flight(200.0, seed=9)
    cameras = [
        recording(0, sampled(one, 100.0, 0.0, 180.0, 59.94), 59.94, True, 1000.0),
        recording(1, sampled(two, 100.0, 0.0, 180.0, 59.94), 59.94, True, 5000.0),
    ]
    goggles = [
        recording(2, sampled(two, 100.0, 30.0, 100.0, 60.0), 60.0, False, 5030.0),
        recording(3, sampled(one, 100.0, 10.0, 100.0, 60.0), 60.0, False, 1010.0),
    ]
    pairs = pair_recordings([*cameras, *goggles])
    assert [(p.goggle, p.camera) for p in pairs] == [(2, 1), (3, 0)]
    assert pairs[0].alignment.offset == pytest.approx(30.0, abs=0.05)


def test_two_goggle_recordings_can_share_one_camera_file() -> None:
    truth = flight(300.0, seed=10)
    camera = recording(0, sampled(truth, 100.0, 0.0, 290.0, 59.94), 59.94, True, None)
    first = recording(1, sampled(truth, 100.0, 5.0, 100.0, 60.0), 60.0, False, None)
    second = recording(2, sampled(truth, 100.0, 150.0, 120.0, 60.0), 60.0, False, None)
    pairs = pair_recordings([camera, first, second])
    assert [(p.goggle, p.camera) for p in pairs] == [(1, 0), (2, 0)]


def test_file_times_far_apart_rule_a_pair_out() -> None:
    truth = flight(200.0, seed=11)
    camera = recording(0, sampled(truth, 100.0, 0.0, 180.0, 59.94), 59.94, True, 0.0)
    goggle = recording(1, sampled(truth, 100.0, 10.0, 100.0, 60.0), 60.0, False, 86_400.0)
    assert pair_recordings([camera, goggle], PairConfig(clock_slack_s=900.0)) == []
