"""Pair action-camera files with the goggle recordings of the same flights.

An action camera (4K, no OSD) and the goggles' recorder film the same flight from the same
quad, so the two pictures turn together. The analysis measures how fast each picture turns
(`motion.py`); the cameras sit at different tilts, which mixes the axes but not the length
of the rotation, so the turning rate (deg/s) of one is the other's, moved in time.

Pairing slides one turning rate along the other at ten samples a second and keeps the
alignment whose correlation stands clearly above every other, refined at the frame rate.
File times are not used by default: copying footage off a card often stamps the copy time,
so two files of one flight can be days apart. ``clock_slack_s`` can rule out recordings
whose times are known to be right.
A goggle recording is edited from its own measurements (it has the OSD, so arming and
crashes are known) and rendered from the camera file, which has the better picture.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PairConfig:
    rate_hz: float = 10.0  # coarse search samples per second
    detrend_s: float = 3.0  # slower turning (a long orbit) is taken out
    min_overlap_s: float = 20.0  # the two must share at least this much flight
    min_peak: float = 0.42  # Pearson correlation at the best alignment (a stabilised
    # camera file turns less than the goggles show: a true pair measured 0.48)
    min_margin: float = 0.1  # ... above the best alignment elsewhere
    elsewhere_s: float = 1.0  # what counts as elsewhere
    refine_s: float = 0.3  # the fine search, either side of the coarse alignment
    clock_slack_s: float | None = None  # file times trusted to this much; None: not used


@dataclass(frozen=True)
class Alignment:
    offset: float  # seconds: camera time = goggle time + offset
    peak: float  # Pearson correlation there
    margin: float  # above the best alignment elsewhere


@dataclass(frozen=True)
class Pair:
    goggle: int  # clip index of the goggle recording
    camera: int  # clip index of the camera file it is rendered from
    alignment: Alignment


def turning(rotation: FloatArray) -> FloatArray:
    """The turning rate (deg/s) whatever the axes: the length of each frame's rotation."""
    return np.linalg.norm(np.nan_to_num(np.asarray(rotation, dtype=np.float64)), axis=1)


def resample(rate: FloatArray, fps: float, hz: float) -> FloatArray:
    """``rate`` sampled at ``fps`` as ``hz`` samples a second (linear between frames)."""
    if len(rate) == 0:
        return np.zeros(0)
    duration = len(rate) / fps
    times = np.arange(0.0, duration, 1.0 / hz)
    return np.asarray(np.interp(times, np.arange(len(rate)) / fps, rate), dtype=np.float64)


def _prepared(rate: FloatArray, hz: float, config: PairConfig) -> FloatArray:
    window = max(1, round(config.detrend_s * hz))
    kernel = np.ones(window) / window
    trend = np.convolve(rate, kernel, mode="same")
    return rate - trend


def correlation(a: FloatArray, b: FloatArray, min_overlap: int) -> tuple[FloatArray, int]:
    """Pearson correlation of ``a`` against ``b`` at every lag where they overlap by at
    least ``min_overlap`` samples: entry ``k`` is for ``b`` index = ``a`` index + (k -
    first), with ``first`` returned (lags start at ``-(len(a) - min_overlap)``)."""
    n, m = len(a), len(b)
    lags = np.arange(-(n - min_overlap), m - min_overlap + 1)
    if len(lags) <= 0 or min(n, m) < min_overlap:
        return np.zeros(0), 0
    # Sums over the overlapping parts, from cumulative sums: a[i] with b[i + lag].
    ca, ca2 = np.concatenate([[0], np.cumsum(a)]), np.concatenate([[0], np.cumsum(a * a)])
    cb, cb2 = np.concatenate([[0], np.cumsum(b)]), np.concatenate([[0], np.cumsum(b * b)])
    a_start = np.maximum(0, -lags)
    a_end = np.minimum(n, m - lags)
    b_start, b_end = a_start + lags, a_end + lags
    count = (a_end - a_start).astype(np.float64)
    sa, sa2 = ca[a_end] - ca[a_start], ca2[a_end] - ca2[a_start]
    sb, sb2 = cb[b_end] - cb[b_start], cb2[b_end] - cb2[b_start]
    # Products: full cross-correlation, entry for lag L at index L + n - 1.
    full = np.correlate(b, a, mode="full")
    sab = full[lags + n - 1]
    cov = sab - sa * sb / count
    var = (sa2 - sa * sa / count) * (sb2 - sb * sb / count)
    with np.errstate(invalid="ignore", divide="ignore"):
        pearson = np.where(var > 1e-12, cov / np.sqrt(np.maximum(var, 1e-12)), 0.0)
    return pearson, int(-(n - min_overlap))


def align(
    goggle: FloatArray,
    goggle_fps: float,
    camera: FloatArray,
    camera_fps: float,
    config: PairConfig | None = None,
) -> Alignment | None:
    """Where the goggle recording's turning rate (per frame, deg/s) sits in the camera
    file's, or None when no alignment stands out."""
    config = config or PairConfig()
    hz = config.rate_hz
    a = _prepared(resample(goggle, goggle_fps, hz), hz, config)
    b = _prepared(resample(camera, camera_fps, hz), hz, config)
    overlap = round(config.min_overlap_s * hz)
    pearson, first = correlation(a, b, overlap)
    if len(pearson) == 0:
        return None
    best = int(np.argmax(pearson))
    peak = float(pearson[best])
    away = round(config.elsewhere_s * hz)
    others = np.concatenate([pearson[: max(0, best - away)], pearson[best + away + 1 :]])
    margin = peak - float(others.max()) if len(others) else peak
    if peak < config.min_peak or margin < config.min_margin:
        return None
    coarse = (best + first) / hz
    return Alignment(_refine(goggle, goggle_fps, camera, camera_fps, coarse, config), peak, margin)


def _refine(
    goggle: FloatArray,
    goggle_fps: float,
    camera: FloatArray,
    camera_fps: float,
    coarse: float,
    config: PairConfig,
) -> float:
    """The offset to the nearer frame: the goggle frames' times looked up in the camera's
    turning rate at each step around ``coarse``."""
    fps = max(goggle_fps, camera_fps)
    times = np.arange(len(goggle)) / goggle_fps
    cam_times = np.arange(len(camera)) / camera_fps
    a = goggle - np.convolve(goggle, np.ones(9) / 9, mode="same")
    best, best_score = coarse, -np.inf
    for step in np.arange(-config.refine_s, config.refine_s + 0.5 / fps, 1.0 / fps):
        offset = coarse + float(step)
        shifted = times + offset
        inside = (shifted >= 0) & (shifted <= cam_times[-1])
        if inside.sum() < config.min_overlap_s * goggle_fps / 2:
            continue
        b = np.interp(shifted[inside], cam_times, camera)
        b = b - np.convolve(b, np.ones(9) / 9, mode="same")
        x = a[inside]
        score = float(np.dot(x - x.mean(), b - b.mean())) / (
            float(np.linalg.norm(x - x.mean()) * np.linalg.norm(b - b.mean())) or 1.0
        )
        if score > best_score:
            best, best_score = offset, score
    return round(best, 4)


@dataclass(frozen=True)
class Recording:
    """What pairing needs to know about one analysed recording."""

    index: int
    camera: bool  # an action camera (no OSD) rather than a goggle recording
    start: float | None  # when it started (seconds since the epoch), if the file says
    duration: float
    rate: FloatArray  # turning rate per analysed frame, deg/s
    fps: float


def pair_recordings(
    recordings: Sequence[Recording], config: PairConfig | None = None
) -> list[Pair]:
    """Each goggle recording with the camera file it was filmed with, best match first. A
    camera file can hold several goggle recordings (the goggles split a flight in two)
    as long as they do not cover the same part of it."""
    config = config or PairConfig()
    goggles = [r for r in recordings if not r.camera]
    cameras = [r for r in recordings if r.camera]
    found: list[Pair] = []
    for goggle in goggles:
        for camera in cameras:
            if not _could_overlap(goggle, camera, config):
                continue
            alignment = align(goggle.rate, goggle.fps, camera.rate, camera.fps, config)
            if alignment is not None:
                found.append(Pair(goggle.index, camera.index, alignment))
    found.sort(key=lambda pair: -pair.alignment.peak)
    durations = {r.index: r.duration for r in recordings}
    chosen: list[Pair] = []
    for pair in found:
        if any(p.goggle == pair.goggle for p in chosen):
            continue
        span = (pair.alignment.offset, pair.alignment.offset + durations[pair.goggle])
        if any(
            p.camera == pair.camera
            and span[0] < p.alignment.offset + durations[p.goggle]
            and p.alignment.offset < span[1]
            for p in chosen
        ):
            continue
        chosen.append(pair)
    return sorted(chosen, key=lambda pair: pair.goggle)


def _could_overlap(goggle: Recording, camera: Recording, config: PairConfig) -> bool:
    """Whether the files' own times allow the two to share a flight; unknown times do."""
    slack = config.clock_slack_s
    if slack is None or goggle.start is None or camera.start is None:
        return True
    return (
        goggle.start < camera.start + camera.duration + slack
        and camera.start < goggle.start + goggle.duration + slack
    )
