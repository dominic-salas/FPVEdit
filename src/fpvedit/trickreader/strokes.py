"""A flight's turning cut into strokes: each one a turn about one steady axis.

A burst of turning (the rate stays up, with short dips bridged) is cut wherever the axis
it turns about changes. A rubix cube becomes three strokes (half flip, roll, half flip);
a laser flip, where the flip and the roll happen at once, is one stroke about a tilted
axis. Each stroke says how the quad sat before, during and after it (from the attitude
track's "up"), how hard the props pushed, and how fast it turned.

The cut is found by dynamic programming over the burst resampled every `step_deg` of
turning, so a slow start and finish weigh as little as they turned: each piece costs how
far its directions stray from their mean, plus `split_cost` for every extra piece.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fpvedit.trickreader.track import UP_BODY, Track

FloatArray = NDArray[np.float64]
Vector = tuple[float, float, float]

AXES = ("pitch", "yaw", "roll")


@dataclass(frozen=True)
class StrokeConfig:
    on_rate: float = 90.0  # deg/s: a burst starts above this ...
    off_rate: float = 30.0  # ... and goes on until the rate drops under this
    smooth_s: float = 0.04
    bridge_s: float = 0.08  # dips under `off_rate` shorter than this stay in the burst
    min_burst_deg: float = 25.0  # bursts turning less are wobble
    step_deg: float = 6.0  # resampling step along the turn
    split_cost: float = 2.2  # in steps' worth of stray: a new piece must save this much
    max_steps: int = 600  # a burst longer than this many steps is cut in even parts first
    # Turning that slows to under this share of the peaks on both sides may be two moves:
    # it is cut there, and the decoder joins the parts again where one step needs both.
    dip_share: float = 0.4
    # Tricks start and end near upright, so a long turn is also cut where the quad came
    # upright (cosine from level at least this) at least `upright_room` deg from its ends.
    upright_cut: float = 0.3
    upright_room: float = 60.0


@dataclass(frozen=True)
class Stroke:
    start: float  # s
    end: float
    axis: Vector  # unit, the quad's (pitch, yaw, roll)
    degrees: float  # how far it turned about ``axis`` (positive)
    rate: float  # mean deg/s
    peak: float  # deg/s
    push: float  # mean push relative to a hover; NaN unknown
    up_start: float  # cosine of the tilt from level at its start (1 upright); NaN unknown
    up_end: float
    up_mid: float  # the middle value through the stroke
    side: float  # share of the stroke with the quad on its side (|upright| < 0.6)
    nose: float  # median nose elevation, deg; NaN unknown
    look: float  # median elevation the camera faced, deg; NaN unknown
    axis_elevation: float  # deg the rotation axis stood from level, 0-90; NaN unknown
    sure: float  # mean trust in the rates
    # How far it turned about the world's vertical, deg (signed): nearly all of a yaw spin
    # and next to none of a level roll or flip, whichever sticks flew it. NaN unknown.
    spin: float = math.nan
    up_low: float = math.nan  # the least upright it got (cosine from level)
    push_over: float = math.nan  # mean push while upside down; NaN if it never was

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def vector(self) -> FloatArray:
        return np.asarray(self.axis) * self.degrees

    @property
    def main(self) -> str:
        """The axis it mostly turned about."""
        return AXES[int(np.argmax(np.abs(self.axis)))]

    def describe(self) -> str:
        parts = [
            f"{AXES[i]} {self.axis[i] * self.degrees:+.0f}"
            for i in range(3)
            if abs(self.axis[i]) >= 0.25
        ]
        return " ".join(parts)


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def bursts(track: Track, config: StrokeConfig | None = None) -> list[tuple[int, int]]:
    """Sample spans [start, end) where the quad was turning."""
    config = config or StrokeConfig()
    rate = np.linalg.norm(track.rates, axis=1)
    width = max(1, round(config.smooth_s * track.rate_hz))
    if width > 1:
        rate = np.convolve(rate, np.ones(width) / width, mode="same")
    above = rate > config.off_rate
    bridge = round(config.bridge_s * track.rate_hz)
    spans = _runs(above)
    merged: list[tuple[int, int]] = []
    for a, b in spans:
        if merged and a - merged[-1][1] <= bridge:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    found = []
    for a, b in merged:
        if rate[a:b].max() < config.on_rate:
            continue
        turned = float(rate[a:b].sum()) / track.rate_hz
        if turned >= config.min_burst_deg:
            found.append((a, b))
    return found


def _resampled(
    rates: FloatArray, rate_hz: float, step: float
) -> tuple[NDArray[np.int64], FloatArray]:
    """The burst's rotation every ``step`` degrees: (sample index where each step ends,
    (k, 3) rotation vector of each step, deg)."""
    increments = rates / rate_hz
    turned = np.concatenate([[0.0], np.cumsum(np.linalg.norm(increments, axis=1))])
    marks = np.arange(step, turned[-1] + 1e-9, step)
    if len(marks) == 0 or turned[-1] - marks[-1] > 0.5 * step:
        marks = np.append(marks, turned[-1])
    ends = np.clip(np.searchsorted(turned, marks, side="left"), 1, len(rates))
    cumulative = np.vstack([np.zeros((1, 3)), np.cumsum(increments, axis=0)])
    points = cumulative[ends]
    steps = np.diff(np.vstack([np.zeros((1, 3)), points]), axis=0)
    return ends.astype(np.int64), np.asarray(steps, dtype=np.float64)


def _cut(directions: FloatArray, cost: float) -> list[tuple[int, int]]:
    """Pieces [a, b) of ``directions`` (unit rows) minimising each piece's stray
    (count less the length of its summed directions) plus ``cost`` per piece."""
    count = len(directions)
    prefix = np.vstack([np.zeros((1, 3)), np.cumsum(directions, axis=0)])
    best = np.full(count + 1, np.inf)
    best[0] = 0.0
    back = np.zeros(count + 1, dtype=np.int64)
    for b in range(1, count + 1):
        starts = np.arange(b)
        sums = prefix[b] - prefix[starts]
        stray = (b - starts) - np.linalg.norm(sums, axis=1)
        total = best[:b] + stray + cost
        pick = int(np.argmin(total))
        best[b], back[b] = total[pick], pick
    pieces: list[tuple[int, int]] = []
    end = count
    while end > 0:
        begin = int(back[end])
        pieces.append((begin, end))
        end = begin
    return pieces[::-1]


def _dips(track: Track, first: int, last: int, config: StrokeConfig) -> list[tuple[int, int]]:
    """[first, last) cut wherever the turning slowed between two faster parts, and where
    a long turn came upright."""
    rate = np.linalg.norm(track.rates[first:last], axis=1)
    if len(rate) < 8:
        return [(first, last)]
    before = np.maximum.accumulate(rate)
    after = np.maximum.accumulate(rate[::-1])[::-1]
    turned = np.cumsum(rate) / track.rate_hz
    least = config.min_burst_deg
    room = (turned >= least) & (turned[-1] - turned >= least)
    depth = np.where(room, rate / np.maximum(np.minimum(before, after), 1e-9), np.inf)
    cut = int(np.argmin(depth))
    if not depth[cut] < config.dip_share:
        upright = np.nan_to_num(track.upright[first:last], nan=-1.0)
        room = (turned >= config.upright_room) & (turned[-1] - turned >= config.upright_room)
        room[0] = room[-1] = False
        # A peak: no more upright anywhere within `upright_room` degrees of turning.
        low = np.searchsorted(turned, turned - config.upright_room)
        high = np.searchsorted(turned, turned + config.upright_room)
        peaks = [
            k
            for k in np.flatnonzero(room & (upright >= config.upright_cut))
            if upright[k] >= upright[low[k] : high[k]].max()
            and min(upright[:k].min(), upright[k:].min()) < upright[k] - 0.6
        ]
        if not peaks:
            return [(first, last)]
        cut = int(peaks[0])
    middle = first + max(cut, 1)
    return _dips(track, first, middle, config) + _dips(track, middle, last, config)


def _stroke(track: Track, a: int, b: int, vector: FloatArray) -> Stroke:
    degrees = float(np.linalg.norm(vector))
    axis = vector / max(degrees, 1e-9)
    rate = np.linalg.norm(track.rates[a:b], axis=1)
    up = track.up[a:b]
    known = np.isfinite(up).all(axis=1)
    upright = up @ UP_BODY
    nan = math.nan

    def at(index: int) -> float:
        value = track.up[min(max(index, 0), len(track) - 1)] @ UP_BODY
        return float(value) if math.isfinite(float(value)) else nan

    if known.mean() >= 0.6:
        mid = float(np.median(upright[known]))
        side = float(np.mean(np.abs(upright[known]) < 0.6))
        nose = float(np.degrees(np.arcsin(np.clip(np.median(up[known][:, 2]), -1, 1))))
        tilt = math.radians(track.uptilt)
        facing = up[known] @ np.array([0.0, -math.sin(tilt), math.cos(tilt)])
        look = float(np.degrees(np.arcsin(np.clip(np.median(facing), -1, 1))))
        along = np.abs(up[known] @ axis)
        elevation = float(np.degrees(np.arcsin(np.clip(np.median(along), 0, 1))))
    else:
        mid = side = nose = look = elevation = nan
    # The push while it turned hard: a pilot punches out once a flip is round.
    hard = rate >= 0.5 * float(rate.max()) if b > a else np.zeros(0, dtype=bool)
    push = track.push[a:b][hard] if hard.any() else track.push[a:b]
    spin = low = over = nan
    if known.mean() >= 0.6:
        about = np.einsum("ni,ni->n", track.rates[a:b], np.nan_to_num(up))
        spin = float(about.sum()) / track.rate_hz / float(known.mean())
        low = float(np.nanmin(upright))
        inverted = known & (np.nan_to_num(upright) < 0) & np.isfinite(track.push[a:b])
        if inverted.any():
            over = float(track.push[a:b][inverted].mean())
    return Stroke(
        start=track.seconds(a),
        end=track.seconds(b),
        axis=(float(axis[0]), float(axis[1]), float(axis[2])),
        degrees=degrees,
        rate=float(rate.mean()) if b > a else 0.0,
        peak=float(rate.max()) if b > a else 0.0,
        push=float(np.nanmean(push)) if np.isfinite(push).any() else nan,
        up_start=at(a),
        up_end=at(b - 1),
        up_mid=mid,
        side=side,
        nose=nose,
        look=look,
        axis_elevation=elevation,
        sure=float(np.mean(track.sure[a:b])) if b > a else 0.0,
        spin=spin,
        up_low=low,
        push_over=over,
    )


def strokes(track: Track, config: StrokeConfig | None = None) -> list[Stroke]:
    """Every stroke of the flight, in time order."""
    config = config or StrokeConfig()
    found: list[Stroke] = []
    for a, b in bursts(track, config):
        ends, steps = _resampled(track.rates[a:b], track.rate_hz, config.step_deg)
        if len(steps) == 0:
            continue
        sizes = np.linalg.norm(steps, axis=1)
        directions = steps / np.maximum(sizes, 1e-9)[:, None]
        pieces: list[tuple[int, int]] = []
        for low in range(0, len(directions), config.max_steps):
            high = min(len(directions), low + config.max_steps)
            pieces += [(low + p, low + q) for p, q in _cut(directions[low:high], config.split_cost)]
        for p, q in pieces:
            first = a if p == 0 else a + int(ends[p - 1])
            last = a + int(ends[q - 1])
            for low, high in _dips(track, first, max(last, first + 1), config):
                vector = track.rates[low:high].sum(axis=0) / track.rate_hz
                if float(np.linalg.norm(vector)) > 0:
                    found.append(_stroke(track, low, high, vector))
    return found
