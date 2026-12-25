"""How the quad was oriented through a whole recording: the attitude track.

Every trick reading starts here. The track holds, at an even sample rate:

- the quad's turning rates about its own axes (deg/s; pitch, yaw, roll; x right, y down,
  z forward, so a positive pitch lifts the nose: a back flip);
- which way is up, seen from the quad (a unit vector in the same axes; NaN where it is
  not known), so every moment says whether the quad was upright, inverted or on its side,
  and where its nose pointed;
- how hard the props pushed, relative to a hover (1.0 holds the quad up; a flip with the
  throttle cut reads about 0.3, a punch 2 or more; NaN where it is not known);
- how far the rates can be trusted (0-1).

Two sources build it:

- **An action camera's gyro log** (`from_gyro`). The rates are integrated into an
  orientation. An accelerometer on a flying quad does not feel gravity directly, only the
  props' push (and drag), but the push has to hold the quad up: averaged over a few
  seconds, in a frame that does not turn with the quad, it points straight up. That gives
  "up" at every moment, through darkness and blur. The push's strength is the throttle.
- **The picture** (`from_picture`), when there is no log: the optical flow's turning,
  and "up" only near the moments a gravity model (GeoCalib, `attitude.py`) read it,
  carried a little way forward and back by the rates.

The camera is tilted up on the quad. Everything here is in the quad's own axes: the
tilt is taken out first (`body_from_camera`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

GravityReading = tuple[float, tuple[float, float, float], float]  # s, up (camera), unsure deg


@dataclass(frozen=True)
class SameScene:
    """Two pictures, one before and one after a fast turn, that show the same scene: how the
    camera turned from one to the other, whole turns left out."""

    start: float  # s, the first picture
    end: float
    turned: tuple[float, float, float]  # rotation vector, deg: scene points, camera axes
    unsure: float  # deg


UP_BODY = np.array([0.0, -1.0, 0.0])  # the quad's own up (y points down)
NOSE_BODY = np.array([0.0, 0.0, 1.0])

# What the flow reads of a true turn above 100 deg/s, its blurred frames filled in:
# measured against the gyro on 11 recordings (2026-12-23).
FLOW_READS = 0.8
# deg/s: turning that swings the middle of the picture less than this cannot show whether
# something stayed there (`Track.held`).
LEAST_SWING = 15.0
# A surface tells which way is up (`off_the_ground`) when flown past at this speed over distance
# (1/s) or more, this share of the picture lies on it and the turning was this sure. Twice as
# near, it is as sure as the first of these (deg).
GROUND_NEAR = 1.0
GROUND_FLAT = 0.85
GROUND_SURE = 0.5
GROUND_EVERY_S = 0.2
GROUND_UNSURE = (12.0, 18.0)
# How far (deg) a camera may be tilted up, what freestyle quads usually fly with and how much
# that varies; a turn's axis strays so far from its roll or yaw spin, this share of the fast
# turning is neither, and this much of it (deg) counts as one turn. Known to under the last.
TILTS = np.arange(-10.0, 60.5, 0.5)
USUAL_TILT = (25.0, 9.0)
TILT_SPREAD, TILT_OTHERS, TILT_TURN = 9.0, 0.35, 200.0
TILT_UNSURE = 7.0
# One unbroken turn (its parts closer than this, s) says no more than this much turning (deg),
# however long it goes on: round and round a pole is not one roll after another.
TILT_BREAK, TILT_LONGEST = 0.3, 400.0
LEAST_SLIDE = 0.3  # radians/s things to the side must slide by to tell the way flown


@dataclass(frozen=True)
class TrackConfig:
    rate_hz: float = 200.0  # the track's sample rate
    # Gravity from the push: the push in the world frame, averaged over a window this wide
    # (s, Gaussian sigma), points up. Pushes past `clipped_g` hit the sensor's limit and
    # count `clipped_weight` as much (their direction is still right).
    up_sigma_s: float = 2.5
    clipped_g: float = 3.9
    clipped_weight: float = 0.3
    push_smooth_s: float = 0.03
    # Flow in blurred frames (`through_blur`): trusted under this little, filled from this
    # close (s), where the frames about it turned at least this fast (deg/s).
    blur_confidence: float = 0.3
    blur_reach_s: float = 0.08
    blur_rate: float = 150.0
    blur_share: float = 80.0  # percentile of the neighbours' turning about the axis
    # Height from the push: what it lifts beyond gravity, summed twice. Each sum drifts, so
    # each is kept about zero over this long (s, Gaussian sigma).
    climb_sigma_s: float = 4.0
    steady_g: float = 0.4  # pushes this near 1 g settle the accelerometer's signs
    # A gyro's offset is the mean rate over still stretches: under `still_rate` deg/s for
    # at least `still_s`.
    still_rate: float = 4.0
    still_s: float = 1.0
    # Picture tracks: a gravity reading more unsure than this (deg) is not used, and none
    # is surer than the least, whatever it says. The flow's turning strays from the truth
    # by a share of what it read, and as a random walk (deg per root second) that grows
    # where the flow was unsure. Measured against the gyro on 8 recordings (2026-12-24):
    # a turn is seldom read long (5 in 100 by a fifth), but often short, the more so the
    # more of it was unsure.
    max_uncertainty: float = 25.0
    least_uncertainty: float = 6.0
    strays_share: float = 0.1
    short_share: float = 0.12
    short_unsure: float = 1.2
    strays: float = 12.0
    strays_unsure: float = 50.0
    # Which way up each reading was (`settle`): what it costs to take one for a picture
    # taken upside down, for one read with the picture turned a quarter, and to pass one
    # over as misread, at most this many in a row.
    upside_down: float = 1.0
    upside_down_calm: float = 6.0  # ... while hardly turning (no quad hangs upside down)
    calm_rate: float = 150.0  # deg/s, over `calm_s` about the reading
    calm_s: float = 0.3
    on_its_side: float = 1.0
    # Where the picture was also read as a level camera would have taken it (`level_gravity`),
    # what it costs to believe the picture as it was instead.
    unlevelled: float = 1.0
    # The model never says more than about 40 degrees up or down: past this (sine) it may
    # have been looking straight up or down, so unsure (deg).
    steep: float = 0.5
    straight_cost: float = 0.5
    straight_unsure: float = 22.0
    skip_cost: float = 3.0
    skip_calm: float = 8.0  # ... while hardly turning: an upright calm picture reads well
    skip_ground: float = 2.0  # ... and a surface that was no ground, but a wall
    most_skipped: int = 4
    skipped_s: float = 1.3  # ... or all within so long: two cameras give twice as many
    # No freestyle quad turns much faster than this (deg/s, over `fast_s`), so a stretch
    # that would need it is not one; how hard that holds (deg/s).
    fastest: float = 1200.0
    fastest_spread: float = 100.0
    fast_s: float = 0.1
    # Two pictures of one scene either side of a turn (`returned`) are believed when taking
    # the turning to them costs less than this.
    same_cost: float = 4.0
    passes: int = 3  # of settling the readings and correcting the turning by them
    known_deg: float = 25.0  # up is known where the readings together are this sure
    flow_reads: float = FLOW_READS


@dataclass(frozen=True)
class Track:
    rate_hz: float
    start: float  # recording seconds at sample 0
    rates: FloatArray  # (n, 3) deg/s, the quad's (pitch, yaw, roll)
    up: FloatArray  # (n, 3) unit "up" in the quad's axes; NaN rows unknown
    push: FloatArray  # (n,) push relative to a hover; NaN unknown
    sure: FloatArray  # (n,) 0-1
    source: str  # "gyro" or "picture"
    uptilt: float = 0.0  # deg, the camera's up-tilt that was taken out
    climb: FloatArray | None = None  # (n,) m/s upwards, good over a few seconds; None unknown
    # (n,) 1/s: how fast what the camera sees grows (closing in on it) or shrinks (drawing
    # away), from the picture; None unknown.
    closing: FloatArray | None = None
    # (n, 2) deg/s: how the middle of the picture moves right and down; None or NaN unknown.
    middle: FloatArray | None = None
    # (n, 3): the way flown in the quad's axes, as long as things to the side slide by
    # (radians/s: speed over distance), from the picture; None or 0 unknown.
    way: FloatArray | None = None
    others: tuple[Track, ...] = ()  # the same flight read otherwise, on the same clock

    def __len__(self) -> int:
        return len(self.rates)

    @property
    def stop(self) -> float:
        """Recording seconds where the track ends."""
        return self.start + len(self.rates) / self.rate_hz

    def seconds(self, index: float) -> float:
        return self.start + index / self.rate_hz

    def rise(self, start: float, end: float) -> float:
        """Metres climbed between two moments (negative: dropped); NaN unknown."""
        if self.climb is None:
            return math.nan
        a, b = max(0, self.index(start)), min(len(self), self.index(end))
        return float(self.climb[a:b].sum() / self.rate_hz) if b > a else math.nan

    def flown(self, start: float, end: float) -> FloatArray:
        """The way flown between two moments, on average, level with the ground as the quad
        lay: along its nose, to its right, and up (shares of 1); NaN where nothing was near
        enough to tell."""
        unknown = np.full(3, np.nan)
        if self.way is None:
            return unknown
        a, b = max(0, self.index(start)), max(1, self.index(end))
        way, up = self.way[a:b], self.up[a:b]
        way = np.where(np.isfinite(up).all(axis=1)[:, None], way, 0.0)
        strength = np.linalg.norm(way, axis=1)
        if len(way) == 0 or strength.mean() < LEAST_SLIDE:
            return unknown
        up = np.nan_to_num(up)
        climbs = np.einsum("ni,ni->n", way, up)
        flat = way - climbs[:, None] * up
        nose = NOSE_BODY - (up @ NOSE_BODY)[:, None] * up
        nose /= np.maximum(np.linalg.norm(nose, axis=1), 0.2)[:, None]
        right = np.cross(-up, nose)
        ahead, side = np.einsum("ni,ni->n", flat, nose), np.einsum("ni,ni->n", flat, right)
        return np.array([ahead.sum(), side.sum(), climbs.sum()]) / strength.sum()

    def carried(self, start: float, end: float) -> float:
        """How the quad flew through a turn between two moments: towards 1 when its way turned
        with it, as round a loop, towards -1 when it kept its way while it turned over, as in a
        flip. NaN where nothing was near enough to tell for half of it."""
        if self.way is None:
            return math.nan
        a, b = max(0, self.index(start)), max(1, self.index(end))
        way = self.way[a:b]
        size = np.linalg.norm(way, axis=1)
        known = size >= LEAST_SLIDE
        if len(way) == 0 or known.mean() < 0.5:
            return math.nan
        way = way[known] / size[known, None]
        world = _matrices(_orientations(self.rates[a:b], self.rate_hz))[known]
        kept = np.einsum("nij,nj->ni", world, way).mean(axis=0)
        return float(np.linalg.norm(way.mean(axis=0)) - np.linalg.norm(kept))

    def closing_in(self, start: float, end: float) -> float:
        """How fast the picture grew between two moments (1/s, on average); NaN unknown."""
        if self.closing is None:
            return math.nan
        piece = self.closing[max(0, self.index(start)) : max(1, self.index(end))]
        return float(np.mean(piece)) if len(piece) else math.nan

    def held(self, start: float, end: float) -> float:
        """How much what was in the middle of the picture stayed there while the quad turned
        between two moments: about 1 circling something with the nose on it, about 0 turning
        on the spot. NaN unknown, or when the turn was about the way the camera faces."""
        if self.middle is None:
            return math.nan
        a, b = max(0, self.index(start)), max(1, self.index(end))
        seen = self.middle[a:b]
        turned = body_from_camera(self.rates[a:b], -self.uptilt)[: len(seen)]
        # What turning on the spot does to the middle: it runs against a yaw, with a pitch.
        swung = np.stack([-turned[:, 1], turned[:, 0]], axis=1)
        known = np.isfinite(seen).all(axis=1)
        size = float((swung[known] ** 2).sum())
        if known.mean() < 0.5 or size < known.sum() * LEAST_SWING**2:
            return math.nan
        return 1.0 - float((seen[known] * swung[known]).sum()) / size

    def seeing(
        self,
        fps: float,
        closing: FloatArray,
        middle: FloatArray | None,
        way: FloatArray | None = None,
    ) -> Track:
        """This track with what the picture's flow saw beside the turning, per frame: how fast
        it was ``closing`` in (1/s), how its ``middle`` moved (deg/s) and the ``way`` the
        camera flew, in the camera's axes (radians/s that things to the side slid by)."""
        if len(closing) == 0:
            return self
        times = self.start + np.arange(len(self)) / self.rate_hz
        frame = np.round(times * fps).astype(int)
        inside = (frame >= 0) & (frame < len(closing))
        near = np.clip(frame, 0, len(closing) - 1)
        moved = None
        if middle is not None:
            moved = np.where(inside[:, None], middle[near], np.nan)
        flown = None
        if way is not None:
            seen = np.where(inside[:, None], np.nan_to_num(way[near]), 0.0)
            flown = body_from_camera(seen, self.uptilt)
        closed = np.where(inside, closing[near], 0.0)
        return replace(self, closing=closed, middle=moved, way=flown)

    def index(self, seconds: float) -> int:
        return round((seconds - self.start) * self.rate_hz)

    def heading_change(self, start: float, end: float) -> float:
        """Degrees the nose's heading changed between two moments (0-180), however the quad
        got there; NaN when up is unknown or the nose stood near the vertical."""
        a, b = max(0, self.index(start)), min(len(self) - 1, self.index(end))
        if b <= a or not np.isfinite(self.up[[a, b]]).all():
            return math.nan
        turned = _matrices(_orientations(self.rates[a : b + 1], self.rate_hz)[-1:])[0]
        # Both noses and both ups in the axes the quad had at the start.
        flat = []
        for nose, up in ((NOSE_BODY, self.up[a]), (turned @ NOSE_BODY, turned @ self.up[b])):
            level = nose - float(nose @ up) * up
            size = float(np.linalg.norm(level))
            if size < 0.4:
                return math.nan
            flat.append(level / size)
        return math.degrees(math.acos(float(np.clip(flat[0] @ flat[1], -1.0, 1.0))))

    @property
    def upright(self) -> FloatArray:
        """Per sample: cosine of the tilt from level (1 upright, 0 on its side, -1
        inverted); NaN unknown."""
        return np.asarray(self.up @ UP_BODY, dtype=np.float64)

    @property
    def nose(self) -> FloatArray:
        """Per sample: how far the nose pointed above the horizon (deg); NaN unknown."""
        return np.asarray(np.degrees(np.arcsin(np.clip(self.up @ NOSE_BODY, -1.0, 1.0))))


# Rotations -----------------------------------------------------------------------------


def body_from_camera(vectors: FloatArray, uptilt: float) -> FloatArray:
    """Camera-axes vectors (x right, y down, z forward) in the quad's axes, for a camera
    tilted up ``uptilt`` degrees (as `attitude.Attitude.body_axis`)."""
    tilt = math.radians(uptilt)
    c, s = math.cos(tilt), math.sin(tilt)
    out = np.empty_like(vectors, dtype=np.float64)
    out[..., 0] = vectors[..., 0]
    out[..., 1] = vectors[..., 1] * c - vectors[..., 2] * s
    out[..., 2] = vectors[..., 1] * s + vectors[..., 2] * c
    return out


def _orientations(rates: FloatArray, rate_hz: float) -> FloatArray:
    """(n, 4) unit quaternions (w, x, y, z), body to world, integrating body ``rates``
    (deg/s) from the identity. Sample k is the orientation at the start of step k."""
    count = len(rates)
    out = np.empty((count, 4))
    w, x, y, z = 1.0, 0.0, 0.0, 0.0
    half = math.radians(1.0) / rate_hz / 2.0
    for k in range(count):
        out[k] = (w, x, y, z)
        a, b, c = rates[k, 0] * half, rates[k, 1] * half, rates[k, 2] * half
        angle = math.sqrt(a * a + b * b + c * c)
        if angle < 1e-12:
            continue
        sin = math.sin(angle) / angle
        qw, qx, qy, qz = math.cos(angle), a * sin, b * sin, c * sin
        w, x, y, z = (
            w * qw - x * qx - y * qy - z * qz,
            w * qx + x * qw + y * qz - z * qy,
            w * qy - x * qz + y * qw + z * qx,
            w * qz + x * qy - y * qx + z * qw,
        )
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return out


def _matrices(quaternions: FloatArray) -> FloatArray:
    """(n, 3, 3) rotation matrices of (w, x, y, z) quaternions."""
    w, x, y, z = (quaternions[:, i] for i in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def _gaussian(values: FloatArray, weights: FloatArray, sigma: float) -> FloatArray:
    """Weighted Gaussian smoothing along axis 0 (``sigma`` in samples), by FFT-free
    separable convolution on cumulative sums of a box cascade (three boxes)."""
    width = max(1, round(math.sqrt(12 * sigma * sigma / 3 + 1)))
    num = values * weights[:, None] if values.ndim == 2 else values * weights
    den = weights.astype(np.float64)
    for _ in range(3):
        num = _box(num, width)
        den = _box(den, width)
    den = np.maximum(den, 1e-9)
    return np.asarray(num / (den[:, None] if values.ndim == 2 else den), dtype=np.float64)


def _box(values: FloatArray, width: int) -> FloatArray:
    """Centred moving sum over ``width`` samples, clipped at the ends."""
    count = len(values)
    padded = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)])
    index = np.arange(count)
    low = np.clip(index - width // 2, 0, count)
    high = np.clip(index + (width - width // 2), 0, count)
    return np.asarray(padded[high] - padded[low], dtype=np.float64)


# Resampling -----------------------------------------------------------------------------


def resample(times: FloatArray, values: FloatArray, rate_hz: float) -> tuple[float, FloatArray]:
    """Mean of ``values`` (n, k) over even bins of 1/``rate_hz`` s: (first bin's time,
    (m, k) means). Bins with no sample take the nearest value."""
    start = float(times[0])
    bins = np.floor((times - start) * rate_hz).astype(np.int64)
    count = int(bins[-1]) + 1
    sums = np.zeros((count, values.shape[1]))
    np.add.at(sums, bins, values)
    hits = np.bincount(bins, minlength=count).astype(np.float64)
    out = sums / np.maximum(hits, 1.0)[:, None]
    empty = hits == 0
    if empty.any():
        filled = np.flatnonzero(~empty)
        nearest = filled[
            np.clip(np.searchsorted(filled, np.flatnonzero(empty)), 0, len(filled) - 1)
        ]
        out[empty] = out[nearest]
    return start, out


# From a gyro log ------------------------------------------------------------------------


def still_offset(rates: FloatArray, rate_hz: float, config: TrackConfig) -> FloatArray:
    """The gyro's resting offset (deg/s): its mean rate over still stretches, 0 if none."""
    slow = np.linalg.norm(rates - np.median(rates, axis=0), axis=1) < config.still_rate
    need = max(1, int(config.still_s * rate_hz))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], slow.astype(np.int8), [0]])))
    picked = np.zeros(len(rates), dtype=bool)
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a >= need:
            picked[a:b] = True
    if not picked.any():
        return np.zeros(3)
    return np.asarray(rates[picked].mean(axis=0), dtype=np.float64)


def likely_uptilt(rates: FloatArray, rate_hz: float) -> tuple[float, float]:
    """The camera's up-tilt from its turning (camera axes, deg/s) and how unsure it is, deg.

    Rolls turn about the quad's nose and yaw spins about its up axis, a quarter turn apart
    about the camera's x axis: folded by that quarter, both stand at the tilt. Every fast turn
    is taken to be one of them, a little off, or something else altogether, and with few of
    them the answer stays near what freestyle quads fly with."""
    size = np.linalg.norm(rates, axis=1)
    fast = (size > 150.0) & (np.abs(rates[:, 0]) < 0.35 * size)
    angles = np.degrees(np.arctan2(rates[fast, 1], rates[fast, 2]))
    turns = size[fast] / rate_hz / TILT_TURN
    at = np.flatnonzero(fast)
    one = np.concatenate([[0], np.cumsum(np.diff(at) > TILT_BREAK * rate_hz)]) if len(at) else at
    long = np.bincount(one, turns) * TILT_TURN if len(at) else turns
    turns *= np.minimum(1.0, TILT_LONGEST / np.maximum(long, 1.0))[one]
    off = (angles[None] - TILTS[:, None] + 45.0) % 90.0 - 45.0
    told = 90.0 / (TILT_SPREAD * math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * (off / TILT_SPREAD) ** 2)
    fits = np.log((1.0 - TILT_OTHERS) * told + TILT_OTHERS) @ turns
    usual, spread = USUAL_TILT
    fits -= 0.5 * ((TILTS - usual) / spread) ** 2
    chance = np.exp(fits - fits.max())
    chance /= chance.sum()
    unsure = math.sqrt(float(chance @ (TILTS - chance @ TILTS) ** 2))
    return float(TILTS[int(np.argmax(fits))]), unsure


def uptilt_from_turns(rates: FloatArray, rate_hz: float) -> float | None:
    """The camera's up-tilt (deg) from its turning; None without enough rolls and spins."""
    tilt, unsure = likely_uptilt(rates, rate_hz)
    return tilt if unsure < TILT_UNSURE else None


def oriented_push(accel: FloatArray) -> FloatArray:
    """Accelerometer readings put in g and pointing the push's way: a camera may log in
    m/s^2 or with the opposite sign, and the push must read about +1 g along up on
    average."""
    size = float(np.median(np.linalg.norm(accel, axis=1)))
    if size > 4.0:  # m/s^2
        accel = accel / 9.80665
    return accel


def _signed_push(
    cam_push: FloatArray, matrices: FloatArray, uptilt: float, config: TrackConfig
) -> FloatArray:
    """The push in body axes, with the accelerometer's x and z turned round when that fits
    the gyro better. A RunCam Thumb 2 logs them opposite to its gyro's. Gravity stands
    still in the world, so with the right signs the push, turned into the world by the
    gyro, keeps its direction and averages longer than with the wrong ones."""
    tried = []
    for signs in ((1.0, 1.0, 1.0), (-1.0, 1.0, -1.0)):
        push = body_from_camera(cam_push * np.array(signs), uptilt)
        size = np.linalg.norm(push, axis=1)
        steady = (np.abs(size - 1.0) < config.steady_g).astype(np.float64)
        world = np.einsum("nij,nj->ni", matrices, push) / np.maximum(size, 1e-9)[:, None]
        mean = _gaussian(world, steady + 1e-6, config.up_sigma_s * config.rate_hz)
        straight = np.einsum("ni,ni->n", world, mean)
        tried.append((float(np.sum(straight * steady)), push))
    return max(tried, key=lambda item: item[0])[1]


def from_gyro(
    times: FloatArray,
    gyro: FloatArray,
    accel: FloatArray | None,
    *,
    start: float = 0.0,
    uptilt: float | None = None,
    accel_signs: tuple[float, float, float] | None = None,
    config: TrackConfig | None = None,
) -> Track:
    """The track of a gyro log: ``times`` (s on the recording's clock), ``gyro`` (n, 3)
    deg/s and ``accel`` (n, 3) in the camera's axes (x right, y down, z forward; pitch,
    yaw, roll for the rates). ``uptilt`` (deg) is found from the turning when not given,
    and ``accel_signs`` (its axes against the gyro's) from which fit the gyro best."""
    config = config or TrackConfig()
    rate = config.rate_hz
    columns = [gyro] if accel is None else [gyro, oriented_push(accel)]
    first, values = resample(times, np.hstack(columns), rate)
    cam_rates = values[:, :3]
    cam_rates = cam_rates - still_offset(cam_rates, rate, config)
    cam_push = values[:, 3:6] if accel is not None else None
    if uptilt is None:
        uptilt, _ = likely_uptilt(cam_rates, rate)
    rates = body_from_camera(cam_rates, uptilt)
    count = len(rates)
    if cam_push is None:
        nan = np.full(count, np.nan)
        return Track(
            rate,
            start + first,
            rates,
            np.full((count, 3), np.nan),
            nan,
            np.ones(count),
            "gyro",
            uptilt,
        )
    matrices = _matrices(_orientations(rates, rate))
    if accel_signs is None:
        push = _signed_push(cam_push, matrices, uptilt, config)
    else:
        push = body_from_camera(cam_push * np.array(accel_signs), uptilt)
    if float(np.median(push @ UP_BODY)) < 0:
        push = -push  # the log's sign is the other way round
    world = np.einsum("nij,nj->ni", matrices, push)
    size = np.linalg.norm(push, axis=1)
    weights = np.where(size >= config.clipped_g, config.clipped_weight, 1.0)
    mean_up = _gaussian(world, weights, config.up_sigma_s * rate)
    mean_up /= np.maximum(np.linalg.norm(mean_up, axis=1), 1e-9)[:, None]
    up = np.einsum("nji,nj->ni", matrices, mean_up)  # world to body: transpose
    strength = _gaussian(size, np.ones(count), max(1.0, config.push_smooth_s * rate))
    climb = climb_rate(np.einsum("ni,ni->n", push, up), rate, config)
    return Track(rate, start + first, rates, up, strength, np.ones(count), "gyro", uptilt, climb)


def climb_rate(lift: FloatArray, rate_hz: float, config: TrackConfig) -> FloatArray:
    """Vertical speed (m/s) from ``lift``, the push's upward part in g."""
    sigma, even = config.climb_sigma_s * rate_hz, np.ones(len(lift))
    speed = np.cumsum(lift - _gaussian(lift, even, sigma)) * 9.80665 / rate_hz
    return np.asarray(speed - _gaussian(speed, even, sigma), dtype=np.float64)


# From the picture -----------------------------------------------------------------------


@dataclass(frozen=True)
class Way:
    """One way a gravity reading may be meant."""

    up: FloatArray  # unit, in the quad's axes
    cost: float  # of believing it
    unsure: float  # deg


@dataclass(frozen=True)
class Reading:
    index: int
    ways: tuple[Way, ...]
    skip: float  # what it costs to pass it over as misread


@dataclass(frozen=True)
class Settled:
    """A gravity reading with its way up settled."""

    index: int
    up: FloatArray  # in the quad's axes
    unsure: float
    scale: float = 1.0  # what the turning since the one before was, over what was read


@dataclass(frozen=True)
class Drift:
    """How far the flow's turning may have strayed between two samples."""

    turned: FloatArray  # deg turned up to each sample
    read: FloatArray  # ... and what the flow read of them
    speed: FloatArray  # deg/s, smoothed
    unseen: FloatArray  # ... the part of them read from unsure frames
    walked: FloatArray  # deg^2 of random walk up to each sample
    vector: FloatArray  # (n, 3) the turning summed up to each sample, deg, body axes
    share: float

    @classmethod
    def of(
        cls,
        rates: FloatArray,
        sure: FloatArray,
        rate_hz: float,
        config: TrackConfig,
        read: FloatArray | None = None,
    ) -> Drift:
        """The drift of ``rates``, which may have been corrected from the ``read`` ones."""
        walk = config.strays**2 + (config.strays_unsure * (1.0 - sure)) ** 2
        speed = np.linalg.norm(rates, axis=1)
        first = speed if read is None else np.linalg.norm(read, axis=1)
        width = max(1, round(config.fast_s * rate_hz))
        return cls(
            np.cumsum(speed) / rate_hz,
            np.cumsum(first) / rate_hz,
            _box(speed, width) / width,
            np.cumsum(speed * (1.0 - sure)) / rate_hz,
            np.cumsum(walk) / rate_hz,
            np.cumsum(rates, axis=0) / rate_hz,
            config.strays_share,
        )

    def variance(self, a: NDArray[np.int64], b: NDArray[np.int64]) -> FloatArray:
        """deg^2 between the samples ``a`` and ``b`` (broadcast together)."""
        share = self.share * (self.turned[a] - self.turned[b])
        return np.asarray(share**2 + np.abs(self.walked[a] - self.walked[b]), dtype=np.float64)


SCALES = np.arange(0.7, 2.41, 0.1)  # what a turn may have been, over what the flow read


def _turned_by(vectors: FloatArray, turns: FloatArray) -> FloatArray:
    """``vectors`` (m, 3) as seen after each of the rotation vectors ``turns`` (k, 3; deg,
    body axes): (k, m, 3)."""
    size = np.radians(np.linalg.norm(turns, axis=1))
    axis = np.radians(turns) / np.maximum(size, 1e-9)[:, None]
    along = axis @ vectors.T
    cross = np.cross(axis[:, None, :], vectors[None, :, :])
    c, s = np.cos(size)[:, None, None], np.sin(size)[:, None, None]
    return np.asarray(
        vectors[None] * c - cross * s + axis[:, None, :] * along[..., None] * (1 - c),
        dtype=np.float64,
    )


def settle(
    world: FloatArray,
    drift: Drift,
    readings: Sequence[Reading],
    rate_hz: float,
    config: TrackConfig,
) -> list[Settled]:
    """Which way up each reading was. A single picture gives the line of the horizon but
    not which side of it is the sky: the model takes every picture for an upright one, so
    it reads one taken upside down as its mirror, and one of plain sky or ground as tilted
    halfway. The turning between the readings tells.

    This finds the cheapest run of ways through the readings: each step costs by how far
    the next reading is from where the turning (``world``, body to world matrices) carried
    the last one, the turning scaled as suits best (it is often read short, where it was
    blurred, and seldom long). A reading that fits no way is passed over at a price."""
    if not readings:
        return []
    ways = [np.stack([way.up for way in r.ways]) for r in readings]
    unsure = [np.array([way.unsure for way in r.ways]) for r in readings]
    says = [ways[j] @ world[r.index].T for j, r in enumerate(readings)]
    index = np.array([r.index for r in readings])
    skipped = np.concatenate([[0.0], np.cumsum([r.skip for r in readings])])
    first = np.searchsorted(index, index - config.skipped_s * rate_hz)
    first = np.clip(np.minimum(first, np.arange(len(index)) - 1 - config.most_skipped), 0, None)
    best: list[FloatArray] = []
    back: list[list[tuple[int, int, float]]] = []
    for j, reading in enumerate(readings):
        own = np.array([way.cost for way in reading.ways])
        cost = own + skipped[j]
        came = [(-1, -1, 1.0)] * len(own)
        for i in range(int(first[j]), j):
            a, b = index[i], index[j]
            turned = float(drift.turned[b] - drift.turned[a])
            unseen = float(drift.unseen[b] - drift.unseen[a]) / max(turned, 1e-9)
            spread = unsure[i][:, None] ** 2 + unsure[j][None, :] ** 2
            spread += float(drift.walked[b] - drift.walked[a])
            # Over what the flow read, with what earlier passes made of it.
            read = float(drift.read[b] - drift.read[a])
            over = SCALES * (turned / read if read > 1e-6 else 1.0) - 1.0
            short = over / (config.short_share + config.short_unsure * unseen**3)
            stretch = np.where(over > 0.0, short, (over / drift.share) ** 2 / 2.0)
            top = float(drift.speed[a : b + 1].max())
            beyond = np.maximum(0.0, SCALES * top - max(top, config.fastest))
            stretch = stretch + (beyond / config.fastest_spread) ** 2 / 2.0
            extra = (SCALES - 1.0)[:, None] * (drift.vector[b] - drift.vector[a])[None, :]
            carried = _turned_by(says[i] @ world[b], extra)  # (scales, ways of i, 3)
            apart = np.degrees(np.arccos(np.clip(carried @ ways[j].T, -1, 1)))
            step = apart**2 / (2 * spread) + stretch[:, None, None]
            scale = np.argmin(step, axis=0)
            step = np.take_along_axis(step, scale[None], axis=0)[0]
            step = step + best[i][:, None] + (skipped[j] - skipped[i + 1])
            pick = np.argmin(step, axis=0)
            total = step[pick, np.arange(len(own))] + own
            for k in np.flatnonzero(total < cost):
                way = int(pick[k])
                cost[k], came[int(k)] = total[k], (i, way, float(SCALES[scale[way, k]]))
        best.append(cost)
        back.append(came)
    ends = [float(best[j].min()) + skipped[-1] - skipped[j + 1] for j in range(len(readings))]
    at = int(np.argmin(ends))
    way = int(np.argmin(best[at]))
    found: list[Settled] = []
    while at >= 0:
        before, came_way, scaled = back[at][way]
        found.append(Settled(readings[at].index, ways[at][way], unsure[at][way], scaled))
        at, way = before, came_way
    return found[::-1]


def fused_up(
    world: FloatArray,
    drift: Drift,
    settled: Sequence[Settled],
    samples: NDArray[np.int64],
    config: TrackConfig,
) -> FloatArray:
    """(k, 3) unit up in the quad's axes at ``samples`` from gravity readings carried along
    the turning; NaN rows where they do not tell. Each reading, turned into the world, says
    where up is; every sample takes their average, each counting less the further the
    turning had to carry it."""
    up = np.full((len(samples), 3), np.nan)
    if not settled:
        return up
    index = np.array([one.index for one in settled])
    says = np.stack([world[one.index] @ one.up for one in settled])
    unsure = np.array([one.unsure for one in settled])
    block = 4096
    for low in range(0, len(samples), block):
        some = samples[low : low + block]
        weights = 1.0 / (unsure[None, :] ** 2 + drift.variance(some[:, None], index[None, :]))
        total = weights @ says
        size = np.linalg.norm(total, axis=1)
        known = np.sqrt(1.0 / weights.sum(axis=1)) <= config.known_deg
        known &= size > 0.5 * weights.sum(axis=1)  # readings that point every way tell nothing
        rows = low + np.flatnonzero(known)
        up[rows] = np.einsum("nji,nj->ni", world[some[known]], total[known] / size[known][:, None])
    return up


def corrected(
    rates: FloatArray,
    rate_hz: float,
    drift: Drift,
    anchors: Sequence[Settled],
    config: TrackConfig,
) -> FloatArray:
    """``rates`` corrected between each two ``anchors`` (where up is known) until they take
    the first one's up to the second's. The flow reads a fast turn short, by an amount that
    changes with the blur, and loses the turning over plain sky. Of all the corrections (the
    turning scaled, and a steady turning added), the likeliest is taken."""
    out = rates.copy()
    for start, stop in itertools.pairwise(anchors):
        first, last = start.index, stop.index
        if last - first < 2:
            continue
        piece = rates[first:last]
        seconds = (last - first) / rate_hz
        walk = math.sqrt(float(drift.walked[last] - drift.walked[first])) / seconds
        # Whatever the readings say, it did not turn faster than a quad can.
        top = float(drift.speed[first : last + 1].max())
        room = max(0.02, config.fastest / max(top, 1.0) - stop.scale)
        spread = np.array([min(config.strays_share, room), walk, walk, walk])
        likely = np.array([stop.scale - 1.0, 0.0, 0.0, 0.0])
        weight = 1.0 / math.hypot(start.unsure, stop.unsure)

        def ends(change: FloatArray, piece: FloatArray = piece, up: FloatArray = start.up) -> Any:
            turning = piece * (1.0 + change[0]) + change[1:]
            whole = _matrices(_orientations(np.vstack([turning, turning[-1:]]), rate_hz))[-1]
            return whole.T @ up

        change = likely.copy()
        for _ in range(4):
            here = ends(change)
            if float(np.linalg.norm(stop.up - here)) < 0.01:
                break
            nudges = np.diag([0.01, 1.0, 1.0, 1.0])
            slope = [(ends(change + nudge) - here) / nudge.max() for nudge in nudges]
            jacobian = np.degrees(np.stack(slope, axis=1)) * weight
            miss = np.degrees(stop.up - here) * weight
            left = jacobian.T @ jacobian + np.diag(1.0 / spread**2)
            right = jacobian.T @ miss - (change - likely) / spread**2
            change = change + np.linalg.solve(left, right)
        out[first:last] = piece * (1.0 + change[0]) + change[1:]
    return out


def _rotation(vector: FloatArray) -> FloatArray:
    """The matrix of a rotation vector (deg)."""
    size = math.radians(float(np.linalg.norm(vector)))
    if size < 1e-9:
        return np.eye(3)
    x, y, z = np.radians(vector) / size
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.asarray(np.eye(3) + math.sin(size) * cross + (1 - math.cos(size)) * cross @ cross)


def _vector(rotation: FloatArray) -> FloatArray:
    """The rotation vector (deg) of a matrix."""
    size = math.acos(float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    if size > 3.1:  # near a half turn the skew part vanishes: the axis is in the even part
        even = (rotation + np.eye(3)) / 2.0
        axis = even[:, int(np.argmax(np.diag(even)))]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        return np.asarray(math.degrees(size) * axis * (1.0 if axis @ skew >= 0 else -1.0))
    if size < 1e-6:
        return np.zeros(3)
    return np.asarray(math.degrees(size) / (2.0 * math.sin(size)) * skew)


def returned(
    rates: FloatArray,
    rate_hz: float,
    drift: Drift,
    scenes: Sequence[SameScene],
    uptilt: float,
    config: TrackConfig,
) -> FloatArray:
    """``rates`` corrected so that each two pictures of the same scene are the turn apart that
    they show. They cannot tell a whole turn from none, so of all the turnings that end there
    (the read one scaled, and a steady turning added), the likeliest is taken: a spin read as
    280 degrees that comes back to the same view was one of 360. Two pictures that no likely
    turning takes to each other only look alike, and are left out."""
    out = rates.copy()
    onto = body_from_camera(np.eye(3), uptilt).T
    for scene in sorted(scenes, key=lambda one: one.start - one.end):  # the longest first
        first, last = round(scene.start * rate_hz), round(scene.end * rate_hz)
        if first < 0 or last >= len(rates) or last - first < 2:
            continue
        piece = out[first:last]
        seconds = (last - first) / rate_hz
        want = onto @ _rotation(np.asarray(scene.turned)) @ onto.T
        turned = max(float(drift.turned[last] - drift.turned[first]), 1e-9)
        unseen = float(drift.unseen[last] - drift.unseen[first]) / turned
        walk = math.sqrt(float(drift.walked[last] - drift.walked[first]) + scene.unsure**2)
        walk = max(walk, config.strays_share * turned) / seconds
        top = float(drift.speed[first : last + 1].max())
        best: tuple[float, FloatArray] | None = None
        for scale in SCALES:
            over = scale * turned / max(float(drift.read[last] - drift.read[first]), 1e-9) - 1.0
            cost = (
                over / (config.short_share + config.short_unsure * unseen**3)
                if over > 0
                else (over / config.strays_share) ** 2 / 2.0
            )
            fast = max(0.0, scale * top - max(top, config.fastest)) / config.fastest_spread
            cost += fast**2 / 2.0
            if cost > config.same_cost:
                continue
            added = np.zeros(3)
            for _ in range(4):
                turning = piece * scale + added
                whole = _matrices(_orientations(np.vstack([turning, turning[-1:]]), rate_hz))
                # What is left to turn at the end, spread over the stretch in body axes there.
                left = _vector(whole[-1].T @ want.T)
                if float(np.linalg.norm(left)) < 0.5:
                    break
                slope = np.mean(whole[-1].T @ whole[:-1], axis=0)
                added = added + np.linalg.lstsq(slope, left / seconds, rcond=0.05)[0]
            else:
                continue
            cost += float(added @ added) / (2 * walk**2)
            if cost <= config.same_cost and (best is None or cost < best[0]):
                best = cost, turning
        if best is not None:
            out[first:last] = best[1]
    return out


def through_blur(
    rotation: FloatArray, confidence: FloatArray, fps: float, config: TrackConfig
) -> FloatArray:
    """The flow's turning with its blurred frames filled in. In a fast turn the flow loses
    many frames and reads next to nothing in them, never too much, so a blurred frame
    takes the turning about the local axis that the better frames near it read."""
    out = rotation.copy()
    reach = max(1, round(config.blur_reach_s * fps))
    for k in np.flatnonzero(confidence < config.blur_confidence):
        near = rotation[max(0, k - reach) : k + reach + 1]
        total = near.sum(axis=0)
        size = float(np.linalg.norm(total))
        if size / len(near) < config.blur_rate:
            continue
        axis = total / size
        out[k] = axis * float(np.percentile(near @ axis, config.blur_share))
    return out


def off_the_ground(onto: FloatArray, confidence: FloatArray, fps: float) -> list[GravityReading]:
    """Which way is up (seconds, unit vector in the camera's axes, how sure in degrees) where
    the camera flew close over one flat surface: straight away from it, if it was the ground.
    ``onto`` per frame: the way onto the surface, as long as speed over distance, and the share
    of the picture that lies on it (`motion.ONTO_X`)."""
    near = np.linalg.norm(np.nan_to_num(onto[:, :3]), axis=1)
    flat = np.nan_to_num(onto[:, 3])
    good = (near >= GROUND_NEAR) & (flat >= GROUND_FLAT) & (confidence >= GROUND_SURE)
    good = np.where(good, flat * np.minimum(near, 3.0 * GROUND_NEAR), 0.0)
    width = max(1, round(GROUND_EVERY_S * fps))
    found = []
    for start in range(0, len(good), width):
        k = start + int(np.argmax(good[start : start + width]))
        if good[k] > 0:
            up = tuple(float(v) for v in -onto[k, :3] / near[k])
            unsure = GROUND_UNSURE[0] if near[k] >= 2 * GROUND_NEAR else GROUND_UNSURE[1]
            found.append((k / fps, (up[0], up[1], up[2]), unsure))
    return found


def from_picture(
    rotation: FloatArray,
    fps: float,
    *,
    confidence: FloatArray | None = None,
    gravity: Sequence[GravityReading] = (),
    turned_gravity: Sequence[GravityReading] = (),
    level_gravity: Sequence[GravityReading] = (),
    ground: Sequence[GravityReading] = (),
    scenes: Sequence[SameScene] = (),
    throttle: FloatArray | None = None,
    uptilt: float = 0.0,
    reads: tuple[float, float, float] | None = None,
    config: TrackConfig | None = None,
) -> Track:
    """The track of a recording without a gyro log: the flow's per-frame ``rotation``
    (deg/s, camera pitch, yaw, roll, of which it ``reads`` these shares), ``gravity`` readings
    (seconds, unit up in camera axes, uncertainty deg; ``turned_gravity`` from the pictures
    turned a quarter, ``level_gravity`` from them drawn upright by a first track, ``ground``
    from the surface flown past, `off_the_ground`) and the OSD's ``throttle`` per frame
    (percent; NaN unread). Samples are the frames."""
    config = config or TrackConfig()
    count = len(rotation)
    turning = np.nan_to_num(rotation)
    if confidence is not None:
        turning = through_blur(turning, np.nan_to_num(confidence), fps, config)
    share = np.full(3, config.flow_reads) if reads is None else np.asarray(reads)
    rates = body_from_camera(turning / share, uptilt)
    sure = np.ones(count) if confidence is None else np.clip(np.nan_to_num(confidence), 0, 1)
    speed = np.linalg.norm(rates, axis=1)
    reach = max(1, round(config.calm_s * fps / 2))
    readings: dict[int, Reading] = {}
    levelled: set[int] = set()
    for given, side in (
        (level_gravity, None),
        (gravity, 0.0),
        (turned_gravity, config.on_its_side),
    ):
        for seconds, vector, uncertainty in given:
            index = round(seconds * fps)
            if uncertainty > config.max_uncertainty or not 0 <= index < count:
                continue
            near = speed[max(0, index - reach) : index + reach + 1]
            hangs = max(0.0, 1.0 - float(near.mean()) / config.calm_rate)
            over = config.upside_down + (config.upside_down_calm - config.upside_down) * hangs
            seen = np.asarray(vector, dtype=np.float64)
            seen /= max(float(np.linalg.norm(seen)), 1e-9)
            unsure = max(uncertainty, config.least_uncertainty)
            if side is None:
                levelled.add(index)
            own = (side or 0.0) + config.unlevelled * (side is not None and index in levelled)
            meant = [(seen, own, unsure), (-seen, own, unsure)]
            if side is not None and abs(seen[2]) >= config.steep:
                straight = np.array([0.0, 0.0, math.copysign(1.0, seen[2])])
                meant.append((straight, own + config.straight_cost, config.straight_unsure))
            ways = readings[index].ways if index in readings else ()
            for up_camera, cost, spread in meant:
                body = body_from_camera(up_camera, uptilt)
                upset = over if body @ UP_BODY < 0 and up_camera[1] > 0 else 0.0
                ways = (*ways, Way(body, cost + upset, spread))
            skip = config.skip_cost + (config.skip_calm - config.skip_cost) * hangs
            readings[index] = Reading(index, ways, skip)
    for seconds, vector, uncertainty in ground:
        index = round(seconds * fps)
        if 0 <= index < count:
            body = body_from_camera(np.asarray(vector, dtype=np.float64), uptilt)
            way = Way(body, 0.0, uncertainty)
            alone = Reading(index, (), config.skip_ground)
            there = readings.get(index, alone)
            readings[index] = replace(there, ways=(*there.ways, way))
    ordered = [readings[index] for index in sorted(readings)]
    everywhere = np.arange(count)
    up = np.full((count, 3), np.nan)
    read = rates
    if scenes:
        rates = returned(rates, fps, Drift.of(rates, sure, fps, config), scenes, uptilt, config)
    if ordered:
        for _ in range(config.passes):
            world = _matrices(_orientations(rates, fps))
            drift = Drift.of(rates, sure, fps, config, read)
            settled = settle(world, drift, ordered, fps, config)
            at = np.array([one.index for one in settled])
            smooth = fused_up(world, drift, settled, at, config)
            anchors = [
                replace(one, up=there) if np.isfinite(there).all() else one
                for one, there in zip(settled, smooth, strict=True)
            ]
            rates = corrected(rates, fps, drift, anchors, config)
        if scenes:
            drift = Drift.of(rates, sure, fps, config, read)
            rates = returned(rates, fps, drift, scenes, uptilt, config)
        world = _matrices(_orientations(rates, fps))
        drift = Drift.of(rates, sure, fps, config, read)
        settled = settle(world, drift, ordered, fps, config)
        up = fused_up(world, drift, settled, everywhere, config)
    push = np.full(count, np.nan)
    if throttle is not None and len(throttle) == count and np.isfinite(throttle).any():
        hover = float(np.nanmedian(throttle))
        if hover > 0:
            push = throttle / hover
    return Track(fps, 0.0, rates, up, push, sure, "picture", uptilt)
