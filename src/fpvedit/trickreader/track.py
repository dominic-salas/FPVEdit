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

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

UP_BODY = np.array([0.0, -1.0, 0.0])  # the quad's own up (y points down)
NOSE_BODY = np.array([0.0, 0.0, 1.0])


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
    # close (s), where the frames about it turned at least this fast (deg/s, flow scale).
    blur_confidence: float = 0.3
    blur_reach_s: float = 0.08
    blur_rate: float = 120.0
    blur_share: float = 80.0  # percentile of the neighbours' turning about the axis
    # Gravity read from the picture steers the push's: each reading counts as much as this
    # many seconds of push. The lens sits a few degrees off the camera's own sensors, so the
    # readings' usual lean against the push's up is taken out first, given this many.
    reading_s: float = 20.0
    reading_least: int = 5
    # Height from the push: what it lifts beyond gravity, summed twice. Each sum drifts, so
    # each is kept about zero over this long (s, Gaussian sigma).
    climb_sigma_s: float = 4.0
    steady_g: float = 0.4  # pushes this near 1 g settle the accelerometer's signs
    # A gyro's offset is the mean rate over still stretches: under `still_rate` deg/s for
    # at least `still_s`.
    still_rate: float = 4.0
    still_s: float = 1.0
    uptilt_prior: float = 20.0  # deg, when the turning cannot tell the camera's tilt
    # Picture tracks: a gravity reading is carried this far (s) by the flow's rates, and
    # only readings this sure (deg) are used.
    carry_s: float = 1.5
    max_uncertainty: float = 10.0
    # What the flow reads of a true turn above 100 deg/s, its blurred frames filled in:
    # measured against the gyro on 11 recordings (2026-12-23).
    flow_reads: float = 0.8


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

    def index(self, seconds: float) -> int:
        return round((seconds - self.start) * self.rate_hz)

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


def _steered(
    world: FloatArray,
    weights: FloatArray,
    mean_up: FloatArray,
    matrices: FloatArray,
    readings: Sequence[tuple[int, FloatArray]],
    config: TrackConfig,
) -> FloatArray:
    """``mean_up`` averaged again with the picture's ``readings`` (sample, unit up in body
    axes) beside the push."""
    if len(readings) < config.reading_least:
        return mean_up
    leans = []
    for index, seen in readings:
        felt = matrices[index].T @ mean_up[index]
        leans.append(math.atan2(seen[2], -seen[1]) - math.atan2(felt[2], -felt[1]))
    lean = float(np.median(np.angle(np.exp(1j * np.asarray(leans)))))
    c, s = math.cos(lean), math.sin(lean)
    values, trust = world * weights[:, None], weights.copy()
    for index, seen in readings:
        # Turned about the pitch axis, back to the sensors' own up.
        level = np.array([seen[0], seen[1] * c - seen[2] * s, seen[2] * c + seen[1] * s])
        weight = config.reading_s * config.rate_hz
        values[index] += weight * (matrices[index] @ level)
        trust[index] += weight
    return _gaussian(values / trust[:, None], trust, config.up_sigma_s * config.rate_hz)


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


def uptilt_from_turns(rates: FloatArray, rate_hz: float) -> float | None:
    """The camera's up-tilt (deg) from its turning (camera axes, deg/s): rolls turn about
    the quad's nose and yaw spins about its up axis, 90 degrees apart about the camera's x
    axis, so folding each fast sample's axis angle by 90 degrees (a four-fold circular
    mean, weighted by rate) puts both at the tilt. None without enough rolls and spins."""
    size = np.linalg.norm(rates, axis=1)
    fast = (size > 150.0) & (np.abs(rates[:, 0]) < 0.35 * size)
    if fast.sum() < 0.5 * rate_hz:  # half a second of fast rolls and spins
        return None
    angles = np.arctan2(rates[fast, 1], rates[fast, 2])
    mean = complex(np.sum(size[fast] * np.exp(4j * angles)) / np.sum(size[fast]))
    if abs(mean) < 0.35:
        return None
    tilt = math.degrees(math.atan2(mean.imag, mean.real) / 4) % 90
    # The fold leaves a quarter turn open: cameras sit between 20 degrees down and 70 up.
    return tilt - 90 if tilt > 70 else tilt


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
    gravity: Sequence[tuple[float, tuple[float, float, float], float]] = (),
    config: TrackConfig | None = None,
) -> Track:
    """The track of a gyro log: ``times`` (s on the recording's clock), ``gyro`` (n, 3)
    deg/s and ``accel`` (n, 3) in the camera's axes (x right, y down, z forward; pitch,
    yaw, roll for the rates). ``uptilt`` (deg) is found from the turning when not given,
    and ``accel_signs`` (its axes against the gyro's) from which fit the gyro best.
    ``gravity`` readings from the picture (as `from_picture` takes them) correct "up"."""
    config = config or TrackConfig()
    rate = config.rate_hz
    columns = [gyro] if accel is None else [gyro, oriented_push(accel)]
    first, values = resample(times, np.hstack(columns), rate)
    cam_rates = values[:, :3]
    cam_rates = cam_rates - still_offset(cam_rates, rate, config)
    cam_push = values[:, 3:6] if accel is not None else None
    if uptilt is None:
        found = uptilt_from_turns(cam_rates, rate)
        uptilt = config.uptilt_prior if found is None else found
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
    readings = []
    for seconds, vector, uncertainty in gravity:
        index = round((seconds - start - first) * rate)
        if uncertainty <= config.max_uncertainty and 0 <= index < count:
            seen = body_from_camera(np.asarray(vector, dtype=np.float64), uptilt)
            readings.append((index, seen / max(float(np.linalg.norm(seen)), 1e-9)))
    mean_up = _steered(world, weights, mean_up, matrices, readings, config)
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


def carry_up(
    rates: FloatArray, rate_hz: float, index: int, up: FloatArray, reach: int
) -> tuple[FloatArray, FloatArray]:
    """``up`` (body axes) at sample ``index`` carried forward and back ``reach`` samples by
    the body ``rates``: (indices, (k, 3) up vectors)."""
    low, high = max(0, index - reach), min(len(rates), index + reach + 1)
    piece = _matrices(_orientations(rates[low:high], rate_hz))
    anchor = piece[index - low]
    world = anchor @ up
    carried = np.einsum("nji,j->ni", piece, world)
    return np.arange(low, high).astype(np.float64), carried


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


def from_picture(
    rotation: FloatArray,
    fps: float,
    *,
    confidence: FloatArray | None = None,
    gravity: Sequence[tuple[float, tuple[float, float, float], float]] = (),
    throttle: FloatArray | None = None,
    uptilt: float = 0.0,
    config: TrackConfig | None = None,
) -> Track:
    """The track of a recording without a gyro log: the flow's per-frame ``rotation``
    (deg/s, camera pitch, yaw, roll, in the flow's own scale), ``gravity`` readings
    (seconds, unit up in camera axes, uncertainty deg), and the OSD's ``throttle`` per
    frame (percent; NaN unread). Samples are the frames."""
    config = config or TrackConfig()
    count = len(rotation)
    turning = np.nan_to_num(rotation)
    if confidence is not None:
        turning = through_blur(turning, np.nan_to_num(confidence), fps, config)
    rates = body_from_camera(turning / config.flow_reads, uptilt)
    up = np.full((count, 3), np.nan)
    best = np.full(count, np.inf)  # distance to the reading each sample took up from
    reach = max(1, int(config.carry_s * fps))
    for seconds, vector, uncertainty in gravity:
        if uncertainty > config.max_uncertainty:
            continue
        index = round(seconds * fps)
        if not 0 <= index < count:
            continue
        body = body_from_camera(np.asarray(vector, dtype=np.float64), uptilt)
        body /= max(float(np.linalg.norm(body)), 1e-9)
        indices, carried = carry_up(rates, fps, index, body, reach)
        distance = np.abs(indices - index)
        rows = indices.astype(np.int64)
        closer = distance < best[rows]
        up[rows[closer]] = carried[closer]
        best[rows[closer]] = distance[closer]
    push = np.full(count, np.nan)
    if throttle is not None and len(throttle) == count and np.isfinite(throttle).any():
        hover = float(np.nanmedian(throttle))
        if hover > 0:
            push = throttle / hover
    sure = np.ones(count) if confidence is None else np.clip(np.nan_to_num(confidence), 0, 1)
    return Track(fps, 0.0, rates, up, push, sure, "picture", uptilt)
