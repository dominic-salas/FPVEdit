"""The quad's turns from an action camera's own gyro log, instead of from the picture.

An action camera that logs its gyro (RunCam Thumb 2, and others writing Gyroflow's
``.gcsv``) records how fast it turned about each of its axes hundreds of times a second.
The camera is fixed to the quad, so that is the quad's own turning: exact degrees, the
axis and the direction, through blur, darkness and flat yaw spins that the optical flow
(`motion.py`) misreads. A full flip reads 360 degrees, not the flow's 200-280.

The log has its own clock and its own axes, so two things are found before it is used:

- **Axes.** Each camera model's sensor sits its own way. Known models map by a table;
  any other is matched against the picture's turning (`motion.py`), axis by axis, and is
  used only when one signed ordering of the axes clearly fits best.
- **Offset.** The log starts about when the video does. The exact offset (and a slow
  drift of the two clocks) is found by sliding the gyro's turning along the picture's,
  20 s at a time, where the picture can be followed; without such stretches (a dark
  night flight) the camera model's usual offset is used.

The gyro then replaces the flow's turning rates frame by frame (each frame gets the mean
rate between it and the frame before, as the flow measures), and the app's other turn rules
(where a flip is, a tic-toc's rocking, a trippy spin, where a cut may fall) see both in the
scale they were tuned in (`highlights.RULES_SCALE`). The fast turns themselves are measured
whole from the true rates (`attitude.Attitude`, as gravity would),
so trick names come from the real angle (`tricks.name_measured`).

Gyroflow's GCSV format: https://docs.gyroflow.xyz/app/technical-details/gcsv-format
"""

from __future__ import annotations

import contextlib
import itertools
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import Attitude, AttitudeConfig, Turn, estimate_uptilt, fast_turns
from fpvedit.highlights import RULES_SCALE, true_share
from fpvedit.measure import Measurements
from fpvedit.motion import CONFIDENCE, PITCH, ROLL
from fpvedit.trickreader.track import Track, from_gyro

FloatArray = NDArray[np.float64]
Mapping3 = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]

GYRO_SUFFIX = ".gcsv"
HEADER_LIMIT = 64  # a GCSV header is a few lines; more without data is not a GCSV
LOG_LIMIT = 500_000_000  # bytes; an hour of a camera's 1 kHz log is well under this
CLIP_SHARE = 0.995  # a raw reading this close to the 16-bit limit is a clipped one

# Camera axes (x right, y down, z forward) as (log column, sign), by (id, orientation).
# Measured on two RunCam Thumb 2 flights: the picture's turning matched the gyro at
# 0.92-0.97 per axis with this mapping (2026-12-05).
KNOWN_AXES: dict[tuple[str, str], Mapping3] = {
    ("thumb2", "xZY"): ((2, -1), (0, 1), (1, -1)),
}
# The usual gyro-to-picture offset (s) by camera id, in this module's convention: frame
# k shows the turning logged between (k-1)/fps - offset and k/fps - offset.
KNOWN_OFFSETS: dict[str, float] = {"thumb2": 0.040}
# The accelerometer's camera axes against the gyro's. The Thumb 2 logs x and z the other
# way round: at rest it read as looking down in 7 of 8 logs though it is mounted looking
# up, and the gyro agreed better with them turned round (2026-12-23).
KNOWN_ACCEL_SIGNS: dict[str, tuple[float, float, float]] = {"thumb2": (-1.0, 1.0, -1.0)}


MOST_SKIPPED = 0.01  # a log with more damaged lines than this share is not trusted


class GyroLogError(ValueError):
    """The gyro log could not be read."""


@dataclass(frozen=True)
class GyroLog:
    """A camera's gyro log: rates in its own axes, as written."""

    path: Path
    camera: str  # the log's id, lower case ("thumb2")
    orientation: str
    times: FloatArray  # s from the start of the log
    rates: FloatArray  # (samples, 3) deg/s, the log's own axes
    clipped: int  # readings at the sensor's limit (the true rate was higher)
    skipped: int = 0  # damaged lines left out (a camera that lost power cuts the last one)
    # (samples, 3) accelerometer in g, the log's own axes; None when the log has none.
    accel: FloatArray | None = None

    @property
    def rate_hz(self) -> float:
        return (len(self.times) - 1) / max(1e-9, float(self.times[-1] - self.times[0]))

    def duration(self) -> float:
        return float(self.times[-1] - self.times[0])


@dataclass(frozen=True)
class GyroConfig:
    window_s: float = 20.0  # stretches the offset is found in
    search_s: tuple[float, float] = (-0.25, 0.35)  # offsets tried
    coarse_step_s: float = 0.005
    fine_step_s: float = 0.001
    min_confidence: float = 0.5  # flow frames trusted for matching
    min_frames: float = 0.3  # share of a window's frames the flow must follow
    min_match: float = 0.6  # mean per-axis correlation of a window to be used
    max_drift: float = 5e-4  # s/s; more than this is a bad fit, not a clock
    axes_min_match: float = 0.5  # an unknown camera's best axes must match this well ...
    axes_margin: float = 0.15  # ... and this much better than the next best
    # Measuring a fast turn whole: a fast turn (`attitude.fast_turns`) is widened while
    # it still turns `widen_rate` about its own axis, up to `widen_s` each side, so the
    # slow start and finish are counted too.
    widen_rate: float = 30.0
    widen_s: float = 0.8
    # Whole turns: within `whole_tol_deg` of a whole number of turns. Pilots finish a
    # flip by levelling out slowly, so a gyro flip reads 290-370.
    whole_tol_deg: float = 75.0


@dataclass(frozen=True)
class GyroSync:
    """How a gyro log lines up with a recording's frames."""

    axes: Mapping3
    offset: float  # s at the start of the recording
    drift: float  # s per s of recording
    match: float  # mean per-axis correlation with the picture's turning (NaN: not checked)
    windows: int  # stretches that agreed (0: the camera's usual offset was used)
    beyond: int = 0  # stretches that would fit best further out than any offset tried

    def offset_at(self, seconds: float) -> float:
        return self.offset + self.drift * seconds


def gyro_log_path(video: Path) -> Path | None:
    """The gyro log with the recording's name beside it (any case), if there is one."""
    wanted = f"{video.stem}{GYRO_SUFFIX}".lower()
    try:
        for entry in video.parent.iterdir():
            if entry.name.lower() == wanted and entry.is_file():
                return entry
    except OSError:
        return None
    return None


def read_gyro_log(path: Path) -> GyroLog:
    """Read a Gyroflow GCSV log (``t,gx,gy,gz[,...]`` with its scales in the header)."""
    try:
        if path.stat().st_size > LOG_LIMIT:
            raise GyroLogError(f"{path.name} is too big to be a recording's gyro log")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise GyroLogError(f"{path.name} could not be read ({exc})") from exc
    if not lines or "IMU LOG" not in lines[0].upper():
        raise GyroLogError(f"{path.name} is not a Gyroflow IMU log")
    header: dict[str, str] = {}
    columns: list[str] | None = None
    for number, line in enumerate(lines[1:HEADER_LIMIT], start=1):
        key, _, value = line.partition(",")
        if key.strip() == "t":
            columns = [c.strip() for c in line.split(",")]
            first = number + 1
            break
        header[key.strip().lower()] = value.strip()
    if columns is None or columns[:4] != ["t", "gx", "gy", "gz"]:
        raise GyroLogError(f"{path.name} has no t,gx,gy,gz columns")
    try:
        tscale = float(header.get("tscale", "0.001"))
        gscale = float(header["gscale"])
    except (KeyError, ValueError) as exc:
        raise GyroLogError(f"{path.name} has no usable gscale/tscale") from exc
    has_accel = columns[4:7] == ["ax", "ay", "az"] and "ascale" in header
    width = 7 if has_accel else 4
    rows: list[list[float]] = []
    skipped = 0
    for line in lines[first:]:
        if not line.strip():
            continue
        fields = line.split(",")[:width]
        try:
            row = [float(field) for field in fields]
        except ValueError:
            row = []
        if len(row) == width and all(math.isfinite(v) for v in row):
            rows.append(row)
        else:
            skipped += 1
    if len(rows) < 2 or skipped > MOST_SKIPPED * (len(rows) + skipped):
        raise GyroLogError(f"{path.name} holds no readings or is mostly damaged")
    data = np.asarray(rows, dtype=np.float64)
    times = data[:, 0] * tscale
    order = np.argsort(times, kind="stable")
    times, data = times[order], data[order]
    keep = np.concatenate([[True], np.diff(times) > 0])  # repeated stamps add nothing
    times, data = times[keep], data[keep]
    raw = data[:, 1:4]
    accel = None
    if has_accel:
        with contextlib.suppress(ValueError):
            accel = data[:, 4:7] * float(header["ascale"])
    if len(times) < 2:
        raise GyroLogError(f"{path.name} holds no readings")
    return GyroLog(
        path=path,
        camera=header.get("id", "").lower(),
        orientation=header.get("orientation", ""),
        times=times - times[0],
        rates=np.degrees(raw * gscale),
        clipped=int((np.abs(raw) >= CLIP_SHARE * 32767).sum()),
        skipped=skipped,
        accel=accel,
    )


def _camera_axes(rates: FloatArray, axes: Mapping3) -> FloatArray:
    return np.stack([sign * rates[..., column] for column, sign in axes], axis=-1)


class _Turning:
    """A log's turning, added up once and then read off for any frames and offsets."""

    def __init__(self, log: GyroLog) -> None:
        middle = 0.5 * (log.rates[1:] + log.rates[:-1])  # trapezoids
        turned = np.cumsum(middle * np.diff(log.times)[:, None], axis=0)
        self._times = log.times
        self._turned = np.vstack([np.zeros((1, 3)), turned])

    def rates(
        self, frames: range, fps: float, offsets: FloatArray | float, drift: float = 0.0
    ) -> tuple[FloatArray, NDArray[np.bool_]]:
        """Mean deg/s about the log's own axes over each of ``frames``, and whether the log
        covers it, for every one of ``offsets`` (its shape comes first in the results)."""
        times = (np.arange(frames.start, frames.stop + 1) - 1) / fps
        edges = times - (np.asarray(offsets, dtype=np.float64)[..., None] + drift * times)
        at = np.stack([np.interp(edges, self._times, column) for column in self._turned.T], -1)
        widths = np.maximum(np.diff(edges, axis=-1), 1e-9)
        covered = (edges[..., :-1] >= self._times[0]) & (edges[..., 1:] <= self._times[-1])
        return np.diff(at, axis=-2) / widths[..., None], covered


def frame_rates(
    log: GyroLog, axes: Mapping3, count: int, fps: float, offset: float, drift: float = 0.0
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Per frame (pitch, yaw, roll) deg/s in camera axes, and whether the log covers it.

    Frame k gets the mean rate the log shows between frames k-1 and k (row 0: from one
    frame before it), the log's time being the frame's time less the offset there.
    """
    rates, covered = _Turning(log).rates(range(count), fps, offset, drift)
    return _camera_axes(rates, axes), covered


def _alike(gyro: FloatArray, flow: FloatArray, trusted: NDArray[np.bool_]) -> FloatArray:
    """How alike (correlation) each axis of ``gyro`` (rows) and of ``flow`` (columns) turn
    over the ``trusted`` frames; NaN where either stands still or there are too few."""
    if trusted.sum() < 10:
        return np.full((3, 3), np.nan)
    a, b = gyro[trusted], flow[trusted]
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    spread_a, spread_b = a.std(axis=0), b.std(axis=0)
    spread_a[spread_a < 1e-6] = np.nan
    spread_b[spread_b < 1e-6] = np.nan
    return a.T @ b / len(a) / np.outer(spread_a, spread_b)


def _match(gyro: FloatArray, flow: FloatArray, trusted: NDArray[np.bool_]) -> float:
    """Mean per-axis correlation of two (frames, 3) rate series over ``trusted`` frames."""
    return float(np.mean(np.diag(_alike(gyro, flow, trusted))))


def _trusted_flow(measurements: Measurements, config: GyroConfig) -> NDArray[np.bool_]:
    motion = measurements.motion
    finite = np.isfinite(motion[:, PITCH : ROLL + 1]).all(axis=1)
    return finite & (np.nan_to_num(motion[:, CONFIDENCE]) >= config.min_confidence)


def find_axes(
    log: GyroLog, measurements: Measurements, config: GyroConfig | None = None
) -> Mapping3 | None:
    """The camera's axes in its log: from the table for a known camera, else the signed
    ordering whose turning best matches the picture's (None if none clearly does)."""
    config = config or GyroConfig()
    known = KNOWN_AXES.get((log.camera, log.orientation))
    if known is not None:
        return known
    flow = np.nan_to_num(measurements.motion[:, PITCH : ROLL + 1])
    trusted = _trusted_flow(measurements, config)
    fps, count = measurements.fps, len(measurements)
    offsets = np.arange(config.search_s[0], config.search_s[1] + 1e-9, 4 * config.coarse_step_s)
    turning = _Turning(log)
    alike = []  # per offset, how the log's columns turn like the picture's axes
    for offset in offsets:
        rates, covered = turning.rates(range(count), fps, float(offset))
        alike.append(_alike(rates, flow, trusted & covered))
    tables = np.stack(alike)
    scored: list[tuple[float, Mapping3]] = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            axes: Mapping3 = tuple(zip(order, signs, strict=True))  # type: ignore[assignment]
            matches = np.mean([s * tables[:, c, a] for a, (c, s) in enumerate(axes)], axis=0)
            told = matches[np.isfinite(matches)]
            scored.append((float(told.max()) if len(told) else -1.0, axes))
    scored.sort(key=lambda item: item[0], reverse=True)
    (top, axes), (second, _) = scored[0], scored[1]
    if top < config.axes_min_match or top - second < config.axes_margin:
        return None
    return axes


def sync(
    log: GyroLog, axes: Mapping3, measurements: Measurements, config: GyroConfig | None = None
) -> GyroSync:
    """Line the log up with the recording: the offset (and drift) where its turning best
    matches the picture's, window by window; the camera's usual offset if none can tell."""
    config = config or GyroConfig()
    fps, count = measurements.fps, len(measurements)
    flow = np.nan_to_num(measurements.motion[:, PITCH : ROLL + 1])
    trusted = _trusted_flow(measurements, config)
    coarse = np.arange(config.search_s[0], config.search_s[1] + 1e-9, config.coarse_step_s)
    around = np.arange(-config.coarse_step_s, config.coarse_step_s + 1e-9, config.fine_step_s)
    turning = _Turning(log)
    width = max(10, round(config.window_s * fps))
    found: list[tuple[float, float, float]] = []  # (middle s, offset, match)
    beyond = 0
    for start in range(0, max(1, count - width // 2), width):
        part = slice(start, min(count, start + width))
        if trusted[part].mean() < config.min_frames:
            continue

        def told(offsets: FloatArray, part: slice = part) -> FloatArray:
            rates, covered = turning.rates(range(part.start, part.stop), fps, offsets)
            gyro = _camera_axes(rates, axes)
            fits = [
                _match(g, flow[part], trusted[part] & c) for g, c in zip(gyro, covered, strict=True)
            ]
            return np.nan_to_num(np.array(fits, dtype=np.float64), nan=-1.0)

        scores = told(coarse)
        best = int(scores.argmax())
        if scores[best] < config.min_match:
            continue
        if best in (0, len(coarse) - 1):  # it still rises there: the true offset is further out
            beyond += 1
            continue
        fine = coarse[best] + around
        scores = told(fine)
        best = int(scores.argmax())
        middle = (part.start + (part.stop - part.start) / 2) / fps
        found.append((middle, float(fine[best]), float(scores[best])))
    if not found:
        usual = KNOWN_OFFSETS.get(log.camera, 0.0)
        return GyroSync(axes, usual, 0.0, math.nan, 0, beyond)
    middles = np.array([f[0] for f in found])
    offsets = np.array([f[1] for f in found])
    matches = np.array([f[2] for f in found])
    offset, drift = float(np.median(offsets)), 0.0
    if len(found) >= 3 and np.ptp(middles) >= 3 * config.window_s:
        slope, intercept = np.polyfit(middles, offsets, 1, w=matches)
        if abs(slope) <= config.max_drift:
            offset, drift = float(intercept), float(slope)
        else:
            offset = float(np.median(offsets))
    gyro, covered = frame_rates(log, axes, count, fps, offset, drift)
    match = _match(gyro, flow, trusted & covered)
    return GyroSync(axes, offset, drift, match, len(found), beyond)


def coverage(measurements: Measurements, log: GyroLog, sync_: GyroSync) -> NDArray[np.bool_]:
    """Per frame: whether the log covers it, once lined up (`with_gyro` uses it there)."""
    _, covered = frame_rates(
        log, sync_.axes, len(measurements), measurements.fps, sync_.offset, sync_.drift
    )
    return covered


def with_gyro(measurements: Measurements, log: GyroLog, sync_: GyroSync) -> Measurements:
    """``measurements`` with the turning rates read from the gyro wherever the log covers
    the frame, as the picture would read them (`true_share`). Speed, approach and how sure
    the picture's motion fit was stay the picture's: the gyro cannot see them."""
    rates, covered = frame_rates(
        log, sync_.axes, len(measurements), measurements.fps, sync_.offset, sync_.drift
    )
    motion = measurements.motion.copy()
    motion[covered, PITCH : ROLL + 1] = true_share(measurements) * rates[covered]
    return replace(measurements, motion=motion)


def _widened(
    rotation: FloatArray, spans: list[tuple[int, int]], fps: float, config: GyroConfig
) -> list[tuple[int, int]]:
    """Each fast turn widened over its slow start and finish, never into its neighbours."""
    reach = max(1, round(config.widen_s * fps))
    result: list[tuple[int, int]] = []
    for number, (start, end) in enumerate(spans):
        net = rotation[start:end].sum(axis=0)
        size = float(np.linalg.norm(net))
        if size <= 0:
            result.append((start, end))
            continue
        along = rotation @ (net / size)
        floor = max(result[-1][1] if result else 0, start - reach)
        ceiling = min(
            spans[number + 1][0] if number + 1 < len(spans) else len(rotation), end + reach
        )
        while start > floor and along[start - 1] > config.widen_rate:
            start -= 1
        while end < ceiling and along[end] > config.widen_rate:
            end += 1
        result.append((start, end))
    return result


def gyro_attitude(
    rotation: FloatArray,
    fps: float,
    config: GyroConfig | None = None,
    attitude_config: AttitudeConfig | None = None,
    *,
    covered: NDArray[np.bool_] | None = None,
) -> Attitude:
    """Every fast turn of gyro ``rotation`` (deg/s: pitch, yaw, roll, in `RULES_SCALE`),
    measured whole: the angle and axis are what the gyro turned through, so each is a
    checked turn.

    ``covered`` marks the frames the log covers (`coverage`); a turn reaching outside them
    was read from the picture, not the gyro, so it is left out here and named from the
    picture as on any clip."""
    config = config or GyroConfig()
    rotation = np.nan_to_num(rotation) / RULES_SCALE
    spans = _widened(rotation, fast_turns(rotation, fps, attitude_config), fps, config)
    turns = []
    for start, end in spans:
        if covered is not None and not covered[start:end].all():
            continue
        net = rotation[start:end].sum(axis=0) / fps
        degrees = float(np.linalg.norm(net))
        if degrees <= 0:
            continue
        whole = round(degrees / 360)
        if whole < 1 or abs(degrees - 360 * whole) > config.whole_tol_deg:
            whole = 0
        axis = (float(net[0] / degrees), float(net[1] / degrees), float(net[2] / degrees))
        turns.append(
            Turn(start / fps, end / fps, axis, degrees, degrees, checked=True, whole=whole)
        )
    uptilt = estimate_uptilt([t.axis for t in turns], attitude_config)
    return Attitude(uptilt, tuple(turns), source="gyro")


def track_of(log: GyroLog, sync_: GyroSync) -> Track:
    """The quad's attitude track from the log (`trickreader.track`), on the recording's
    clock: the gyro in camera axes, and the accelerometer (put in the same axes) for
    gravity and the push."""
    rates = _camera_axes(log.rates, sync_.axes)
    accel = None if log.accel is None else _camera_axes(log.accel, sync_.axes)
    # Frame time t shows the log at t - offset(t) (`frame_rates`), so the log's time l is
    # the recording's l + offset, the drift taken at that moment.
    recording = (log.times + sync_.offset) / (1.0 - sync_.drift)
    signs = KNOWN_ACCEL_SIGNS.get(log.camera)
    return from_gyro(recording, rates, accel, accel_signs=signs)
