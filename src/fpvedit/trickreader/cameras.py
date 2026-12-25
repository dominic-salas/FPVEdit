"""One flight filmed by two cameras: what both saw of it, read together.

The goggles' recording and an action camera's lose different frames to blur and mistake
different pictures for upright ones, and only the goggles' shows the throttle and the
altitude. So where a flight has both, and no gyro log, the turning is taken from whichever
saw it more clearly at each moment, and the gravity readings of both settle which way was up.

How one camera sits against the other comes from the turning both saw.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from fpvedit.trickreader.track import (
    FLOW_READS,
    TILT_UNSURE,
    GravityReading,
    SameScene,
    Track,
    TrackConfig,
    body_from_camera,
    from_picture,
    likely_uptilt,
)

FloatArray = NDArray[np.float64]

GUESS_DEG = 50.0  # up is a guess where it is this sure
CLEAR = 0.5  # frames this sure tell how the camera sits on the quad


@dataclass(frozen=True)
class View:
    """What one camera's picture told of a flight, in that camera's axes."""

    rotation: FloatArray  # deg/s per frame: pitch, yaw, roll
    fps: float
    confidence: FloatArray  # 0-1 per frame
    gravity: Sequence[GravityReading] = ()
    turned_gravity: Sequence[GravityReading] = ()  # from the picture turned a quarter
    throttle: FloatArray | None = None  # percent per frame; NaN unread
    uptilt: float = 0.0
    climb: FloatArray | None = None  # m/s upwards per frame, from the altitude on screen
    scenes: Sequence[SameScene] = ()  # the same view before and after a turn (`comeback`)
    # What ``rotation`` reads of a true pitch, yaw and roll: it depends on the lens (`lens`).
    reads: tuple[float, float, float] = (FLOW_READS, FLOW_READS, FLOW_READS)
    level_gravity: Sequence[GravityReading] = ()  # from the picture drawn upright by `guesses`
    ground: Sequence[GravityReading] = ()  # from the surface flown past (`off_the_ground`)

    @property
    def turning(self) -> FloatArray:
        """The true turning per frame, deg/s, as far as it was read."""
        return np.asarray(np.nan_to_num(self.rotation) / self.reads, dtype=np.float64)

    def track(self, config: TrackConfig | None = None) -> Track:
        track = from_picture(
            self.turning,
            self.fps,
            confidence=self.confidence,
            gravity=self.gravity,
            turned_gravity=self.turned_gravity,
            level_gravity=self.level_gravity,
            ground=self.ground,
            scenes=self.scenes,
            throttle=self.throttle,
            uptilt=self.uptilt,
            reads=(1.0, 1.0, 1.0),
            config=config,
        )
        if self.climb is None or len(self.climb) == 0:
            return track
        times = track.start + np.arange(len(track)) / track.rate_hz
        frame = np.clip((times * self.fps).astype(int), 0, len(self.climb) - 1)
        return replace(track, climb=self.climb[frame])

    def guesses(self, times: Sequence[float]) -> list[tuple[float, tuple[float, float, float]]]:
        """About which way was up (camera axes) at those of ``times`` where that is known at
        all: good enough to draw the picture upright, for `level_gravity`."""
        track = self.track(TrackConfig(known_deg=GUESS_DEG))
        up = body_from_camera(track.up, -self.uptilt)
        found = []
        for t in times:
            index = track.index(t)
            if 0 <= index < len(up) and np.isfinite(up[index]).all():
                x, y, z = (float(v) for v in up[index])
                found.append((t, (x, y, z)))
        return found


@dataclass(frozen=True)
class ViewConfig:
    # The mount is found from the frames both saw at least this clearly while turning at
    # least this fast (deg/s), if there are this many.
    clear: float = 0.5
    turning: float = 80.0
    frames: int = 60
    most_apart: float = 70.0  # deg: two forward cameras never sit further apart than this
    mount_unsure: float = 4.0  # deg, added to the other camera's gravity readings
    # Two cameras' clocks may run apart: one pair drifted 0.2 s in 200. How far is found in
    # windows this long (s), shifted up to so much (s) in such steps, where the two turn
    # alike enough; from enough windows a straight line through the flight.
    window_s: float = 8.0
    most_shift: float = 0.3
    shift_step: float = 0.01
    smooth_s: float = 0.05
    alike: float = 0.6
    windows: int = 5
    most_drift: float = 0.003  # s per s


def tilt_of(turning: FloatArray, confidence: FloatArray, fps: float) -> tuple[float, bool]:
    """How far (deg) a camera is tilted up on the quad, from its ``turning`` (deg/s, camera
    axes) in the frames that read it well, and whether they were enough to tell."""
    sure = np.nan_to_num(confidence) >= CLEAR
    tilt, unsure = likely_uptilt(turning * sure[:, None], fps)
    return tilt, unsure < TILT_UNSURE


def mount(own: FloatArray, other: FloatArray) -> FloatArray:
    """The rotation that takes the ``other`` camera's turning to ``own``'s (rows match)."""
    u, _, vt = np.linalg.svd(own.T @ other)
    flip = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    return np.asarray(u @ flip @ vt, dtype=np.float64)


def _at(values: FloatArray, frames: FloatArray, outside: float) -> FloatArray:
    """``values`` (per frame) read at the fractional ``frames``."""
    there = np.interp(frames, np.arange(len(values)), values)
    seen = (frames >= 0) & (frames <= len(values) - 1)
    return np.asarray(np.where(seen, there, outside), dtype=np.float64)


def _rows_at(values: FloatArray, frames: FloatArray) -> FloatArray:
    return np.stack([_at(values[:, k], frames, 0.0) for k in range(values.shape[1])], axis=1)


def _smoothed(turned: FloatArray, sure: FloatArray, width: int) -> FloatArray:
    """``turned`` averaged over about ``width`` frames, the sure ones counting more: a lost
    frame here and there must not decide which moments look alike."""
    shape = np.hanning(2 * width + 1)[1:-1]
    weight = sure + 1e-3
    total = np.convolve(weight, shape, "same")
    parts = [np.convolve(turned[:, k] * weight, shape, "same") / total for k in range(3)]
    return np.stack(parts, axis=1)


def clock_drift(
    turned: FloatArray, theirs: FloatArray, seconds: FloatArray, fps: float, config: ViewConfig
) -> tuple[float, float]:
    """How much later than ``seconds`` the other camera's ``theirs`` (per frame at ``fps``)
    shows what ``turned`` shows: (at time 0, more per second of ``turned``'s own time)."""
    rate = (len(turned) - 1) / max(float(seconds[-1] - seconds[0]), 1e-9)
    shifts = np.arange(-config.most_shift, config.most_shift + 1e-9, config.shift_step)
    width = max(2, round(config.window_s * rate))
    starts = np.arange(0, max(1, len(turned) - width + 1), width // 2)

    def summed(values: FloatArray) -> FloatArray:
        total = np.concatenate([[0.0], np.cumsum(values)])
        return np.asarray(total[np.minimum(starts + width, len(values))] - total[starts])

    size = summed(np.sum(turned**2, axis=1))
    alike = []
    for shift in shifts:
        moved = _rows_at(theirs, (seconds + shift) * fps)
        other = summed(np.sum(moved**2, axis=1))
        alike.append(summed(np.sum(turned * moved, axis=1)) / np.sqrt(size * other + 1e-9))
    table = np.stack(alike)  # (shift, window)
    best = np.argmax(table, axis=0)
    busy = size >= config.turning**2 * rate  # a second of turning at least
    good = np.flatnonzero(
        busy & (table.max(axis=0) >= config.alike) & (best > 0) & (best < len(shifts) - 1)
    )
    if len(good) < config.windows:
        return 0.0, 0.0
    own = np.arange(len(turned)) / rate
    at = own[starts[good]] + config.window_s / 2
    late = shifts[best[good]]
    i, j = np.triu_indices(len(good), k=1)
    far = at[j] - at[i] >= 2 * config.window_s
    slope = float(np.median((late[j] - late[i])[far] / (at[j] - at[i])[far])) if far.any() else 0.0
    if abs(slope) > config.most_drift:
        slope = 0.0
    return float(np.median(late - slope * at)), slope


def together(own: View, other: View, shift: float, config: ViewConfig | None = None) -> View | None:
    """``own`` with what the ``other`` camera saw at the same moments (the other's time is
    ``own``'s + ``shift`` s); None when the two do not show one flight."""
    config = config or ViewConfig()
    count = len(own.rotation)
    if count == 0 or len(other.rotation) == 0:
        return None
    seconds = np.arange(count) / own.fps
    late, drift = shift, 0.0  # the other's time is own * (1 + drift) + late

    def moved(values: FloatArray, outside: float) -> FloatArray:
        return _at(values, (seconds * (1.0 + drift) + late) * other.fps, outside)

    turned = own.turning
    sure = np.clip(np.nan_to_num(own.confidence), 0.0, 1.0)
    for last in (False, True):
        theirs = _rows_at(other.turning, (seconds * (1.0 + drift) + late) * other.fps)
        their_sure = moved(np.clip(np.nan_to_num(other.confidence), 0.0, 1.0), 0.0)
        clear = np.minimum(sure, their_sure) >= config.clear
        clear &= np.minimum(np.linalg.norm(turned, axis=1), np.linalg.norm(theirs, axis=1)) >= (
            config.turning
        )
        if clear.sum() < config.frames:
            return None
        onto = mount(turned[clear], theirs[clear])
        apart = math.acos(float(np.clip((np.trace(onto) - 1) / 2, -1, 1)))
        if math.degrees(apart) > config.most_apart:
            return None
        if not last:
            both = (
                _smoothed(turned, sure, max(1, round(config.smooth_s * own.fps))),
                _smoothed(
                    other.turning @ onto.T,
                    np.clip(np.nan_to_num(other.confidence), 0.0, 1.0),
                    max(1, round(config.smooth_s * other.fps)),
                ),
            )
            more, drift = clock_drift(*both, seconds + shift, other.fps, config)
            late = shift + more
    theirs = theirs @ onto.T
    weight, their_weight = (sure + 1e-3) ** 2, (their_sure + 1e-3) ** 2
    # A blurred frame reads short, seldom long, so of two unsure ones the longer counts.
    blurred = np.maximum(sure, their_sure) < config.clear
    weight[blurred] *= np.sum(turned[blurred] ** 2, axis=1)
    their_weight[blurred] *= np.sum(theirs[blurred] ** 2, axis=1)
    total = weight + their_weight
    rotation = np.where(
        (total > 1e-6)[:, None],
        (turned * weight[:, None] + theirs * their_weight[:, None])
        / np.maximum(total, 1e-6)[:, None],
        turned,
    )

    def back(when: float) -> float:
        return (when - late) / (1.0 + drift)

    def readings(given: Sequence[GravityReading]) -> list[GravityReading]:
        found: list[GravityReading] = []
        for when, up, unsure in given:
            x, y, z = (float(v) for v in onto @ np.asarray(up, dtype=np.float64))
            spread = math.hypot(unsure, config.mount_unsure)
            found.append((back(when), (x, y, z), spread))
        return found

    def scene(one: SameScene) -> SameScene:
        x, y, z = (float(v) for v in onto @ np.asarray(one.turned))
        return replace(one, start=back(one.start), end=back(one.end), turned=(x, y, z))

    def shown(own_values: FloatArray | None, values: FloatArray | None) -> FloatArray | None:
        return moved(values, math.nan) if own_values is None and values is not None else own_values

    return replace(
        own,
        rotation=rotation,
        reads=(1.0, 1.0, 1.0),
        uptilt=tilt_of(rotation, np.maximum(sure, their_sure), own.fps)[0],
        confidence=np.maximum(sure, their_sure),
        gravity=sorted([*own.gravity, *readings(other.gravity)], key=lambda one: one[0]),
        turned_gravity=sorted(
            [*own.turned_gravity, *readings(other.turned_gravity)], key=lambda one: one[0]
        ),
        throttle=shown(own.throttle, other.throttle),
        climb=shown(own.climb, other.climb),
        level_gravity=sorted(
            [*own.level_gravity, *readings(other.level_gravity)], key=lambda one: one[0]
        ),
        ground=sorted([*own.ground, *readings(other.ground)], key=lambda one: one[0]),
        scenes=[*own.scenes, *map(scene, other.scenes)],
    )
