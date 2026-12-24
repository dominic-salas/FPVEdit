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
    GravityReading,
    SameScene,
    Track,
    TrackConfig,
    from_picture,
)

FloatArray = NDArray[np.float64]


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

    def track(self, config: TrackConfig | None = None) -> Track:
        track = from_picture(
            self.rotation,
            self.fps,
            confidence=self.confidence,
            gravity=self.gravity,
            turned_gravity=self.turned_gravity,
            scenes=self.scenes,
            throttle=self.throttle,
            uptilt=self.uptilt,
            config=config,
        )
        if self.climb is None or len(self.climb) == 0:
            return track
        times = track.start + np.arange(len(track)) / track.rate_hz
        frame = np.clip((times * self.fps).astype(int), 0, len(self.climb) - 1)
        return replace(track, climb=self.climb[frame])


@dataclass(frozen=True)
class ViewConfig:
    # The mount is found from the frames both saw at least this clearly while turning at
    # least this fast (deg/s), if there are this many.
    clear: float = 0.5
    turning: float = 80.0
    frames: int = 60
    most_apart: float = 70.0  # deg: two forward cameras never sit further apart than this
    mount_unsure: float = 4.0  # deg, added to the other camera's gravity readings


def mount(own: FloatArray, other: FloatArray) -> FloatArray:
    """The rotation that takes the ``other`` camera's turning to ``own``'s (rows match)."""
    u, _, vt = np.linalg.svd(own.T @ other)
    flip = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    return np.asarray(u @ flip @ vt, dtype=np.float64)


def together(own: View, other: View, shift: float, config: ViewConfig | None = None) -> View | None:
    """``own`` with what the ``other`` camera saw at the same moments (the other's time is
    ``own``'s + ``shift`` s); None when the two do not show one flight."""
    config = config or ViewConfig()
    count = len(own.rotation)
    if count == 0 or len(other.rotation) == 0:
        return None
    frames = (np.arange(count) / own.fps + shift) * other.fps
    seen = (frames >= 0) & (frames <= len(other.rotation) - 1)
    source = np.arange(len(other.rotation))

    def moved(values: FloatArray, outside: float) -> FloatArray:
        there = np.interp(frames, source, values)
        return np.asarray(np.where(seen, there, outside), dtype=np.float64)

    turned = np.nan_to_num(own.rotation)
    theirs = np.nan_to_num(other.rotation)
    theirs = np.stack([moved(theirs[:, k], 0.0) for k in range(3)], axis=1)
    sure = np.clip(np.nan_to_num(own.confidence), 0.0, 1.0)
    their_sure = moved(np.clip(np.nan_to_num(other.confidence), 0.0, 1.0), 0.0)
    clear = np.minimum(sure, their_sure) >= config.clear
    clear &= np.minimum(np.linalg.norm(turned, axis=1), np.linalg.norm(theirs, axis=1)) >= (
        config.turning
    )
    if clear.sum() < config.frames:
        return None
    onto = mount(turned[clear], theirs[clear])
    if math.degrees(math.acos(float(np.clip((np.trace(onto) - 1) / 2, -1, 1)))) > config.most_apart:
        return None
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

    def readings(given: Sequence[GravityReading]) -> list[GravityReading]:
        found: list[GravityReading] = []
        for seconds, up, unsure in given:
            x, y, z = (float(v) for v in onto @ np.asarray(up, dtype=np.float64))
            spread = math.hypot(unsure, config.mount_unsure)
            found.append((seconds - shift, (x, y, z), spread))
        return found

    def scene(one: SameScene) -> SameScene:
        x, y, z = (float(v) for v in onto @ np.asarray(one.turned))
        return replace(one, start=one.start - shift, end=one.end - shift, turned=(x, y, z))

    def shown(own_values: FloatArray | None, values: FloatArray | None) -> FloatArray | None:
        return moved(values, math.nan) if own_values is None and values is not None else own_values

    return replace(
        own,
        rotation=rotation,
        confidence=np.maximum(sure, their_sure),
        gravity=sorted([*own.gravity, *readings(other.gravity)], key=lambda one: one[0]),
        turned_gravity=sorted(
            [*own.turned_gravity, *readings(other.turned_gravity)], key=lambda one: one[0]
        ),
        throttle=shown(own.throttle, other.throttle),
        climb=shown(own.climb, other.climb),
        scenes=[*own.scenes, *map(scene, other.scenes)],
    )
