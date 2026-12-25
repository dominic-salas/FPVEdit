"""Perches: the quad sitting dead still on something in the middle of a flight.

A hovering quad is never still: the pilot and the air move it, and its props shake it. On
a perch the turning and the shaking stop together, after a touchdown soft enough not to be
a crash, and the flight goes on afterwards. Measured on a perch of 2026-12-08: it hovered
in at 2-6 deg/s and 0.03 g of shaking, touched down at under 2 g, and sat at 0.3 deg/s and
0.001 g.

Without a log the picture shows it: on a perch nothing in view turns or slides past, where a
hovering quad still drifts a little. A picture with no shaking to go by has to be still for
longer at a time.

Neither can tell a perch on a wall from a landing in the grass with a new take-off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fpvedit.trickreader.track import Track

BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class PerchConfig:
    window_s: float = 0.2  # turning and shaking are judged over this long
    still_rate: float = 1.5  # deg/s: turning less than this is dead still ...
    still_shake: float = 0.01  # g: ... with the push varying less than this
    least_s: float = 1.0  # dead still for this long, all told
    bridge_s: float = 1.5  # shuffling this short between still stretches is one perch
    touchdown_s: float = 2.5  # the touchdown is within this long before
    crash_g: float = 3.5  # a harder touchdown is a crash
    around_s: float = 5.0  # it flew within this long before and after ...
    flying_rate: float = 60.0  # ... turning at least this fast
    # Carried to the take-off spot, the quad turns too, but only its props push this hard.
    push_g: float = 1.8
    pushed_s: float = 1.0  # ... for this long in all, before it can have perched
    named_s: float = 1.5  # a perch is landed once it has held this long
    # In the picture: averaged over this long, it turns (deg/s) and things slide by (radians/s)
    # less than this, in frames that were read well; and it had flown for so long before,
    # turning at ``flying_rate``.
    seen_window_s: float = 0.5
    seen_rate: float = 1.5
    seen_slide: float = 0.05
    seen_sure: float = 0.5
    seen_flying_s: float = 3.0


def perches(track: Track, config: PerchConfig | None = None) -> list[tuple[float, float]]:
    """(start s, end s) of every perch, its end where it had held long enough to count."""
    config = config or PerchConfig()
    felt = track.source == "gyro" and bool(np.isfinite(track.push).any())
    rate = np.linalg.norm(track.rates, axis=1)
    window_s = config.window_s if felt else config.seen_window_s
    width = max(2, round(window_s * track.rate_hz))
    count = len(rate) // width
    still = np.flatnonzero((_felt_still if felt else _seen_still)(track, count, width, config))
    if len(still) == 0:
        return []
    step = width / track.rate_hz
    breaks = np.flatnonzero(np.diff(still) * step > config.bridge_s + step) + 1
    around = round(config.around_s * track.rate_hz)
    before = round(config.touchdown_s * track.rate_hz)
    found = []
    for group in np.split(still, breaks):
        if len(group) * step < config.least_s:
            continue
        a, b = int(group[0]) * width, (int(group[-1]) + 1) * width
        lead, tail = rate[max(0, a - around) : a], rate[b : b + around]
        flew = [len(part) > 0 and part.max() >= config.flying_rate for part in (lead, tail)]
        if felt:
            landing = track.push[max(0, a - before) : a]
            pushed = float((track.push[:a] >= config.push_g).sum()) / track.rate_hz
            landed = pushed >= config.pushed_s and float(landing.max()) < config.crash_g
        else:
            flying = float((rate[:a] >= config.flying_rate).sum()) / track.rate_hz
            landed = flying >= config.seen_flying_s
        if all(flew) and landed:
            start = track.seconds(a)
            found.append((start, min(track.seconds(b), start + config.named_s)))
    return found


def _felt_still(track: Track, count: int, width: int, config: PerchConfig) -> BoolArray:
    rate = np.linalg.norm(track.rates[: count * width], axis=1)
    turning = rate.reshape(count, width).mean(axis=1)
    shaking = track.push[: count * width].reshape(count, width).std(axis=1)
    return np.asarray((turning < config.still_rate) & (shaking < config.still_shake))


def _seen_still(track: Track, count: int, width: int, config: PerchConfig) -> BoolArray:
    if track.way is None:
        return np.zeros(count, dtype=bool)
    turning, sliding = (
        np.linalg.norm(moved[: count * width].reshape(count, width, 3).mean(axis=1), axis=1)
        for moved in (track.rates, track.way)
    )
    sure = track.sure[: count * width].reshape(count, width).mean(axis=1)
    still = (turning < config.seen_rate) & (sliding < config.seen_slide)
    return np.asarray(still & (sure >= config.seen_sure))
