"""Perches: the quad sitting dead still on something in the middle of a flight.

A hovering quad is never still: the pilot and the air move it, and its props shake it. On
a perch the turning and the shaking stop together, after a touchdown soft enough not to be
a crash, and the flight goes on afterwards. Measured on a perch of 2026-12-08: it hovered
in at 2-6 deg/s and 0.03 g of shaking, touched down at under 2 g, and sat at 0.3 deg/s and
0.001 g.

The log cannot tell a perch on a wall from a landing in the grass with a new take-off.
Needs the accelerometer, so picture tracks have none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fpvedit.trickreader.track import Track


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


def perches(track: Track, config: PerchConfig | None = None) -> list[tuple[float, float]]:
    """(start s, end s) of every perch, its end where it had held long enough to count."""
    config = config or PerchConfig()
    if track.source != "gyro" or not np.isfinite(track.push).any():
        return []
    rate = np.linalg.norm(track.rates, axis=1)
    width = max(2, round(config.window_s * track.rate_hz))
    count = len(rate) // width
    turning = rate[: count * width].reshape(count, width).mean(axis=1)
    shaking = track.push[: count * width].reshape(count, width).std(axis=1)
    still = np.flatnonzero((turning < config.still_rate) & (shaking < config.still_shake))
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
        landing = track.push[max(0, a - before) : a]
        pushed = float((track.push[:a] >= config.push_g).sum()) / track.rate_hz
        if all(flew) and pushed >= config.pushed_s and landing.max() < config.crash_g:
            start = track.seconds(a)
            found.append((start, min(track.seconds(b), start + config.named_s)))
    return found
