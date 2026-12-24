"""Orbits and figure 8s: long, steady turns with the nose kept on something.

An ordinary banked turn goes round too, so turning alone does not make an orbit. What
does is which way the quad slides. In a banked turn it flies the way its nose points and
leans into the turn. In an orbit the nose faces the middle and the quad slides round it,
so the props have to pull it towards where the nose points.

The lean shows this. Going round a circle, the props' level push has two jobs: pull the
quad to the middle, and hold its speed against the air. Work that back from how far it
leaned forwards and sideways and how fast it turned, and out comes the angle between its
nose and the way it was flying (`facing`): 0 flying nose first, 90 with the nose on the
middle. An orbit round a flagpole on 2026-12-08 read 66, a weave between poles on the
same flight 26.

A figure 8 is one circle and then another the other way.

A quad nosed down and spinning flies a circle too, only a tiny one: how hard the props
pulled inwards and how fast it turned say how wide it was (`Circle.radius`), and that
tells a quick orbit round something close from a spin at the ground.

What it circled is not seen, so a steady slide round an empty middle reads the same.
Without an accelerometer the quad is taken to have held its height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fpvedit.trickreader.track import NOSE_BODY, UP_BODY, Track

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CircleConfig:
    smooth_s: float = 0.5
    least_rate: float = 20.0  # deg/s: the nose goes round at least this fast ...
    most_rate: float = 300.0  # ... and at most this: faster is a spin
    bridge_s: float = 1.5  # slowing down for this long is still the same circle
    over: float = 0.0  # cosine from level: tipped past its side, it is flying a trick
    level_nose: float = 0.3  # a nose nearer the vertical than this has no heading
    orbit_deg: float = 270.0
    orbit_s: float = 2.5
    quick_deg: float = 230.0  # a quick one, round something close, may be shorter
    quick_s: float = 1.3
    least_radius: float = 1.2  # m: rounder than this it spun on the spot
    eight_deg: float = 200.0  # each half of a figure 8 turns at least this far
    eight_gap_s: float = 2.0
    facing: float = 45.0  # deg between the nose and the way it flies, at least
    least_lean: float = 12.0  # deg: nearer level it turns on the spot
    drag: float = 0.4  # 1/s: speed a quad loses to the air, per m/s (45 deg holds 25 m/s)


@dataclass(frozen=True)
class Circle:
    start: float  # s
    end: float
    degrees: float  # the nose's heading change; positive to the right
    facing: float  # deg between the nose and the way it flew; 90 is nose on the middle
    lean: float  # deg from level, on average
    radius: float = math.nan  # m, about how wide the circle was


def _heading(track: Track, config: CircleConfig) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per sample: how fast the nose turns about the vertical (deg/s, right positive), and
    how much of the push goes forwards and to the right (shares of it, level parts)."""
    up = np.nan_to_num(track.up)
    along = up @ NOSE_BODY
    flat = np.sqrt(np.clip(1.0 - along**2, 0.0, 1.0))
    reach = np.maximum(flat, config.level_nose)
    ahead = (NOSE_BODY - along[:, None] * up) / reach[:, None]
    right = np.cross(-up, ahead)
    moved = np.cross(np.radians(track.rates), NOSE_BODY)
    rate = np.degrees(np.einsum("ni,ni->n", moved, right)) / reach
    return np.where(flat > config.level_nose, rate, 0.0), ahead @ UP_BODY, right @ UP_BODY


def facing_angle(forward: float, inward: float, rate: float, drag: float) -> float:
    """Degrees between the nose and the way the quad flies round a circle, from how much
    it leaned ``forward`` and ``inward`` and its turning ``rate`` (deg/s)."""
    holding = math.atan2(drag, math.radians(rate))  # the share spent against the air
    return math.degrees(math.atan2(forward, inward) - holding)


def circles(track: Track, config: CircleConfig | None = None) -> list[Circle]:
    """Every steady turn of `CircleConfig.eight_deg` or more, whichever way it was flown."""
    config = config or CircleConfig()
    if len(track) == 0 or not np.isfinite(track.up).any():
        return []
    hz = track.rate_hz
    rate, forward, sideways = _heading(track, config)
    width = max(1, round(config.smooth_s * hz))
    smooth = np.convolve(rate, np.ones(width) / width, "same")[: len(rate)]
    upright = np.nan_to_num(track.upright, nan=-1.0)
    broken = (upright < config.over) | (np.abs(smooth) > config.most_rate)
    breaks = np.concatenate([[0], np.cumsum(broken)])
    found = []
    for way in (1.0, -1.0):
        going = np.flatnonzero((way * smooth > config.least_rate) & ~broken)
        if len(going) == 0:
            continue
        apart = np.diff(going) > config.bridge_s * hz
        apart |= np.diff(breaks[going]) > 0
        for piece in np.split(going, np.flatnonzero(apart) + 1):
            a, b = int(piece[0]), int(piece[-1]) + 1
            seconds = (b - a) / hz
            degrees = float(rate[a:b].sum() / hz)
            if way * degrees < config.eight_deg:
                continue
            pushed = track.push[a:b]
            if not np.isfinite(pushed).mean() > 0.5:  # holding its height
                pushed = 1.0 / np.maximum(upright[a:b], 0.3)
            pull = pushed * np.hypot(forward[a:b], sideways[a:b])
            turning = math.radians(abs(degrees) / seconds)
            radius = 9.80665 * float(np.nanmean(pull)) / turning**2
            ahead, inward = float(forward[a:b].mean()), float(way * sideways[a:b].mean())
            found.append(
                Circle(
                    track.seconds(a),
                    track.seconds(b),
                    degrees,
                    facing_angle(ahead, inward, abs(degrees) / seconds, config.drag),
                    float(np.degrees(np.arccos(np.clip(upright[a:b], -1.0, 1.0))).mean()),
                    radius,
                )
            )
    return sorted(found, key=lambda circle: circle.start)


def orbits(track: Track, config: CircleConfig | None = None) -> list[tuple[str, float, float]]:
    """(name, start s, end s) of every orbit and figure 8."""
    config = config or CircleConfig()
    faced = [
        c
        for c in circles(track, config)
        if c.facing >= config.facing and c.lean >= config.least_lean
    ]
    found = []
    k = 0
    while k < len(faced):
        first = faced[k]
        second = faced[k + 1] if k + 1 < len(faced) else None
        if (
            second is not None
            and first.degrees * second.degrees < 0
            and second.start - first.end <= config.eight_gap_s
        ):
            found.append(("figure 8", first.start, second.end))
            k += 2
            continue
        turned, seconds = abs(first.degrees), first.end - first.start
        long = turned >= config.orbit_deg and seconds >= config.orbit_s
        quick = turned >= config.quick_deg and config.quick_s <= seconds < config.orbit_s
        if (long or quick) and first.radius >= config.least_radius:
            found.append(("orbit", first.start, first.end))
        k += 1
    return found
