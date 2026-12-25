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

In a trippy spin (a reverse orbit) the quad leans back instead: the camera looks at the sky
all the way round, and the props pull it towards its tail. A flip sweeps past the sky, a
level quad's tilted camera looks up only as far as its tilt; this one stays above that for
a whole turn and more.

A quad nosed down and spinning flies a circle too, only a tiny one: how hard the props
pulled inwards and how fast it turned say how wide it was (`Circle.radius`), and that
tells an orbit round something close from a spin at the ground.

Where the picture was measured it settles the matter (`Track.held`): what an orbit goes
round stays in the middle of the picture while everything behind it swings past, and in a
spin on the spot the middle swings past with the rest. On two orbits of the Tricktionary
the middle moved less than a fifth of what the turning alone would have moved it, on its
spins and dives about half (the flow reads short). A quick orbit is often flown into and
out of with the nose elsewhere: then one second of it is enough, if what the camera sees
also grew fast, as something near does when the quad swings round it. Without the picture,
a steady slide round an empty middle reads the same as an orbit, and without an
accelerometer the quad is taken to have held its height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fpvedit.trickreader.track import NOSE_BODY, UP_BODY, Track, body_from_camera

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CircleConfig:
    smooth_s: float = 0.5
    least_rate: float = 20.0  # deg/s: the nose goes round at least this fast ...
    most_rate: float = 300.0  # ... and at most this: faster is a spin
    # ... or this, if it goes round and round so far (deg) with what it circles in the middle of
    # the picture: one pilot flew round a tree seven times at 300.
    most_seen: float = 420.0
    seen_deg: float = 1080.0
    bridge_s: float = 1.5  # slowing down for this long is still the same circle
    over: float = -0.35  # cosine from level: tipped well past its side, it flies a trick
    over_seen: float = -0.7  # ... unless the picture shows it kept looking at one thing
    level_nose: float = 0.3  # a nose nearer the vertical than this has no heading
    orbit_deg: float = 270.0
    orbit_s: float = 2.5
    least_radius: float = 1.2  # m: rounder than this it spun on the spot
    eight_deg: float = 200.0  # each half of a figure 8 turns at least this far
    eight_gap_s: float = 2.0
    facing: float = 45.0  # deg between the nose and the way it flies, at least
    least_lean: float = 12.0  # deg: nearer level it turns on the spot
    falls: float = 1.5  # m/s: coming down faster it is a dive
    held: float = 0.9  # of the middle's swing taken out: it circled what it looked at
    held_deg: float = 250.0  # ... and then this far round is an orbit, however quick
    # A quick orbit: for ``watched_s`` of it, over ``watched_deg``, the middle was held and
    # what the camera sees grew this fast (1/s). A pilot's three grew 3.0-3.2; of 150 other
    # turns on the same flights none grew faster than 2.7.
    watched_s: float = 1.0
    watched_deg: float = 150.0
    near: float = 2.5
    watched_middle: float = 0.7  # ... with the middle held like this through it
    # ... if it was held this much all the way round, or went on this long (s).
    watched_held: float = 0.6
    watched_long_s: float = 4.0
    # Seen to fly this far off its nose (deg) all the way round, it circled what it faced: if
    # it went somewhere (this share of its way; drifting while spinning goes nowhere), what it
    # faced stayed in the middle at least a little, and it did not go down by this share. An
    # orbit round a flagpole flew 39 deg off, held 0.45 of the middle and went level; what the
    # same pilot called no trick was 31 off, held 0.6 and went down 0.2.
    slides: tuple[float, float] = (35.0, 125.0)
    slid_share: float = 0.5
    slid_held: float = 0.6
    slid_down: float = 0.15
    # What stands in the middle may be too thin to hold the picture there: a pilot's orbit
    # round a lamp post held 0.33 of it, one round a small tree 0.19. Going round nearly
    # twice, it is an orbit if the lean says that the nose was on the middle (deg) and the
    # picture that it did not fly the way it faced (deg). Of 34 other long circles none did
    # both: the nearest went 549 deg round, half of it on something.
    twice_deg: float = 600.0
    twice_facing: tuple[float, float] = (75.0, 135.0)
    twice_slid: float = 25.0
    most_look: float = 15.0  # deg above the horizon: looking up is a reverse orbit
    # A trippy spin: the camera looks up at least this far (deg) at every moment, and the
    # nose stands this far up on average, for this many degrees and seconds round. A pilot's
    # five had the camera 38-46 up for 2-6.5 s and never under 14.
    sky_look: float = 10.0
    sky_nose: float = 8.0
    sky_deg: float = 330.0
    sky_s: float = 1.8
    sky_rate: float = 40.0  # deg/s: going round at least this fast ...
    sky_bridge_s: float = 0.4  # ... or slower, or nose down, for no longer than this
    # A yaw spin turns on the spot. One this slow (deg/s) that is only a part of a circle this
    # wide (m) is the quad flying round: a pilot's slow spins were 1.4-4.2 m wide, and the
    # turn they called no trick was 9.3.
    spin_rate: float = 200.0
    spin_radius: float = 6.0
    spin_part: float = 1.5  # the circle goes at least this many times as far round
    drag: float = 0.4  # 1/s: speed a quad loses to the air, per m/s (45 deg holds 25 m/s)


@dataclass(frozen=True)
class Circle:
    start: float  # s
    end: float
    degrees: float  # the nose's heading change; positive to the right
    facing: float  # deg between the nose and the way it flew; 90 is nose on the middle
    lean: float  # deg from level, on average
    radius: float = math.nan  # m, about how wide the circle was
    held: float = math.nan  # how much the middle of the picture stayed there (`Track.held`)
    slid: float = math.nan  # deg from the nose it flew, to the outside, as seen (`Track.flown`)
    look: float = 0.0  # deg the camera looked above the horizon, on average
    watched: bool = False  # it looked at one near thing for a second of it


def _heading(track: Track, config: CircleConfig) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Per sample: how fast the quad turns about the vertical (deg/s, right positive), and
    how much of the push goes forwards and to the right (shares of it, level parts)."""
    up = np.nan_to_num(track.up)
    along = up @ NOSE_BODY
    flat = np.sqrt(np.clip(1.0 - along**2, 0.0, 1.0))
    reach = np.maximum(flat, config.level_nose)
    ahead = (NOSE_BODY - along[:, None] * up) / reach[:, None]
    right = np.cross(-up, ahead)
    return -np.einsum("ni,ni->n", track.rates, up), ahead @ UP_BODY, right @ UP_BODY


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
    found = _steady(track, config, config.most_rate)
    if track.middle is not None:
        fast = [
            c
            for c in _steady(track, config, config.most_seen)
            if abs(c.degrees) >= config.seen_deg and c.held >= config.held
        ]
        found = [c for c in found if not any(c.start < f.end and c.end > f.start for f in fast)]
        found += fast
    return sorted(found, key=lambda circle: circle.start)


def reverse_orbits(track: Track, config: CircleConfig | None = None) -> list[tuple[float, float]]:
    """(start s, end s) of every trippy spin: round and round with the camera at the sky."""
    config = config or CircleConfig()
    if len(track) == 0 or not np.isfinite(track.up).any():
        return []
    hz = track.rate_hz
    rate, _, _ = _heading(track, config)
    width = max(1, round(config.smooth_s * hz))
    smooth = np.convolve(rate, np.ones(width) / width, "same")[: len(rate)]
    known = np.isfinite(track.up).all(axis=1)
    ahead = body_from_camera(NOSE_BODY, track.uptilt)
    look = np.degrees(np.arcsin(np.clip(np.nan_to_num(track.up) @ ahead, -1.0, 1.0)))
    nose = np.nan_to_num(track.nose)
    found = []
    for way in (1.0, -1.0):
        going = known & (way * smooth >= config.sky_rate) & (look >= config.sky_look)
        for a, b in _runs(going, config.sky_bridge_s * hz):
            round_ = way * float(rate[a:b].sum()) / hz
            if (
                round_ >= config.sky_deg
                and b - a >= config.sky_s * hz
                and float(nose[a:b].mean()) >= config.sky_nose
            ):
                found.append((track.seconds(a), track.seconds(b)))
    return sorted(found)


def _runs(going: NDArray[np.bool_], bridge: float) -> list[tuple[int, int]]:
    """(first, one past the last) of every run in ``going``, over gaps up to ``bridge``."""
    at = np.flatnonzero(going)
    if len(at) == 0:
        return []
    pieces = np.split(at, np.flatnonzero(np.diff(at) > bridge) + 1)
    return [(int(piece[0]), int(piece[-1]) + 1) for piece in pieces]


def _steady(track: Track, config: CircleConfig, most: float) -> list[Circle]:
    """The steady turns no faster than ``most`` deg/s."""
    hz = track.rate_hz
    rate, forward, sideways = _heading(track, config)
    width = max(1, round(config.smooth_s * hz))
    smooth = np.convolve(rate, np.ones(width) / width, "same")[: len(rate)]
    upright = np.nan_to_num(track.upright, nan=-1.0)
    over = config.over if track.middle is None else config.over_seen
    broken = (upright < over) | (np.abs(smooth) > most)
    breaks = np.concatenate([[0], np.cumsum(broken)])
    ahead = body_from_camera(NOSE_BODY, track.uptilt)
    looked = np.degrees(np.arcsin(np.clip(np.nan_to_num(track.up) @ ahead, -1.0, 1.0)))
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
            pull_ahead, inward = float(forward[a:b].mean()), float(way * sideways[a:b].mean())
            found.append(
                Circle(
                    track.seconds(a),
                    track.seconds(b),
                    degrees,
                    facing_angle(pull_ahead, inward, abs(degrees) / seconds, config.drag),
                    float(np.degrees(np.arccos(np.clip(upright[a:b], -1.0, 1.0))).mean()),
                    radius,
                    track.held(track.seconds(a), track.seconds(b)),
                    _slid(track, track.seconds(a), track.seconds(b), way, config),
                    float(looked[a:b].mean()),
                    _watched(track, rate, a, b, config),
                )
            )
    return found


def _slid(track: Track, start: float, end: float, way: float, config: CircleConfig) -> float:
    """Degrees between the nose and the way the quad was seen to fly in a turn to the right
    (``way`` 1) or the left (-1): 90 sideways, as round what the nose faces. NaN unknown."""
    ahead, right, up = track.flown(start, end)
    if not math.hypot(ahead, right) >= config.slid_share or up <= -config.slid_down:
        return math.nan
    return math.degrees(math.atan2(-way * right, ahead))


def _watched(track: Track, rate: FloatArray, a: int, b: int, config: CircleConfig) -> bool:
    """Whether for a second between samples ``a`` and ``b`` the quad swung round something
    near that stayed in the middle of the picture."""
    if track.middle is None or track.closing is None:
        return False
    width = round(config.watched_s * track.rate_hz)
    for first in range(a, b - width + 1, max(1, width // 10)):
        start, end = track.seconds(first), track.seconds(first + width)
        if (
            abs(float(rate[first : first + width].sum())) >= config.watched_deg * track.rate_hz
            and track.closing_in(start, end) >= config.near
            and track.held(start, end) >= config.watched_middle
        ):
            return True
    return False


def _slides(circle: Circle, config: CircleConfig) -> bool:
    least, most = config.slides
    return least <= circle.slid <= most and not circle.held < config.slid_held


def _twice_round(circle: Circle, config: CircleConfig) -> bool:
    least, most = config.twice_facing
    return (
        abs(circle.degrees) >= config.twice_deg
        and least <= circle.facing <= most
        and config.twice_slid <= circle.slid <= config.slides[1]
    )


def _faced(circle: Circle, config: CircleConfig) -> bool:
    """Whether the nose was on the middle of the circle: seen in the picture, or from how
    the quad leaned."""
    slid = _slides(circle, config)
    if math.isfinite(circle.held) or slid:
        long = circle.end - circle.start >= config.watched_long_s
        watched = circle.watched and (long or circle.held >= config.watched_held)
        kept = slid or circle.held >= config.held or watched or _twice_round(circle, config)
        return kept and circle.look <= config.most_look
    return circle.facing >= config.facing and circle.lean >= config.least_lean


def _round_something(track: Track, circle: Circle, config: CircleConfig) -> bool:
    turned, seconds = abs(circle.degrees), circle.end - circle.start
    if math.isfinite(circle.held) or _slides(circle, config):
        return turned >= config.held_deg
    falling = track.rise(circle.start, circle.end) < -config.falls * seconds
    long = turned >= config.orbit_deg and seconds >= config.orbit_s
    return long and circle.radius >= config.least_radius and not falling


def flown_round(
    circle: Circle, start: float, end: float, turned: float, config: CircleConfig | None = None
) -> bool:
    """Whether a spin of ``turned`` degrees from ``start`` to ``end`` s is only a part of
    ``circle``, a wide one the quad flew round."""
    config = config or CircleConfig()
    shared = min(circle.end, end) - max(circle.start, start)
    return (
        shared > 0.5 * (end - start)
        and abs(turned) < config.spin_rate * (end - start)
        and circle.radius >= config.spin_radius
        and abs(circle.degrees) >= config.spin_part * abs(turned)
    )


def orbits(track: Track, config: CircleConfig | None = None) -> list[tuple[str, float, float]]:
    """(name, start s, end s) of every orbit and figure 8."""
    config = config or CircleConfig()
    faced = [c for c in circles(track, config) if _faced(c, config)]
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
        if _round_something(track, first, config):
            found.append(("orbit", first.start, first.end))
        k += 1
    return found
