"""Simulated flights with known tricks, to test the reader without labelled footage.

A small physics model flies a quad: the props push along its own up axis, drag slows it,
gravity pulls it down, and between tricks a simple pilot keeps it cruising (holding
height, carving turns, turning round, diving, wobbling). Tricks are flown as a pilot
would, with sloppiness: each turn over- or under-shot, its axis a little off, uneven
timing, steps blending into each other. The action camera, tilted up on the quad, logs
its gyro and accelerometer with noise, a resting offset, prop vibration and the sensor's
limits, as an action camera's log would.

The trick scripts here are written as a pilot flies them, separately from the reader's
dictionary, but by the same hand: passing them proves the reader follows its own
definitions through realistic noise, not that the definitions are right. Real flights
check that.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

GRAVITY = 9.80665
UP = np.array([0.0, 0.0, 1.0])  # world up
BODY_UP = np.array([0.0, -1.0, 0.0])


@dataclass(frozen=True)
class Turn:
    """Turn ``degrees`` about the body ``axis`` (pitch, yaw, roll) in ``seconds``, the
    props pushing ``push`` g. ``hold`` > 0: no turn, hold for that long instead."""

    axis: tuple[float, float, float]
    degrees: float
    seconds: float
    push: float = 0.4
    hold: float = 0.0


@dataclass
class Flight:
    times: FloatArray
    gyro: FloatArray  # (n, 3) deg/s, camera axes (pitch, yaw, roll)
    accel: FloatArray  # (n, 3) g, camera axes
    uptilt: float
    tricks: list[tuple[str, float, float]] = field(default_factory=list)  # name, start, end
    up: FloatArray = field(default_factory=lambda: np.empty((0, 3)))  # true up, camera axes


GravityReading = tuple[float, tuple[float, float, float], float]  # s, unit up, unsure deg


@dataclass
class Footage:
    """What the picture of a flight gives: see `trickreader.track.from_picture`."""

    fps: float
    rotation: FloatArray  # (n, 3) deg/s, the flow's turning, camera axes
    confidence: FloatArray
    gravity: list[GravityReading]  # read from the picture as it is
    turned_gravity: list[GravityReading]  # ... and from it turned a quarter


def _rotation(vector: FloatArray) -> FloatArray:
    """Rotation matrix of a rotation vector (rad)."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    k = vector / angle
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.asarray(np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross)


class Simulator:
    """Flies scripted turns and logs what an action camera would."""

    def __init__(self, seed: int, uptilt: float = 30.0, rate_hz: float = 500.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.rate = rate_hz
        self.dt = 1.0 / rate_hz
        self.uptilt = uptilt
        # Some cameras log the accelerometer's x and z opposite to the gyro's.
        self.accel_signs = np.array([-1.0, 1.0, -1.0]) if self.rng.random() < 0.5 else np.ones(3)
        # Body to world: start upright, nose along world +y.
        self.orientation = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
        self.velocity = np.zeros(3)
        self.time = 0.0
        self.rates: list[FloatArray] = []
        self.pushes: list[FloatArray] = []
        self.ups: list[FloatArray] = []
        self.tricks: list[tuple[str, float, float]] = []

    # One sample --------------------------------------------------------------------

    def _tick(self, rate_deg: FloatArray, thrust: float) -> None:
        body_force = thrust * BODY_UP
        drag = -0.6 * self.velocity / GRAVITY  # g
        force_world = self.orientation @ body_force + drag
        self.velocity += (force_world - UP) * GRAVITY * self.dt
        self.pushes.append(self.orientation.T @ force_world)
        self.ups.append(self.orientation.T @ UP)
        self.rates.append(rate_deg.copy())
        self.orientation = self.orientation @ _rotation(np.radians(rate_deg) * self.dt)
        self.time += self.dt

    def tilt_cos(self) -> float:
        return float((self.orientation @ BODY_UP) @ UP)

    def _hover_push(self) -> float:
        held = (1.0 - 0.15 * self.velocity[2]) / max(self.tilt_cos(), 0.5)
        return float(np.clip(held, 0.2, 3.5))

    # Scripted pieces ---------------------------------------------------------------

    def turn(self, step: Turn, wobble_deg: float = 6.0) -> None:
        """Fly one turn with a smooth rate profile and a little axis wobble."""
        if step.hold > 0:
            for _ in range(int(step.hold * self.rate)):
                self._tick(self.rng.normal(0, 8, 3), step.push)
            return
        axis = np.asarray(step.axis, dtype=np.float64)
        axis /= np.linalg.norm(axis)
        off = self.rng.normal(0, math.radians(wobble_deg), 3)
        axis = axis + np.cross(off, axis)
        axis /= np.linalg.norm(axis)
        count = max(2, int(step.seconds * self.rate))
        # Snapped turns peak sharply; ones flown round hold a steady rate.
        sharp = 2.0 if step.seconds < 0.9 else 0.4
        shape = np.sin(np.linspace(0, math.pi, count)) ** sharp + 0.15
        shape *= step.degrees / (shape.sum() * self.dt)
        for k in range(count):
            self._tick(axis * shape[k], step.push)

    def cruise(self, seconds: float, lean_deg: float = 25.0) -> None:
        """Fly level-ish, leaning forward, with small corrections."""
        self.level(lean_deg)
        for _ in range(int(seconds * self.rate)):
            jitter = self.rng.normal(0, 10, 3)
            self._tick(jitter + self._righting(lean_deg), self._hover_push())

    def _righting(self, lean_deg: float) -> FloatArray:
        """Body rates that bring the quad back to level (nose down by ``lean_deg``)."""
        world_up_body = self.orientation.T @ UP  # world up in body axes
        lean = math.radians(lean_deg)
        target = np.array([0.0, -math.cos(lean), -math.sin(lean)])  # nose down by lean
        error = np.cross(target, world_up_body)
        return np.degrees(error) * 4.0

    def level(self, lean_deg: float = 25.0, seconds: float = 0.6) -> None:
        for _ in range(int(seconds * self.rate)):
            self._tick(self._righting(lean_deg), self._hover_push())

    def carve(self) -> None:
        """A banked turn: roll in, turn about the vertical, roll out."""
        bank = self.rng.uniform(30, 65) * self.rng.choice([-1, 1])
        self.turn(Turn((0, 0, float(np.sign(bank))), abs(bank), 0.35, 1.2), 3)
        sweep = self.rng.uniform(60, 300)
        seconds = sweep / self.rng.uniform(70, 140)
        # Banked right it turns right: about the world's down.
        down = -(self.orientation.T @ UP)
        axis = down * float(np.sign(bank))
        self.turn(Turn((float(axis[0]), float(axis[1]), float(axis[2])), sweep, seconds, 1.3), 4)
        self.level()

    def turn_round(self) -> None:
        """A quick half yaw to fly back the other way."""
        self.turn(Turn((0, 1, 0), self.rng.uniform(150, 200), self.rng.uniform(0.35, 0.7), 1.0))
        self.level()

    def dive(self) -> None:
        """Nose over into a dive and pull out."""
        angle = self.rng.uniform(50, 100)
        self.turn(Turn((-1, 0, 0), angle, 0.4, 0.3))
        self.cruise(self.rng.uniform(0.5, 1.5), 0)
        self.turn(Turn((1, 0, 0), angle, 0.6, 2.0))
        self.level()

    def ordinary(self, seconds: float) -> None:
        """Ordinary flying for about ``seconds``: cruising, carves, turning round, dives."""
        end = self.time + seconds
        while self.time < end:
            self.cruise(self.rng.uniform(0.8, 2.0))
            pick = self.rng.random()
            if pick < 0.4:
                self.carve()
            elif pick < 0.6:
                self.turn_round()
            elif pick < 0.75:
                self.dive()

    def trick(self, name: str) -> None:
        """Fly ``name`` from `SCRIPTS`, recording when it happened."""
        start = self.time
        for item in SCRIPTS[name](self.rng):
            self.turn(item)
        self.tricks.append((name, start, self.time))
        self.level()

    # The camera's log ----------------------------------------------------------------

    def log(self) -> Flight:
        rates = np.asarray(self.rates)
        pushes = np.asarray(self.pushes)
        count = len(rates)
        tilt = math.radians(self.uptilt)
        c, s = math.cos(tilt), math.sin(tilt)

        def to_camera(v: FloatArray) -> FloatArray:
            # Inverse of trickreader.track.body_from_camera.
            out = np.empty_like(v)
            out[:, 0] = v[:, 0]
            out[:, 1] = v[:, 1] * c + v[:, 2] * s
            out[:, 2] = -v[:, 1] * s + v[:, 2] * c
            return out

        bias = self.rng.normal(0, 0.8, 3)
        gyro = to_camera(rates) + bias + self.rng.normal(0, 1.5, (count, 3))
        gyro = np.clip(gyro, -1000, 1000)
        vibration = self.rng.normal(0, 0.25, (count, 3)) * (np.abs(pushes[:, 1:2]) + 0.2)
        accel = np.clip(to_camera(pushes) + vibration, -4, 4) * self.accel_signs
        times = np.arange(count, dtype=np.float64) * self.dt
        up = to_camera(np.asarray(self.ups))
        return Flight(times, gyro, accel, self.uptilt, list(self.tricks), up)


# The picture's view of it ----------------------------------------------------------------


def _read_gravity(rng: np.random.Generator, up: FloatArray) -> tuple[FloatArray, float]:
    """What the gravity model says of a picture whose true up is ``up`` (camera axes). It
    takes every picture for one about upright: it finds the horizon well when the picture
    is, reads one upside down as its mirror, and makes something up for one on its side.
    Looking far up or down it says about 40 degrees and little of the lean."""
    roll = math.degrees(math.atan2(up[0], -up[1]))
    steep = abs(math.degrees(math.asin(float(np.clip(up[2], -1, 1)))))
    off = 5.0
    if abs(roll) < 50:
        seen = up
    elif abs(roll) > 130:
        seen = -up
    else:
        lean, pitch = np.radians(rng.normal(0, 15)), np.radians(rng.normal(0, 25))
        seen = np.array([math.sin(lean), -math.cos(lean) * math.cos(pitch), math.sin(pitch)])
        off = 10.0
    if steep > 40:
        pitch = math.copysign(math.radians(rng.normal(38, 3)), seen[2])
        lean = math.atan2(seen[0], -seen[1]) * max(0.0, (70 - steep) / 30)
        across = math.cos(pitch)
        seen = np.array([math.sin(lean) * across, -math.cos(lean) * across, math.sin(pitch)])
        off = 8.0
    said = seen + np.radians(rng.normal(0, off / math.sqrt(2), 3))
    return said / np.linalg.norm(said), float(np.clip(rng.normal(off, 2), 3, 25))


def film(flight: Flight, seed: int, fps: float = 60.0, every_s: float = 0.25) -> Footage:
    """The flight as its picture tells it. As measured against the gyro on real recordings:
    the flow reads about four fifths of a turn, more or less, and loses fast frames to
    blur; over plain sky it reads a part of the turning and is sure of it."""
    rng = np.random.default_rng(seed)
    step = 1.0 / fps
    count = int(flight.times[-1] / step)
    edges = np.searchsorted(flight.times, np.arange(count + 1) * step)
    true = np.stack([flight.gyro[a:b].mean(axis=0) for a, b in itertools.pairwise(edges)])
    speed = np.linalg.norm(true, axis=1)
    reads = np.clip(0.8 + 0.1 * np.sin(np.arange(count) / fps * 2.1 + rng.uniform(0, 6)), 0.6, 1)
    confidence = np.clip(rng.normal(0.8, 0.1, count) - speed / 1500, 0.02, 1.0)
    lost = rng.random(count) < np.clip((speed - 350) / 900, 0, 0.7)
    confidence[lost] = rng.uniform(0.0, 0.25, int(lost.sum()))
    reads[lost] *= rng.uniform(0.0, 0.6, int(lost.sum()))
    sky = np.degrees(np.arcsin(np.clip(flight.up[edges[:-1], 2], -1, 1))) > 55
    reads[sky] *= rng.uniform(0.3, 0.8, int(sky.sum()))
    rotation = true * reads[:, None] + rng.normal(0, 3, (count, 3))
    plain, turned = [], []
    for seconds in np.arange(0.1, count * step - 0.05, every_s):
        up = flight.up[np.searchsorted(flight.times, seconds)]
        said, unsure = _read_gravity(rng, up)
        plain.append((float(seconds), (float(said[0]), float(said[1]), float(said[2])), unsure))
        # Turned a quarter to the left: right is up, up is left.
        said, unsure = _read_gravity(rng, np.array([up[1], -up[0], up[2]]))
        turned.append((float(seconds), (float(-said[1]), float(said[0]), float(said[2])), unsure))
    return Footage(fps, rotation, confidence, plain, turned)


# How a pilot flies each trick -----------------------------------------------------------

Script = Callable[[np.random.Generator], list[Turn]]


def _sign(rng: np.random.Generator) -> float:
    return float(rng.choice([-1.0, 1.0]))


def _over(rng: np.random.Generator, degrees: float, spread: float = 0.07) -> float:
    return float(degrees * rng.normal(1.0, spread))


def _flip(sign: float, turns: int = 1) -> Script:
    """Half are punched into, as on the Dec 2026 flights: a slow pitch up at 4 g, the snap
    with the throttle cut, and a slow finish."""

    def script(r: np.random.Generator) -> list[Turn]:
        if r.random() < 0.5:
            return [Turn((sign, 0, 0), _over(r, 360 * turns), r.uniform(0.45, 0.7) * turns, 0.35)]
        lead, tail = r.uniform(25, 70), r.uniform(20, 60)
        snap = _over(r, 360 * turns) - lead - tail
        return [
            Turn((sign, 0, 0), lead, r.uniform(0.25, 0.4), r.uniform(3.0, 4.5)),
            Turn((sign, 0, 0), snap, snap / r.uniform(500, 650), r.uniform(0.4, 1.5)),
            Turn((sign, 0, 0), tail, r.uniform(0.3, 0.6), 0.5),
        ]

    return script


def _roll(turns: int, push: float) -> Script:
    def script(r: np.random.Generator) -> list[Turn]:
        speed = r.uniform(0.4, 0.6) if push < 1 else r.uniform(0.9, 1.3)
        return [Turn((0, 0, _sign(r)), _over(r, 360 * turns), speed * turns, push)]

    return script


def _yaw_spin(r: np.random.Generator) -> list[Turn]:
    return [Turn((0, _sign(r), 0), _over(r, 360), r.uniform(0.6, 0.9), 1.0)]


def _rubix(r: np.random.Generator) -> list[Turn]:
    p, q = _sign(r), _sign(r)
    return [
        Turn((p, 0, 0), _over(r, 180), 0.3, 0.3),
        Turn((0, 0, q), _over(r, 360), 0.45, 0.3),
        Turn((p, 0, 0), _over(r, 180), 0.3, 0.6),
    ]


def _sick(r: np.random.Generator) -> list[Turn]:
    p, q = _sign(r), _sign(r)
    return [
        Turn((p, 0, 0), _over(r, 180), 0.3, 0.3),
        Turn((0, 0, q), _over(r, 180), 0.3, 0.5),
        Turn((0, 0, 0), 0, 0, 1.0, hold=r.uniform(0.3, 0.8)),
        Turn((0, 0, q), _over(r, 180), 0.3, 0.3),
        Turn((p, 0, 0), _over(r, 180), 0.3, 0.6),
    ]


def _laser(r: np.random.Generator) -> list[Turn]:
    return [Turn((_sign(r), 0, _sign(r)), _over(r, 360), r.uniform(0.5, 0.7), 0.3)]


def _inverted_yaw(r: np.random.Generator) -> list[Turn]:
    return [
        Turn((1, 0, 0), _over(r, 180), 0.3, 0.3),
        Turn((0, _sign(r), 0), _over(r, 360), r.uniform(0.5, 0.8), 0.3),
        Turn((1, 0, 0), _over(r, 180), 0.3, 0.8),
    ]


def _power_loop(sign: float) -> Script:
    return lambda r: [Turn((sign, 0, 0), _over(r, 360), r.uniform(1.2, 1.8), r.uniform(1.8, 2.6))]


def _makita(r: np.random.Generator) -> list[Turn]:
    side = _sign(r)
    return [
        Turn((0, 0, side), _over(r, 90, 0.04), 0.25, 0.6),
        Turn((0, _sign(r), 0), _over(r, 360), r.uniform(0.6, 0.9), 0.5),
        Turn((0, 0, -side), _over(r, 90, 0.04), 0.25, 1.2),
    ]


def _trippy(r: np.random.Generator) -> list[Turn]:
    turns = int(r.integers(1, 3))
    return [
        Turn((1, 0, 0), r.uniform(70, 95), 0.4, 1.4),
        Turn((0, 0, _sign(r)), _over(r, 360 * turns + 180), r.uniform(1.8, 2.4) * turns, 1.3),
        Turn((-1, 0, 0), r.uniform(70, 95), 0.5, 1.0),
    ]


def _tic_toc(r: np.random.Generator) -> list[Turn]:
    first = _sign(r)
    count = int(r.integers(3, 6))
    out = []
    for k in range(count):
        size = r.uniform(70, 130) if 0 < k < count - 1 else r.uniform(55, 80)
        out.append(Turn((0, 0, first * (-1) ** k), size, r.uniform(0.25, 0.4), 1.4))
        out.append(Turn((0, 0, 0), 0, 0, 1.0, hold=r.uniform(0.15, 0.5)))
    return out


def _split_s(r: np.random.Generator) -> list[Turn]:
    return [
        Turn((0, 0, _sign(r)), _over(r, 180), 0.35, 0.4),
        Turn((1, 0, 0), _over(r, 180), r.uniform(0.6, 0.9), 1.6),
    ]


def _orbit(r: np.random.Generator) -> list[Turn]:
    """Nose down towards the middle and round it, sliding sideways."""
    lean = r.uniform(33, 42)
    way = _sign(r)
    down = (0.0, way * math.cos(math.radians(lean)), way * math.sin(math.radians(lean)))
    push = 1.0 / math.cos(math.radians(lean))
    return [
        Turn((-1, 0, 0), lean - 25, 0.4, 1.1),
        Turn(down, r.uniform(330, 500), r.uniform(4.0, 6.0), push),
    ]


def _rodeo(r: np.random.Generator) -> list[Turn]:
    y = _sign(r)
    return [
        Turn((1, 0, 0), _over(r, 180), 0.3, 0.4),
        Turn((0, y, 0), _over(r, 90), 0.22, 0.4),
        Turn((0, 0, _sign(r)), _over(r, 360), 0.45, 0.4),
        Turn((0, y, 0), _over(r, 90), 0.22, 0.4),
        Turn((1, 0, 0), _over(r, 180), 0.3, 0.8),
    ]


SCRIPTS: dict[str, Script] = {
    "back flip": _flip(1.0),
    "front flip": _flip(-1.0),
    "double back flip": _flip(1.0, 2),
    "roll": _roll(1, 0.35),
    "double roll": _roll(2, 0.35),
    "barrel roll": _roll(1, 1.8),
    "corkscrew": _roll(3, 1.8),
    "yaw spin": _yaw_spin,
    "Rubix cube": _rubix,
    "sick flip": _sick,
    "laser flip": _laser,
    "inverted yaw spin": _inverted_yaw,
    "power loop": _power_loop(1.0),
    "Matty flip": _power_loop(-1.0),
    "makita flip": _makita,
    "trippy spin": _trippy,
    "tic-toc": _tic_toc,
    "split-S": _split_s,
    "rodeo flip": _rodeo,
    "orbit": _orbit,
}


def flight(names: list[str], seed: int, gap_s: float = 4.0) -> Flight:
    """A flight that flies ``names`` in order with ordinary flying around them."""
    sim = Simulator(seed, uptilt=float(np.random.default_rng(seed).uniform(20, 40)))
    sim.cruise(1.5)
    for name in names:
        sim.ordinary(gap_s)
        sim.cruise(1.0)
        sim.trick(name)
    sim.ordinary(gap_s)
    return sim.log()
