"""How a camera turned and which way it travelled between two frames, told together.

A turn moves everything in view alike, near or far. Flying on moves things too: away from the
point the camera flies to, and the more the nearer they are. Low over grass or along a wall
that is as much as a turn of hundreds of degrees a second, and a fit that knows only turns
takes it for one (most often a roll with some yaw, as only the lower half of the picture moves).

So for each of many ways the camera may be travelling, the turn is found that explains how the
points moved: turned with the camera, and slid along the way's own lines, away from the point
flown to. Most of what an FPV camera sees up close is one surface, the ground or a wall, so
how far points slide is fitted as if they lay on one; a point may stand out from it, but none
slides backwards. A point that is explained by none of this (a prop, the text on screen, a
smear) costs a fixed amount, however far off it is. The way that explains the most wins.

A surface that fills the picture can be explained twice, by the true turn and way and by
flying straight into a surface that faces the camera with another turn. What the frames before
said about way and turn settles that, as neither changes much from one frame to the next.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
MOST_UNLIKE = 30.0  # no way is ruled out for longer than it takes this to fade
FLAT = 0.15  # grass and gravel stand out from the ground by this share of its distance
_Small = NDArray[np.float32]


@dataclass(frozen=True)
class TravelConfig:
    points: int = 250  # at most so many points are used
    ways: int = 64  # ways tried, spread evenly over all directions
    finer: int = 3  # the best so many are tried again a step to each side
    step: float = 0.15  # radians
    # How exactly points are followed (px at 240 wide), in the first and the finer round, and
    # how many times wider the net is cast at first.
    exact_px: tuple[float, float] = (0.4, 0.2)
    net: tuple[float, ...] = (6.0, 3.0, 1.5, 1.0, 1.0)
    slide: float = 0.03  # how far a point may stand out from the surface (radians at 60 fps)
    near: float = 0.005  # things that slide by more than this tell what surface they lie on
    # Points that lose more than this each without a surface are tried with one, which has to
    # save this much each.
    plain: float = 5.0
    clearly: float = 1.0
    tails: float = 3.0  # the fewer, the fatter (a Student's t distribution)
    stray: float = 16.0  # twice the log-likelihood lost with a point that nothing explains
    evidence: float = 20.0  # so much of it makes a way e times less likely, not e ** 10
    lasts: float = 0.95  # what the frames before said counts so much, per frame
    steady_deg: float = 1.5  # how much a turn changes from one frame to the next, at 60 fps


@dataclass(frozen=True)
class Travel:
    rotation: FloatArray  # b ~ rotation a for things far away
    way: FloatArray  # unit vector the camera flew along, in its own axes
    slide: float  # how far things square to the way slid, radians (0: nothing near)
    points: int
    inliers: int  # points that turned and slid as the rest
    unsure: float  # how far apart the turns are that the likely ways would make it, radians
    rms: float  # how far those are off their lines, radians
    unlike: FloatArray  # each way's doubt, this pair of frames and those before
    # What the camera flew past, if it was one surface: the way straight onto it, as long as the
    # flight between the frames over its distance (radians).
    surface: FloatArray | None = None
    flat: float = 0.0  # the share of all points that lie on it


class TravelFit:
    """Finds turn and travel for pair after pair of frames of one recording."""

    def __init__(self, pixel: float, fps: float, config: TravelConfig | None = None) -> None:
        """``pixel``: radians that a pixel of a 240 wide picture spans."""
        self.config = config or TravelConfig()
        self.pixel = pixel
        self.longer = 60.0 / fps
        self.ways = _spread(self.config.ways)
        self.unlike = np.zeros(len(self.ways))  # each way's doubt, from the frames so far
        self.last: FloatArray | None = None  # the turn before
        self.rng = np.random.default_rng(0)

    def forget(self) -> None:
        """The frames before are not this pair's (a cut, or they could not be measured)."""
        self.unlike = np.zeros(len(self.ways))
        self.last = None

    def keep(self, travel: Travel) -> None:
        """This was the pair's answer: turn what it says about the ways along with the camera."""
        near = np.exp(30.0 * (self.ways @ travel.rotation @ self.ways.T - 1.0))
        self.unlike = near @ travel.unlike / near.sum(axis=1)
        self.last = _turn(travel.rotation)

    def __call__(self, a: FloatArray, b: FloatArray, guess: FloatArray) -> Travel:
        """``a`` and ``b`` (n, 3): the points' viewing rays; ``guess``: about how b ~ guess a."""
        config = self.config
        near, far = a, b
        if len(a) > config.points:
            some = self.rng.choice(len(a), config.points, replace=False)
            near, far = a[some], b[some]
        rough, fine = (px * self.pixel for px in config.exact_px)
        lines, moved = _Lines(near, self.ways), _moved(near, far, guess)
        left, turns, _ = self._solve(lines, moved, rough, False)
        # A surface close by can also pass for a turn, so it has to explain clearly more.
        surface = bool(left.min() > config.plain * len(near))
        if surface:
            better, others, _ = self._solve(lines, moved, rough, True)
            surface = bool(better.min() + config.clearly * len(near) < left.min())
            left, turns = (better, others) if surface else (left, turns)
        unlike = left / config.evidence + config.lasts * self.unlike
        doubt = unlike + self._jumps(guess, turns)
        order = np.argsort(doubt)
        likely = np.exp(doubt[order[0]] - doubt)
        likely /= likely.sum()
        apart = np.linalg.norm(turns - likely @ turns, axis=1)
        unsure = float(np.sqrt(likely @ apart**2))
        rotation = guess @ _rotation(turns[order[0]])
        tried = np.concatenate([_around(self.ways[k], config.step) for k in order[: config.finer]])
        moved = _moved(near, far, rotation)
        left, turns, _ = self._solve(_Lines(near, tried), moved, fine, surface)
        before = np.repeat(self.unlike[order[: config.finer]], len(tried) // config.finer)
        doubt = left / config.evidence + config.lasts * before + self._jumps(rotation, turns)
        best = int(np.argmin(doubt))
        rotation, way = rotation @ _rotation(turns[best]), tried[best]
        across, along, side = self._off(a, b, rotation, way)
        limit = 2.5 * fine
        fits = (across < limit) & (along > -limit)
        sides = fits & (side > 0.3)
        slide = float(np.median(along[sides] / side[sides])) if sides.sum() >= 8 else 0.0
        inliers = int(fits.sum())
        rms = float(np.sqrt(np.mean(across[fits] ** 2))) if inliers else limit
        unlike = np.minimum(unlike - unlike.min(), MOST_UNLIKE)
        onto, flat = None, 0.0
        if slide > config.near * self.longer:
            line, moved = _Lines(near, way[None]), _moved(near, far, rotation)
            onto = self._solve(line, moved, fine, True)[2][0].astype(np.float64)
            on = np.maximum(a @ onto, 0.0) * side
            flat = float(np.mean((across < limit) & (np.abs(along - on) < limit + FLAT * on)))
        slide = max(slide, 0.0)
        return Travel(rotation, way, slide, len(a), inliers, unsure, rms, unlike, onto, flat)

    def _jumps(self, guess: FloatArray, turns: _Small) -> FloatArray:
        """The doubt that a turn (after ``guess``) follows the one before."""
        if self.last is None:
            return np.zeros(len(turns))
        change = turns + (_turn(guess) - self.last)
        steady = np.radians(self.config.steady_deg) * self.longer**2
        return np.asarray((change**2).sum(axis=1) / (2 * steady**2), dtype=np.float64)

    def _solve(
        self, lines: _Lines, moved: FloatArray, exact: float, surface: bool
    ) -> tuple[FloatArray, _Small, _Small]:
        """For every way: how badly the points are explained (twice the log-likelihood lost),
        the turn (axis times radians) that explains them best, and the surface."""
        config = self.config
        rays, u = lines.rays, moved.astype(np.float32)
        along = np.einsum("tnk,nk->tn", lines.along, u)
        across = np.einsum("tnk,nk->tn", lines.across, u)
        # Unknown for every way: the turn, and the surface (its normal over its distance).
        unknown = 6 if surface else 3
        solved = np.zeros((len(lines.along), unknown), dtype=np.float32)
        loose = np.asarray((lines.side * config.slide * self.longer) ** 2, dtype=np.float32)
        easy = 1e-3 * np.eye(unknown)
        for step, wider in enumerate(config.net):
            tight = np.float32((exact * wider) ** -2)
            spread = 1.0 / (1.0 / tight + loose)
            turned = (lines.across @ solved[:, :3, None])[:, :, 0]
            q = across + (lines.along @ solved[:, :3, None])[:, :, 0]
            p = along - turned
            # A point may slide more or less than the surface, but not backwards.
            ahead = p > 0
            known = lines.across
            if surface:
                on = np.maximum(solved[:, 3:] @ rays.T, 0.0) * lines.side
                p = np.where(ahead, p - on, p)
                on_it = ((on > 0) & ahead)[:, :, None] if step else True
                known = np.concatenate([known, lines.slides * on_it], axis=2)
            trust = np.where(ahead, spread, tight)
            off = p * p * trust + q * q * tight
            # Most points are followed exactly, some not at all well: a bell curve with fat tails.
            nears = (config.tails + 2.0) / (config.tails + off)
            off = (config.tails + 2.0) * np.log1p(off / config.tails) + np.log(tight / spread)
            fits = nears / (1.0 + np.exp(np.clip((off - config.stray) / 2, -30.0, 30.0)))
            if step == len(config.net) - 1:
                break
            wp, wq = fits * trust, fits * tight
            weighed = (known * wp[:, :, None]).transpose(0, 2, 1)
            square = (weighed @ known).astype(np.float64) + easy
            pull = (weighed @ along[:, :, None])[:, :, 0].astype(np.float64)
            weighed = (lines.along * wq[:, :, None]).transpose(0, 2, 1)
            square[:, :3, :3] += weighed @ lines.along
            pull[:, :3] -= (weighed @ across[:, :, None])[:, :, 0]
            solved = np.linalg.solve(square, pull[:, :, None])[:, :, 0].astype(np.float32)
        lost = -2.0 * np.logaddexp(-off / 2, -config.stray / 2).sum(axis=1, dtype=np.float64)
        return np.asarray(lost, dtype=np.float64), solved[:, :3], solved[:, 3:]

    def _off(
        self, a: FloatArray, b: FloatArray, rotation: FloatArray, way: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Per point: how far off its line it is, how far along it moved (radians) and how far
        to the side of the way it lies (0..1)."""
        lines = _Lines(a, way[None])
        u = _moved(a, b, rotation)
        across = np.abs(np.einsum("nk,nk->n", lines.across[0], u))
        along = np.einsum("nk,nk->n", lines.along[0], u)
        return across, along, np.asarray(lines.side[0], dtype=np.float64)


class _Lines:
    """The lines that points slide along, for every way: unit vectors along and across them, and
    how far to the side of the way each point lies (nothing slides straight ahead)."""

    def __init__(self, rays: FloatArray, ways: FloatArray) -> None:
        a = rays.astype(np.float32)
        back = -ways.astype(np.float32)[:, None, :]
        ahead = back[:, 0] @ a.T
        self.side = np.sqrt(np.maximum(1.0 - ahead * ahead, 1e-6))
        self.along: _Small = np.divide(
            back - ahead[:, :, None] * a[None], self.side[:, :, None], dtype=np.float32
        )
        self.across: _Small = np.stack(
            [
                a[None, :, i] * self.along[:, :, j] - a[None, :, j] * self.along[:, :, i]
                for i, j in ((1, 2), (2, 0), (0, 1))
            ],
            axis=2,
        )
        self.rays: _Small = a
        self.slides: _Small = self.side[:, :, None] * a[None]


def _moved(a: FloatArray, b: FloatArray, rotation: FloatArray) -> FloatArray:
    """How points moved beyond ``rotation``, seen from the first frame, square to their rays."""
    moved = b @ rotation - a
    return np.asarray(moved - np.einsum("ij,ij->i", moved, a)[:, None] * a, dtype=np.float64)


def _turn(rotation: FloatArray) -> FloatArray:
    return np.asarray(cv2.Rodrigues(rotation)[0].ravel(), dtype=np.float64)


def _rotation(turn: NDArray[np.floating]) -> FloatArray:
    return np.asarray(cv2.Rodrigues(np.asarray(turn, dtype=np.float64))[0], dtype=np.float64)


def _spread(count: int) -> FloatArray:
    """So many directions, evenly spread (a Fibonacci sphere)."""
    k = np.arange(count) + 0.5
    down = 1.0 - 2.0 * k / count
    angle = np.pi * (1.0 + np.sqrt(5.0)) * k
    flat = np.sqrt(1.0 - down * down)
    return np.stack([flat * np.cos(angle), flat * np.sin(angle), down], axis=1)


def _around(way: FloatArray, step: float) -> FloatArray:
    one, other = np.linalg.svd(way[None])[2][1:]
    offsets = (-step, 0.0, step)
    ways = np.array([way + x * one + y * other for x in offsets for y in offsets])
    return np.asarray(ways / np.linalg.norm(ways, axis=1)[:, None], dtype=np.float64)
