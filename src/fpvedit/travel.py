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

A surface that fills the picture can always be explained twice: by the true turn and way, and
by flying where the surface truly lies, past one that lies where the camera truly flies, with
another turn. No pair of frames can tell these two apart, so both are kept (`Travel.other`), and
`likeliest` settles it over the whole recording: the way flown and the surface stay put from one
frame to the next, and now and then something in view stands out from the surface.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
FLAT = 0.15  # grass and gravel stand out from the ground by this share of its distance
_Small = NDArray[np.float32]


@dataclass(frozen=True)
class TravelConfig:
    ways: int = 64  # ways tried, spread evenly over all directions ...
    rough_points: int = 70  # ... on at most so many points
    points: int = 200  # then the best are tried again, on at most so many
    finer: int = 2  # so many of the best, and then the best one,
    steps: tuple[float, ...] = (0.15, 0.07)  # ... so far to each side (radians)
    # How exactly points are followed (px at 240 wide), in the first and the finer tries, and
    # how many times wider the net is cast round after round.
    exact_px: tuple[float, float] = (0.4, 0.2)
    net: tuple[float, ...] = (6.0, 3.0, 1.5, 1.0)
    finer_net: tuple[float, ...] = (2.0, 1.0, 1.0)
    slide: float = 0.03  # how far a point may stand out from the surface (radians at 60 fps)
    near: float = 0.005  # things that slide by more than this tell what surface they lie on
    trade: float = 0.003  # and then so much more turning, or more, can take the slide's place
    apart: float = 0.9  # cosine: ways nearer to each other than this are the same
    tails: float = 3.0  # the fewer, the fatter (a Student's t distribution)
    stray: float = 16.0  # twice the log-likelihood lost with a point that nothing explains
    # Points next to each other err alike: so many say as much as one that errs by itself.
    alike: float = 20.0
    steady_deg: float = 1.5  # how much a turn changes from one frame to the next, at 60 fps


@dataclass(frozen=True)
class Travel:
    rotation: FloatArray  # b ~ rotation a for things far away
    way: FloatArray  # unit vector the camera flew along, in its own axes
    slide: float  # how far things square to the way slid, radians (0: nothing near)
    points: int
    inliers: int  # points that turned and slid as the rest
    doubt: float  # how badly the points are explained (minus the log-likelihood)
    unsure: float  # how far apart the turns are that nearly as good ways would make it, radians
    rms: float  # how far the points are off their lines, radians
    # What the camera flew past, if it was one surface: the way straight onto it, as long as the
    # flight between the frames over its distance (radians).
    surface: FloatArray | None = None
    flat: float = 0.0  # the share of all points that lie on it
    other: Travel | None = None  # what else the surface may have been, and the turn with it


class _Found(NamedTuple):
    rotation: FloatArray
    way: FloatArray
    surface: FloatArray
    doubt: float


class TravelFit:
    """Finds turn and travel for pair after pair of frames of one recording."""

    def __init__(self, pixel: float, fps: float, config: TravelConfig | None = None) -> None:
        """``pixel``: radians that a pixel of a 240 wide picture spans."""
        self.config = config or TravelConfig()
        self.pixel = pixel
        self.longer = 60.0 / fps
        self.ways = _spread(self.config.ways)
        self.last: FloatArray | None = None  # the turn before
        self.rng = np.random.default_rng(0)

    def forget(self) -> None:
        """The frames before are not this pair's (a cut, or they could not be measured)."""
        self.last = None

    def keep(self, travel: Travel) -> None:
        """This was the pair's answer."""
        self.last = _turn(travel.rotation)

    def __call__(self, a: FloatArray, b: FloatArray, guess: FloatArray) -> Travel:
        """``a`` and ``b`` (n, 3): the points' viewing rays; ``guess``: about how b ~ guess a."""
        config = self.config
        used = min(len(a), config.points)
        some = self.rng.permutation(len(a))[:used]
        near, far = a[some], b[some]
        few = near[: config.rough_points]
        moved = _moved(few, far[: config.rough_points], guess)
        lost, turns, surfaces = self._solve(
            _Lines(few, self.ways), moved, config.exact_px[0], config.net
        )
        doubt = lost * used / len(few) / config.alike + self._jumps(guess, turns)
        order = np.argsort(doubt)
        ways = self.ways[order[: config.finer]]
        found = self._finer(near, far, guess @ _rotation(turns[order[0]]), ways, surfaces[order[0]])
        other = self._traded(near, far, found)
        mine = np.full(len(turns), True)
        if other is not None:
            mine = self.ways @ found.way >= self.ways @ other.way
        travel = self._over_all(a, b, found, _spread_of(turns[mine], doubt[mine]))
        if other is None:
            return travel
        unsure = _spread_of(turns[~mine], doubt[~mine])
        return replace(travel, other=self._over_all(a, b, other, unsure))

    def _finer(
        self,
        a: FloatArray,
        b: FloatArray,
        rotation: FloatArray,
        ways: FloatArray,
        surface: FloatArray,
    ) -> _Found:
        """The best way around any of ``ways``, starting from the turn ``rotation`` and the
        ``surface``."""
        config = self.config
        for step in config.steps:
            tried = np.concatenate([_around(way, step) for way in ways])
            moved = _moved(a, b, rotation)
            lost, turns, surfaces = self._solve(
                _Lines(a, tried), moved, config.exact_px[1], config.finer_net, surface
            )
            doubt = lost / config.alike + self._jumps(rotation, turns)
            best = int(np.argmin(doubt))
            rotation, ways = rotation @ _rotation(turns[best]), tried[best][None]
            surface = np.asarray(surfaces[best], dtype=np.float64)
        return _Found(rotation, ways[0], surface, float(lost[best]) / config.alike)

    def _traded(self, a: FloatArray, b: FloatArray, found: _Found) -> _Found | None:
        """The other explanation of a surface: its place and the way flown trade places."""
        turn = np.cross(found.surface, found.way)
        if float(np.linalg.norm(turn)) < self.config.trade * self.longer:
            return None
        facing = 1.0 if float(np.median(a @ found.way)) >= 0.0 else -1.0
        near = facing * float(np.linalg.norm(found.surface))
        rotation, way = found.rotation @ _rotation(-turn), found.surface / near
        other = self._finer(a, b, rotation, way[None], near * found.way)
        return None if float(other.way @ found.way) > self.config.apart else other

    def _over_all(self, a: FloatArray, b: FloatArray, found: _Found, unsure: float) -> Travel:
        """What was ``found`` with some of the points, checked on all of them."""
        lines, moved = _Lines(a, found.way[None]), _moved(a, b, found.rotation)
        across = np.abs(np.einsum("nk,nk->n", lines.across[0], moved))
        along = np.einsum("nk,nk->n", lines.along[0], moved)
        side = np.asarray(lines.side[0], dtype=np.float64)
        limit = 2.5 * self.config.exact_px[1] * self.pixel
        fits = (across < limit) & (along > -limit)
        sides = fits & (side > 0.3)
        slide = float(np.median(along[sides] / side[sides])) if sides.sum() >= 8 else 0.0
        inliers = int(fits.sum())
        rms = float(np.sqrt(np.mean(across[fits] ** 2))) if inliers else limit
        surface, flat = None, 0.0
        if slide > self.config.near * self.longer:
            surface = found.surface
            on = np.maximum(a @ surface, 0.0) * side
            flat = float(np.mean((across < limit) & (np.abs(along - on) < limit + FLAT * on)))
        return Travel(
            found.rotation,
            found.way,
            max(slide, 0.0),
            len(a),
            inliers,
            found.doubt,
            unsure,
            rms,
            surface,
            flat,
        )

    def _jumps(self, guess: FloatArray, turns: _Small) -> FloatArray:
        """The doubt that a turn (after ``guess``) follows the one before."""
        if self.last is None:
            return np.zeros(len(turns))
        change = turns + (_turn(guess) - self.last)
        steady = np.radians(self.config.steady_deg) * self.longer**2
        return np.asarray((change**2).sum(axis=1) / (2 * steady**2), dtype=np.float64)

    def _solve(
        self,
        lines: _Lines,
        moved: FloatArray,
        exact_px: float,
        net: tuple[float, ...],
        surface: FloatArray | None = None,
    ) -> tuple[FloatArray, _Small, _Small]:
        """For every way: how badly the points are explained (twice the log-likelihood lost),
        the turn (axis times radians) that explains them best, and the surface."""
        config, exact = self.config, exact_px * self.pixel
        rays, u = lines.rays, moved.astype(np.float32)
        along = np.einsum("tnk,nk->tn", lines.along, u)
        across = np.einsum("tnk,nk->tn", lines.across, u)
        # Unknown for every way: the turn, and the surface (its normal over its distance).
        solved = np.zeros((len(lines.along), 6), dtype=np.float32)
        if surface is not None:
            solved[:, 3:] = surface
        loose = np.asarray((lines.side * config.slide * self.longer) ** 2, dtype=np.float32)
        easy = 1e-3 * np.eye(6)
        for step, wider in enumerate(net):
            tight = np.float32((exact * wider) ** -2)
            spread = 1.0 / (1.0 / tight + loose)
            turned = (lines.across @ solved[:, :3, None])[:, :, 0]
            q = across + (lines.along @ solved[:, :3, None])[:, :, 0]
            p = along - turned
            # A point may slide more or less than the surface, but not backwards.
            ahead = p > 0
            on = np.maximum(solved[:, 3:] @ rays.T, 0.0) * lines.side
            p = np.where(ahead, p - on, p)
            on_it = ((on > 0) & ahead)[:, :, None] if step or surface is not None else True
            known = np.concatenate([lines.across, lines.slides * on_it], axis=2)
            # Only those clearly off it are taken to stand out: the rest say where it lies.
            missed = p * p
            stands = ahead & (missed * (tight - spread) > np.log(tight / spread))
            trust = np.where(stands, spread, tight)
            off = missed * trust + q * q * tight
            # Most points are followed exactly, some not at all well: a bell curve with fat tails.
            nears = (config.tails + 2.0) / (config.tails + off)
            off = (config.tails + 2.0) * np.log1p(off / config.tails) + np.log(tight / trust)
            fits = nears / (1.0 + np.exp(np.clip((off - config.stray) / 2, -30.0, 30.0)))
            if step == len(net) - 1:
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


def _spread_of(turns: _Small, doubt: FloatArray) -> float:
    """How far apart (radians) the ``turns`` are that are about as likely as the best."""
    likely = np.exp(doubt.min() - doubt)
    likely /= likely.sum()
    apart = np.linalg.norm(turns - likely @ turns, axis=1)
    return float(np.sqrt(likely @ apart**2))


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
