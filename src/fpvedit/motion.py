"""Camera motion between consecutive frames: rotation rates, flow speed and approach.

FPV tricks are fast camera rotations (flips peak near 900 deg/s and last 0.1-0.4 s), so
they are only visible when every frame is analysed. Dense optical flow (DIS) is sampled
on a grid of textured points outside the OSD, the points are turned into viewing rays
through the recording's own lens (`lens`, told from its footage), and a robust
rotation-only fit (2-point RANSAC, then Kabsch) gives a first answer for the camera's turn.
Close things also move because the camera flies past them, so turn and travel are then found
together (`travel`), which gives the pitch, yaw and roll rates and the way flown. A snapped
flip moves the picture further between two frames than the flow can follow, so a big turn is
measured again with the second frame first turned back by a guess, which leaves little to find.

An affine fit of the same points gives the expansion rate (divergence): positive while the
camera closes in on something, which is what gap and obstacle passes look like. How the
middle of the picture moves is kept apart: in an orbit the thing circled stays there while
the rest swings past.

Where the footage does not tell the lens, a fisheye of 120 degrees is taken, which fits the
analog flights tested. Degree values scale with it, so later stages compare rates within a
flight or use generous thresholds rather than exact angles.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.travel import Travel, TravelFit

FloatArray = NDArray[np.float64]
GrayFrame = NDArray[np.uint8]
Mask = NDArray[np.bool_]

# Per-pair result columns of `MotionEstimator.__call__`.
PITCH, YAW, ROLL, CONFIDENCE, SPEED, DIVERGENCE, MIDDLE_X, MIDDLE_Y = range(8)
# The way flown, in the camera's axes, as long as things to the side slide by (radians/s).
WAY_X, WAY_Y, WAY_Z = range(8, 11)
# The one surface it flew past, if there was one: the way straight onto it, as long as speed over
# distance (radians/s; NaN none), and the share of the points followed that lie on it.
ONTO_X, ONTO_Y, ONTO_Z, FLAT = range(11, 15)
FIELDS = 15
# What `MotionEstimator` gives beyond these, for `likeliest` to choose from: how badly its answer
# explains what moved, and the same columns and doubt of the other answer (`Travel.other`).
DOUBT = 15
CHOSEN = (PITCH, YAW, ROLL, CONFIDENCE, *range(WAY_X, FLAT + 1), DOUBT)
OTHER = slice(16, 16 + len(CHOSEN))


# The share of a true pitch, yaw and roll that is measured, against the gyro on four
# recordings (2026-12-24), at any speed: through the usual lens, whatever the real one ...
USUAL_READS = (0.85, 0.94, 0.92)
READS = (1.0, 1.0, 1.0)  # ... and through the recording's own
# The sensor is read from the top row to the bottom one, which takes this share of a frame: on
# the same recordings 0.7 to 0.9. A nose-up turn moves the scene down, along with the reading, so
# a point is seen again later than a frame on and has moved further than in one frame. Every
# point's move is measured over its own time.
SHUTTER = 0.8
UNSURE_DEG = 0.6  # a turn this far off either way between two frames is half trusted
# How much the way flown and the turn change from one frame to the next at 60 fps, and how well
# the way is known (over how fast things slide by; radians/s).
WAY_STEADY_DEG = 6.0
WAY_UNSURE = 0.09
TURN_STEADY_DEG = 1.5
NEVER = 1e6  # the doubt of an answer that there isn't
MOST_DOUBT = 25.0  # nothing is ruled out by a single jump (a cut, a frame that repeats)


@dataclass(frozen=True)
class Lens:
    """How a camera's picture maps to directions. ``curve`` is 0 for an equidistant fisheye
    (the distance from the centre is proportional to the angle), towards 1 for a picture that
    keeps straight lines straight, as many action cameras' "linear" one."""

    width: float = 120.0  # deg from the left edge to the right one
    curve: float = 0.0
    stretch: float = 1.0  # a round thing is drawn this many times as wide as high

    def angle(self, reach: FloatArray) -> FloatArray:
        """Radians from the axis at ``reach`` half widths from the centre."""
        half = np.radians(self.width / 2)
        if abs(self.curve) < 1e-3:
            return np.asarray(half * reach, dtype=np.float64)
        bent = abs(self.curve)
        if self.curve > 0:
            return np.asarray(np.arctan(reach * np.tan(bent * half)) / bent, dtype=np.float64)
        inner = np.clip(reach * np.sin(bent * half), -1.0, 1.0)
        return np.asarray(np.arcsin(inner) / bent, dtype=np.float64)

    def reach(self, angle: FloatArray) -> FloatArray:
        half = np.radians(self.width / 2)
        if abs(self.curve) < 1e-3:
            return np.asarray(angle / half, dtype=np.float64)
        bent = abs(self.curve)
        most = 0.499 * np.pi  # past this the picture has no place for it
        turned = np.minimum(bent * angle, most)
        if self.curve > 0:
            return np.asarray(np.tan(turned) / np.tan(bent * half), dtype=np.float64)
        return np.asarray(np.sin(turned) / np.sin(bent * half), dtype=np.float64)

    @property
    def centre(self) -> float:
        """How much larger or smaller the middle of the picture is drawn than all of it on
        average: a turn moves it by this share of what `MotionEstimator` takes a pixel for."""
        return float(np.radians(self.width / 2) / (self.angle(np.array([1e-6]))[0] / 1e-6))

    def rays(self, points: FloatArray) -> FloatArray:
        """Unit rays for points given in half widths right of and below the centre."""
        flat = points * [1.0, self.stretch]
        reach = np.hypot(flat[:, 0], flat[:, 1])
        angle = self.angle(reach)
        middle = self.angle(np.array([1e-6]))[0] / 1e-6
        scale = np.where(reach > 1e-9, np.sin(angle) / np.maximum(reach, 1e-9), middle)
        return np.column_stack([flat * scale[:, None], np.cos(angle)])

    def points(self, rays: FloatArray) -> FloatArray:
        flat = np.maximum(np.hypot(rays[:, 0], rays[:, 1]), 1e-9)
        reach = self.reach(np.arctan2(flat, rays[:, 2]))
        drawn = rays[:, :2] * (reach / flat)[:, None]
        return np.asarray(drawn / [1.0, self.stretch], dtype=np.float64)


@dataclass(frozen=True)
class MotionConfig:
    grid_step: int = 8  # flow sample spacing at 240 px wide (scales with width)
    texture: float = 12.0  # mean |gradient| a cell needs before its flow is trusted
    inlier_px: float = 2.5  # rotation-fit inlier threshold at 240 px wide
    ransac_iterations: int = 100
    min_points: int = 12
    # Every pair is measured with the second frame turned back by a guess, if that moves the
    # picture further than this (px at 240 wide): by the last pair's turn, then by a rough first
    # answer unless this share of the points fits already.
    guided_px: float = 3.0
    good_share: float = 0.8
    # The middle of the picture: this share of its width and of its height, and at least so
    # many textured points in it.
    middle: tuple[float, float] = (0.2, 0.34)
    middle_points: int = 4


class Camera:
    """A `Lens` in pixels of a picture of one size."""

    def __init__(self, width: int, height: int, lens: Lens) -> None:
        self.lens = lens
        self.focal = (width / 2) / (np.radians(lens.width) / 2)  # px per radian, on average
        self.half = width / 2
        self.middle = np.array([(width - 1) / 2, (height - 1) / 2])

    def pixels(self, rays: FloatArray) -> NDArray[np.float32]:
        return np.asarray(self.lens.points(rays) * self.half + self.middle, dtype=np.float32)

    def rays(self, points: NDArray[np.float32]) -> FloatArray:
        return self.lens.rays((points - self.middle) / self.half)


class MotionEstimator:
    """Measures the motion between two consecutive grey frames of one size.

    ``usable`` marks pixels whose flow may be used (False on the OSD, props and borders).
    """

    def __init__(
        self,
        width: int,
        height: int,
        usable: Mask,
        fps: float,
        config: MotionConfig,
        lens: Lens | None = None,
        frame_rate: float | None = None,
    ) -> None:
        """``fps``: the pairs per second that are measured; ``frame_rate``: the recording's."""
        self.config = config
        self.width, self.height = width, height
        self.fps = fps
        self.shutter = SHUTTER * fps / (frame_rate or fps)
        self.camera = Camera(width, height, lens or Lens())
        self.scale = width / 240.0
        self.step = max(4, round(config.grid_step * self.scale))
        self.flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        # A finer flow, twice as exact. Smoothing it over the picture would drag the edges of
        # near things along with what is behind them.
        self.exact_flow = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.exact_flow.setFinestScale(1)
        self.exact_flow.setVariationalRefinementIterations(0)
        # Sample points whose whole cell is usable.
        cell_ok = cv2.erode(usable.astype(np.uint8), np.ones((self.step, self.step), np.uint8))
        ys, xs = np.mgrid[self.step // 2 : height : self.step, self.step // 2 : width : self.step]
        keep = cell_ok[ys, xs] > 0
        self.xs, self.ys = xs[keep], ys[keep]
        self.grid = np.stack([self.xs, self.ys], axis=1).astype(np.float32)
        self.in_middle = (np.abs(self.xs / width - 0.5) <= config.middle[0] / 2) & (
            np.abs(self.ys / height - 0.5) <= config.middle[1] / 2
        )
        self.rng = np.random.default_rng(0)
        self.inlier = config.inlier_px * self.scale / self.camera.focal
        self.guided = config.guided_px * self.scale / self.camera.focal
        # Rays through the middle of every block of 4 by 4 pixels: enough to turn a picture with.
        self.some = (height // 4, width // 4)
        ys, xs = np.mgrid[0 : self.some[0], 0 : self.some[1]] + 0.5
        middles = np.stack([xs.ravel(), ys.ravel()], axis=1) * [
            width / self.some[1],
            height / self.some[0],
        ]
        self.some_rays = self.camera.rays((middles - 0.5).astype(np.float32))
        self.last: Travel | None = None  # the turn between the pair of frames before
        self.travel = TravelFit(self.scale / self.camera.focal, fps)

    def __call__(self, previous: GrayFrame, current: GrayFrame) -> FloatArray:
        """pitch, yaw, roll (deg/s), confidence (0..1), speed (widths/s), divergence (1/s),
        how the middle of the picture moves right and down (deg/s; NaN where it is bare),
        the way flown (`WAY_X`), the surface flown past (`ONTO_X`) and what `likeliest` needs."""
        result = np.full(OTHER.stop, np.nan)
        result[CONFIDENCE] = 0.0
        if len(self.grid) < self.config.min_points:
            return result
        # No initial flow: passing a zero array changes DIS results; the stubs lack None.
        flow = self.flow.calc(previous, current, None)  # type: ignore[call-overload]
        gx = cv2.Sobel(previous, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(previous, cv2.CV_32F, 0, 1, ksize=3)
        texture = cv2.blur(np.abs(gx) + np.abs(gy), (self.step, self.step))
        textured = texture[self.ys, self.xs] > self.config.texture
        moved = flow[self.ys, self.xs]
        result[SPEED] = float(np.median(np.hypot(moved[:, 0], moved[:, 1]))) / self.width * self.fps
        middle = moved[textured & self.in_middle]
        if len(middle) >= self.config.middle_points:
            pixels = np.median(middle, axis=0)
            result[MIDDLE_X : MIDDLE_Y + 1] = np.degrees(pixels / self.camera.focal) * self.fps
        start = self.grid[textured]
        end = start + moved[textured]
        inside = self._inside(end)
        start, end = start[inside], end[inside].astype(np.float32)
        before, self.last = self.last, None
        if len(start) < self.config.min_points:
            self.travel.forget()
            return result
        affine, _ = cv2.estimateAffine2D(
            start, end, method=cv2.RANSAC, ransacReprojThreshold=1.5 * self.scale
        )
        if affine is not None:
            result[DIVERGENCE] = (affine[0, 0] + affine[1, 1] - 2.0) * self.fps
        guesses = [] if before is None else [before.rotation]
        rough = self._turn(*self._over_a_frame(start, self.camera.rays(end)))
        guesses += [] if rough is None else [rough]
        turn: Travel | None = None
        if len(guesses) == 2 and _angle(guesses[0].T @ guesses[1]) < self.guided:
            guesses.pop()  # turning the picture back by either leaves as little to find
        for guess in guesses:
            turn = _better(turn, self._follow(previous, current, self.grid[textured], guess))
            if turn is not None and turn.inliers >= self.config.good_share * turn.points:
                break
        if turn is None:
            self.travel.forget()
            return result
        result[list(CHOSEN)] = self._row(turn)
        if result[CONFIDENCE] > 0.0:
            self.last = turn
            self.travel.keep(turn)
        else:
            self.travel.forget()
        if turn.other is not None:
            result[OTHER] = self._row(turn.other)
        return result

    def _row(self, turn: Travel) -> FloatArray:
        """The columns `CHOSEN` of one answer."""
        # The scene turned by `rotation`, so the camera turned by its inverse. Axes are the
        # camera's x (right), y (down) and z (forward): + pitch is nose up, + yaw is a turn
        # to the right and + roll is a roll to the right.
        rotvec, _ = cv2.Rodrigues(turn.rotation)
        surface, flat = turn.surface, turn.flat
        if surface is None:
            surface, flat = np.full(3, np.nan), np.nan
        return np.concatenate(
            [
                np.degrees(-rotvec.ravel() * self.fps),
                [_confidence(turn)],
                turn.way * turn.slide * self.fps,
                surface * self.fps,
                [flat, turn.doubt],
            ]
        )

    def _inside(self, points: NDArray[np.float32]) -> Mask:
        x, y = points[:, 0], points[:, 1]
        return np.asarray((x >= 0) & (x < self.width) & (y >= 0) & (y < self.height))

    def _over_a_frame(
        self, points: NDArray[np.float32], rays: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """The viewing rays of ``points`` and of where they are one frame later, from the rays
        where they are seen next: rows are read one after the other, so a point that moved down
        was seen later than that."""
        a = self.camera.rays(points)
        later = (self.camera.pixels(rays)[:, 1] - points[:, 1]) / self.height
        b = a + (rays - a) / (1.0 + self.shutter * later)[:, None]
        return a, np.asarray(b / np.linalg.norm(b, axis=1)[:, None], dtype=np.float64)

    def _turn(self, a: FloatArray, b: FloatArray) -> FloatArray | None:
        if len(a) < self.config.min_points:
            return None
        fit = solve_rotation(a, b, self.inlier, self.config.ransac_iterations, self.rng)
        return None if fit is None else fit[0]

    def _follow(
        self,
        previous: GrayFrame,
        current: GrayFrame,
        points: NDArray[np.float32],
        guess: FloatArray,
    ) -> Travel | None:
        """Turn and travel, from how ``points`` move once ``current`` is turned back by
        ``guess``. A small turn is left as it is."""
        turned = _angle(guess) > self.guided
        if turned:
            look = self.camera.pixels(self.some_rays @ guess.T).reshape(*self.some, 2)
            whole = cv2.resize(look, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            across, down = cv2.split(whole)
            back = cv2.remap(
                current, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            current = np.asarray(back, dtype=np.uint8)
        flow = self.exact_flow.calc(previous, current, None)  # type: ignore[call-overload]
        cells = points.astype(np.int64)
        end = (points + flow[cells[:, 1], cells[:, 0]]).astype(np.float32)
        inside = self._inside(end)
        points, rays = points[inside], self.camera.rays(end[inside])
        if turned:
            rays = rays @ guess.T
            seen = self._inside(self.camera.pixels(rays))
            points, rays = points[seen], rays[seen]
        if len(points) < self.config.min_points:
            return None
        return self.travel(*self._over_a_frame(points, rays), guess)


def _angle(rotation: FloatArray) -> float:
    return float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))


def _better(one: Travel | None, other: Travel | None) -> Travel | None:
    if one is None or other is None:
        return one or other
    return other if other.inliers > one.inliers else one


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """Row-wise cross product of (n, 3) arrays (``np.cross`` has a large per-call cost)."""
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def _triads(a: FloatArray, b: FloatArray) -> FloatArray:
    second = _cross(a, b)
    second /= np.sqrt(np.einsum("ij,ij->i", second, second))[:, None] + 1e-12
    third = _cross(a, second)
    return np.stack([a, second, third], axis=-1)


def _kabsch(a: FloatArray, b: FloatArray) -> FloatArray:
    """Rotation R minimising sum |R a - b|^2."""
    u, _, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    return np.asarray(vt.T @ np.diag([1.0, 1.0, sign]) @ u.T, dtype=np.float64)


# A fit is found among the points within this share of the threshold; its last rounds keep
# those within so many middle distances from it, though never closer than the last share.
CORE = 0.5
FIT_ROUNDS = 5
NEAR = 2.0
NEAREST = 0.2


def solve_rotation(
    a: FloatArray, b: FloatArray, threshold: float, iterations: int, rng: np.random.Generator
) -> tuple[FloatArray, int, float] | None:
    """Robust rotation with b ~ R a: (R, how many points agree within ``threshold``, and
    their rms distance in radians)."""
    count = len(a)
    scored = rng.choice(count, 150, replace=False) if count > 150 else np.arange(count)
    # Draw point pairs in batches of 20 (the order the fit has always used), then score
    # every candidate at once; the first candidate with the most hits wins.
    draws = [
        (rng.integers(0, count, 20), rng.integers(0, count, 20))
        for _ in range(max(1, iterations // 20))
    ]
    i = np.concatenate([d[0] for d in draws])
    j = np.concatenate([d[1] for d in draws])
    distinct = (i != j) & (np.einsum("ij,ij->i", a[i], a[j]) < np.cos(np.radians(2.0)))
    i, j = i[distinct], j[distinct]
    if len(i) == 0:
        return None
    candidates = _triads(b[i], b[j]) @ np.transpose(_triads(a[i], a[j]), (0, 2, 1))
    offsets = candidates @ a[scored].T - b[scored].T[None]  # (candidate, axis, point)
    # The nearer a point, the more it counts: with a plain count of those within the threshold,
    # a turn between the true one and none at all won slow turns, as it kept the points that
    # stay still (bare sky, the edges of the OSD, the props) as well.
    near = CORE * threshold
    fits = np.maximum(0.0, 1.0 - (offsets * offsets).sum(axis=1) / near**2).sum(axis=1)
    rotation = candidates[int(np.argmax(fits))]
    for _ in range(FIT_ROUNDS):
        off = np.linalg.norm(a @ rotation.T - b, axis=1)
        inliers = off < near
        if inliers.sum() < 3:
            return None
        rotation = _kabsch(a[inliers], b[inliers])
        near = float(np.clip(NEAR * np.median(off[inliers]), NEAREST * threshold, near))
    off = np.linalg.norm(a @ rotation.T - b, axis=1)
    inliers = off < threshold
    return rotation, int(inliers.sum()), float(np.sqrt(np.mean(off[inliers] ** 2)))


def likeliest(rows: FloatArray, fps: float) -> FloatArray:
    """The rows of `MotionEstimator` with the likelier of the two answers in each, by what comes
    before and after: the way flown changes little from one frame to the next, and so does
    the turn. The less clear the choice, the less the confidence."""
    result = rows[:, :FIELDS].copy()
    answers = np.stack([rows[:, list(CHOSEN)], rows[:, OTHER]], axis=1)
    two = np.isfinite(answers[..., -1])
    doubt = np.where(two, answers[..., -1], NEVER)
    known = two[:, 0]
    if not known.any():
        return result
    turns, ways = np.nan_to_num(answers[..., :3]), np.nan_to_num(answers[..., 4:7])
    slides = np.linalg.norm(ways, axis=2)
    ways = ways / np.maximum(slides, 1e-9)[..., None]
    # Every step from one frame's answer (second axis) to the next one's (third axis).
    carried = _turned_back(ways[:-1], np.radians(turns[:-1]) / fps)
    along = np.clip(np.einsum("nik,njk->nij", carried, ways[1:]), -1.0, 1.0)
    weaker = np.minimum(slides[:-1, :, None], slides[1:, None, :])
    loose = WAY_STEADY_DEG * 60.0 / fps + np.degrees(WAY_UNSURE / np.maximum(weaker, 0.01))
    change = np.linalg.norm(turns[:-1, :, None] - turns[1:, None, :], axis=3) / fps
    steps = np.minimum((np.degrees(np.arccos(along)) / loose) ** 2 / 2, MOST_DOUBT)
    steps += np.minimum((change / (TURN_STEADY_DEG * (60.0 / fps) ** 2)) ** 2 / 2, MOST_DOUBT)
    steps[~(known[:-1] & known[1:])] = 0.0
    doubt[~known] = 0.0
    total = _best_path(doubt, steps) + _best_path(doubt[::-1], steps[::-1].transpose(0, 2, 1))[::-1]
    total -= doubt
    swap = known & (total[:, 1] < total[:, 0])
    result[np.ix_(swap, CHOSEN[:-1])] = rows[swap, OTHER][:, :-1]
    wrong = 1.0 / (1.0 + np.exp(np.minimum(np.abs(total[:, 1] - total[:, 0]), 50.0)))
    between = np.linalg.norm(turns[:, 0] - turns[:, 1], axis=1) / fps
    unsure = np.where(two.all(axis=1), np.sqrt(wrong) * between, 0.0)
    result[:, CONFIDENCE] /= 1.0 + (unsure / UNSURE_DEG) ** 2
    return result


def _best_path(doubt: FloatArray, steps: FloatArray) -> FloatArray:
    """The least doubt of any chain of answers up to and with each one."""
    total = np.empty_like(doubt)
    a, b = doubt[0]
    total[0] = a, b
    for k, ((own_a, own_b), ((aa, ab), (ba, bb))) in enumerate(
        zip(doubt[1:].tolist(), steps.tolist(), strict=True), start=1
    ):
        a, b = own_a + min(a + aa, b + ba), own_b + min(a + ab, b + bb)
        total[k] = a, b
    return total


def _turned_back(ways: FloatArray, turns: FloatArray) -> FloatArray:
    """Directions (n, 2, 3) as seen after the camera turned by ``turns`` (rotation vectors)."""
    angle = np.linalg.norm(turns, axis=2, keepdims=True)
    axis = turns / np.maximum(angle, 1e-9)
    aside = np.cross(ways, axis)  # by the camera's inverse
    level = axis * np.einsum("nik,nik->ni", axis, ways)[..., None]
    return np.asarray(level + (ways - level) * np.cos(angle) + aside * np.sin(angle))


def _confidence(turn: Travel) -> float:
    """0..1: enough points that moved as the rest, a high share of them, and the same turn
    whichever way the camera may have travelled."""
    enough = np.clip((turn.inliers - 8) / 32.0, 0, 1)
    share = np.clip((turn.inliers / turn.points - 0.45) / 0.4, 0, 1)
    sure = 1.0 / (1.0 + (np.degrees(turn.unsure) / UNSURE_DEG) ** 2)
    return float(enough * share * sure)
