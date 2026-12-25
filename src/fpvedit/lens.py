"""How wide a camera sees, told from its own footage.

The turning read from the picture depends on the lens: through one that sees 150 degrees
across, the picture moves a fifth less for the same turn than through one that sees 120. No
recording says which lens it was, and one pilot's cameras differed by a factor of 1.6.

But a turn moves the edges of a picture otherwise than its middle, and how much otherwise
depends on the width alone; and a roll carries details round in circles unless the picture
was stretched, as many action cameras do to fill a wide screen. So details are followed
through a few dozen fast, sharp turns, and the lens is the one through which each pair of
pictures is a plain turn of the camera. What that makes of the turning measured through the
usual lens is `Lens.reads`.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import load_cache, save_cache
from fpvedit.media import NO_WINDOW, MediaInfo, Tools
from fpvedit.motion import MotionConfig
from fpvedit.seeking import file_seconds

FloatArray = NDArray[np.float64]
GrayFrame = NDArray[np.uint8]

# What the flow reads of a clear turn once the lens is known.
FLOW_READS = 0.93
# ... and of a pitch, a yaw and a roll when it is not: against the gyro on four recordings
# (2026-12-24), at any speed and wherever the picture was read at all.
USUAL_READS = (0.85, 0.94, 0.92)
VERSION = 1  # bump when the answers change (it is part of their cache's keys)
CACHE_NAME = "lenses.json"
WORKERS = 4


@dataclass(frozen=True)
class LensConfig:
    # The moments looked at: read clearly, turning this fast (deg/s), this far apart (s), and
    # so many of each kind: pitching and yawing tell the width, rolling the stretch.
    clear: float = 0.6
    slowest: float = 90.0
    fastest: float = 450.0
    apart_s: float = 0.2
    moments: tuple[int, int, int] = (30, 20, 20)  # pitch, yaw, roll
    width: int = 480
    details: int = 250
    fewest_details: int = 40
    back_px: float = 0.7  # followed there and back, a detail ends this near where it began
    still_px: float = 0.5  # what does not move while the rest does was drawn on the picture
    moving_px: float = 3.0
    near_px: float = 3.0  # a detail further off than this is not a part of the turn
    fewest: int = 20  # pairs of pictures
    widths: tuple[float, float, float] = (70.0, 200.0, 10.0)  # deg across: from, to, steps
    # From the best width on, the width, the bend and the stretch are changed by these steps,
    # then by half of them and so on, while that fits better; within these limits.
    steps: tuple[float, float, float] = (6.0, 0.06, 0.06)
    halvings: int = 3
    most_bend: float = 0.25
    most_stretch: float = 1.5
    most_misfit: float = 0.9
    agree: float = 0.08  # between what the lenses of two halves of the pairs read


@dataclass(frozen=True)
class Lens:
    """The angle from the axis is about proportional to the distance from the centre."""

    width: float = MotionConfig().hfov_deg  # deg from the left edge to the right one
    bend: float = 0.0  # more than 0: the edges take in more than their share
    stretch: float = 1.0  # a round thing is drawn this many times as wide as high
    tall: float = 9 / 16  # the picture's height over its width, black bars left out

    def angle(self, reach: FloatArray) -> FloatArray:
        """Radians from the axis at ``reach`` half widths from the centre."""
        half = np.radians(self.width / 2)
        return np.asarray(half * reach * (1 + self.bend * (reach**2 - 1)), dtype=np.float64)

    def reach(self, angle: FloatArray) -> FloatArray:
        half = np.radians(self.width / 2)
        reach = angle / half
        for _ in range(6):
            slope = half * np.maximum(1 + self.bend * (3 * reach**2 - 1), 0.2)
            reach = reach - (self.angle(reach) - angle) / slope
        return np.asarray(reach, dtype=np.float64)

    def rays(self, points: FloatArray) -> FloatArray:
        """Unit rays for points given in half widths right of and below the centre."""
        flat = points * [1.0, self.stretch]
        reach = np.maximum(np.hypot(flat[:, 0], flat[:, 1]), 1e-9)
        angle = self.angle(reach)
        return np.column_stack([flat * (np.sin(angle) / reach)[:, None], np.cos(angle)])

    def points(self, rays: FloatArray) -> FloatArray:
        flat = np.maximum(np.hypot(rays[:, 0], rays[:, 1]), 1e-9)
        reach = self.reach(np.arctan2(flat, rays[:, 2]))
        round_ones = rays[:, :2] * (reach / flat)[:, None]
        return np.asarray(round_ones / [1.0, self.stretch], dtype=np.float64)

    def reads(self) -> tuple[float, float, float]:
        """The share of a pitch, a yaw and a roll that comes out when this lens's picture is
        measured as if through the usual one."""
        across, down = np.meshgrid(np.linspace(-0.95, 0.95, 25), np.linspace(-0.95, 0.95, 15))
        points = np.column_stack([across.ravel(), down.ravel() * self.tall])
        usual = Lens()
        shares = []
        for axis in range(3):
            turn = np.zeros(3)
            turn[axis] = np.radians(2.0)
            moved = self.points(self.rays(points) @ _turned(turn).T)
            found = _likeliest(usual.rays(points), usual.rays(moved), np.ones(len(points)))
            shares.append(float(_vector(found)[axis] / turn[axis]))
        return shares[0], shares[1], shares[2]


def _turned(vector: FloatArray) -> FloatArray:
    return np.asarray(cv2.Rodrigues(vector)[0], dtype=np.float64)


def _vector(rotation: FloatArray) -> FloatArray:
    return np.asarray(cv2.Rodrigues(rotation)[0], dtype=np.float64).ravel()


def _likeliest(a: FloatArray, b: FloatArray, weights: FloatArray) -> FloatArray:
    """The rotation R with b ~ R a."""
    u, _, vt = np.linalg.svd((a * weights[:, None]).T @ b)
    sign = float(np.sign(np.linalg.det(vt.T @ u.T)))
    return np.asarray(vt.T @ np.diag([1.0, 1.0, sign]) @ u.T, dtype=np.float64)


Pair = tuple[FloatArray, FloatArray]  # where details were, and where they went (half widths)


def misfit(pairs: Sequence[Pair], lens: Lens, near: float) -> float:
    """How badly ``pairs`` are plain turns seen through ``lens``: 0 is exactly, 1 not at all.
    Details further off than ``near`` (half widths) count as lost, however far."""
    total = 0.0
    for start, end in pairs:
        a, b = lens.rays(start), lens.rays(end)
        weights = np.ones(len(a))
        for step in range(6):
            rotation = _likeliest(a, b, weights)
            off = np.linalg.norm(lens.points(a @ rotation.T) - end, axis=1)
            loose = near * max(1.0, 2.0 / (step + 1))
            weights = 1.0 / (1.0 + (off / loose) ** 2) ** 2
        total += float(np.mean(np.minimum(off / near, 1.0) ** 2))
    return total / max(1, len(pairs))


def _widest(pairs: Sequence[Pair], tall: float, config: LensConfig, near: float) -> float | None:
    """The best width of a plain lens; None when it is at an end of the widths tried."""
    widths = np.arange(*config.widths)
    costs = [misfit(pairs, Lens(float(width), tall=tall), near) for width in widths]
    k = int(np.argmin(costs))
    if k in (0, len(widths) - 1):
        return None
    return float(widths[k])


def _refined(pairs: Sequence[Pair], lens: Lens, config: LensConfig, near: float) -> Lens:
    cost = misfit(pairs, lens, near)
    for halving in range(config.halvings + 1):
        better = True
        while better:
            better = False
            for name, step in zip(("width", "bend", "stretch"), config.steps, strict=True):
                for change in (step / 2**halving, -step / 2**halving):
                    other = replace(lens, **{name: getattr(lens, name) + change})
                    if (
                        abs(other.bend) > config.most_bend
                        or not 1 / config.most_stretch <= other.stretch <= config.most_stretch
                        or not config.widths[0] <= other.width <= config.widths[1]
                    ):
                        continue
                    now = misfit(pairs, other, near)
                    if now < cost - 1e-6:
                        lens, cost, better = other, now, True
                        break
    return lens


def fit(
    pairs: Sequence[Pair], tall: float = Lens.tall, config: LensConfig | None = None
) -> Lens | None:
    """The lens ``pairs`` were seen through, in pictures ``tall`` times as high as wide;
    None when they do not tell."""
    config = config or LensConfig()
    if len(pairs) < config.fewest:
        return None
    near = config.near_px / (config.width / 2)
    width = _widest(pairs, tall, config, near)
    if width is None:
        return None
    plain = Lens(width, tall=tall)
    halves = [_refined(pairs[k::2], plain, config, near).reads() for k in range(2)]
    if max(abs(a - b) for a, b in zip(*halves, strict=True)) > config.agree:
        return None
    lens = _refined(pairs, plain, config, near)
    return lens if misfit(pairs, lens, near) <= config.most_misfit else None


# From a recording -----------------------------------------------------------------------


def moments(
    rotation: FloatArray, confidence: FloatArray, fps: float, config: LensConfig | None = None
) -> list[float]:
    """The seconds of the frame pairs worth looking at, the clearest of each kind of turn."""
    config = config or LensConfig()
    turning = np.nan_to_num(rotation)
    speed = np.linalg.norm(turning, axis=1)
    fine = (np.nan_to_num(confidence) >= config.clear) & (speed >= config.slowest)
    fine &= speed <= config.fastest
    share = np.abs(turning) / np.maximum(speed, 1e-9)[:, None]
    picked: list[int] = []
    apart = config.apart_s * fps
    for axis, most in enumerate(config.moments):
        worth = np.where(fine & (share[:, axis] > 0.75), speed * confidence, 0.0)
        some = 0
        for k in np.argsort(-worth):
            if some == most or worth[k] <= 0:
                break
            if all(abs(int(k) - other) >= apart for other in picked):
                picked.append(int(k))
                some += 1
    return sorted(k / fps for k in picked)


def follow(before: GrayFrame, after: GrayFrame, config: LensConfig | None = None) -> Pair | None:
    """Where the details of one picture went in the next."""
    config = config or LensConfig()
    height, width = before.shape
    found = cv2.goodFeaturesToTrack(before, config.details, 0.01, width / 48)
    if found is None or len(found) < config.fewest_details:
        return None
    look: dict[str, Any] = {"winSize": (21, 21), "maxLevel": 4}
    there, seen, _ = cv2.calcOpticalFlowPyrLK(before, after, found, None, **look)  # type: ignore[call-overload]
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, there, None, **look)  # type: ignore[call-overload]
    start = np.asarray(found, dtype=np.float64).reshape(-1, 2)
    end = np.asarray(there, dtype=np.float64).reshape(-1, 2)
    good = (seen.ravel() > 0) & (again.ravel() > 0)
    good &= np.linalg.norm(back.reshape(-1, 2) - start, axis=1) < config.back_px
    good &= ((end >= 0) & (end < [width, height])).all(axis=1)
    moved = np.linalg.norm(end - start, axis=1)
    if good.sum() < config.fewest_details:
        return None
    if np.median(moved[good]) < config.moving_px:
        return None
    good &= moved > config.still_px
    if good.sum() < config.fewest_details:
        return None
    middle = np.array([(width - 1) / 2, (height - 1) / 2])
    return (start[good] - middle) / (width / 2), (end[good] - middle) / (width / 2)


def _grab(tools: Tools, info: MediaInfo, second: float, config: LensConfig) -> list[GrayFrame]:
    """Two pictures that follow each other."""
    height = 2 * round(config.width * info.video.height / max(1, info.video.width) / 2)
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error"),
        *("-ss", f"{file_seconds(info, second):.4f}", "-i", str(info.path)),
        *("-map", f"0:{info.video.index}", "-an", "-sn", "-dn", "-frames:v", "2"),
        *("-vf", f"scale={config.width}:{height}:flags=area"),
        *("-f", "rawvideo", "-pix_fmt", "gray", "-"),
    ]
    try:
        raw = subprocess.run(
            args, capture_output=True, check=False, creationflags=NO_WINDOW, timeout=60
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    size = height * config.width
    return [
        np.frombuffer(raw[k * size : (k + 1) * size], dtype=np.uint8).reshape(height, config.width)
        for k in range(len(raw) // size)
    ]


def _lit(frames: Sequence[GrayFrame]) -> tuple[slice, slice]:
    """The rows and columns that show a picture in any of the ``frames``, not black bars."""
    brightest = np.max(np.stack(frames), axis=0)
    sides = []
    for level in (brightest.mean(axis=1), brightest.mean(axis=0)):
        lit = np.flatnonzero(level > 12)
        whole = len(lit) < len(level) // 3  # too dark to tell
        sides.append(slice(0, len(level)) if whole else slice(int(lit[0]), int(lit[-1]) + 1))
    return sides[0], sides[1]


def pairs_of(
    tools: Tools, info: MediaInfo, seconds: Sequence[float], config: LensConfig | None = None
) -> tuple[list[Pair], float]:
    """The details followed at each of the ``seconds``, and the picture's height over its
    width, the black bars beside it left out."""
    config = config or LensConfig()
    with ThreadPoolExecutor(WORKERS) as pool:
        grabbed = list(pool.map(lambda second: _grab(tools, info, second, config), seconds))
    grabbed = [frames for frames in grabbed if len(frames) == 2]
    if not grabbed:
        return [], Lens.tall
    rows, columns = _lit([frame for frames in grabbed for frame in frames])
    cut = [[np.ascontiguousarray(one[rows, columns]) for one in frames] for frames in grabbed]
    pairs = [follow(before, after, config) for before, after in cut]
    tall = (rows.stop - rows.start) / (columns.stop - columns.start)
    return [pair for pair in pairs if pair is not None], tall


Wanted = tuple[MediaInfo, FloatArray, FloatArray, float]  # its turning, confidence, and fps


def lenses(
    tools: Tools,
    wanted: Sequence[Wanted],
    *,
    cache_dir: Path | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> list[Lens | None]:
    """Each recording's lens, or None where its footage does not tell; kept in ``cache_dir``."""
    path = cache_dir / CACHE_NAME if cache_dir is not None else None
    cache = load_cache(path)
    found: list[Lens | None] = []
    for done, (info, rotation, confidence, fps) in enumerate(wanted):
        stat = info.path.stat()
        key = f"{info.path}|{stat.st_size}|{stat.st_mtime_ns}|v{VERSION}"
        if key not in cache:
            if progress is not None:
                progress("Working out how wide the cameras see", done / len(wanted))
            lens = fit(*pairs_of(tools, info, moments(rotation, confidence, fps)))
            cache[key] = list(astuple(lens)) if lens is not None else None
            save_cache(path, cache)
        row = cache[key]
        found.append(Lens(*row) if isinstance(row, list) and len(row) == 4 else None)
    return found
