"""How wide a camera sees and how its lens draws, told from its own footage.

The turning read from the picture depends on the lens: through one that sees 150 degrees
across, the picture moves a fifth less for the same turn than through one that sees 120; and
an action camera that keeps straight lines straight draws its edges far larger than its
middle, so that through a fisheye half of the picture seems to turn otherwise than the rest.
No recording says which lens it was.

But a turn of the camera moves every detail along by one and the same rotation, and only
through the right lens do the details agree on it. So details are followed through a few
dozen turns all over the recording, and the lens is the one through which each pair of
pictures is most nearly a plain turn. A roll tells whether the picture was stretched, as
some cameras do to fill a wide screen.

A flight at night shows too few details for that. It takes the lens told by other recordings
of the same kind, which are nearly always the same camera's (`remember`, `recall`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.measure import analysis_frame_size
from fpvedit.media import NO_WINDOW, MediaInfo, Tools, output_rate
from fpvedit.motion import Lens
from fpvedit.picture import Area
from fpvedit.seeking import file_seconds

FloatArray = NDArray[np.float64]
GrayFrame = NDArray[np.uint8]

STEEPEST = 80.0  # deg: a straight-line lens draws what is further off out of any picture
WORKERS = 4  # each runs an FFmpeg of its own for a moment


@dataclass(frozen=True)
class LensConfig:
    # The pairs of pictures looked at: one of them every so many seconds, at most so many;
    # the two so far apart in time, for the quad to turn between them.
    every_s: float = 0.5
    most: int = 360
    apart_s: float = 1 / 30
    width: int = 480
    details: int = 250
    fewest_details: int = 40
    back_px: float = 0.7  # followed there and back, a detail ends this near where it began
    still_px: float = 0.5  # what does not move while the rest does was drawn on the picture
    # Of those, the ones that turn at least this far tell, the furthest turned first: the way
    # the quad flies moves the details too, and that counts less the faster it turns. The
    # share of details that go along with the turn is at least this.
    least_deg: float = 1.5
    share: float = 0.4
    used: int = 60
    fewest: int = 20
    near_px: float = 3.0  # a detail further off than this is not a part of the turn
    widths: tuple[float, float, float] = (70.0, 200.0, 10.0)  # deg across: from, to, steps
    kinds: tuple[float, ...] = (0.0, 0.5, 0.95)  # curves tried with every width
    # From the best of those on, the width, the curve and the stretch are changed by these
    # steps, then by half of them and so on, while that fits better; within these limits.
    steps: tuple[float, float, float] = (6.0, 0.2, 0.06)
    halvings: int = 4
    curves: tuple[float, float] = (-0.6, 1.2)
    most_stretch: float = 1.5
    most_misfit: float = 0.9
    agree: float = 0.12  # share by which the angles two halves of the pairs give may differ


def _turned(vector: FloatArray) -> FloatArray:
    return np.asarray(cv2.Rodrigues(vector)[0], dtype=np.float64)


def _likeliest(a: FloatArray, b: FloatArray, weights: FloatArray) -> FloatArray:
    """The rotation R with b ~ R a."""
    u, _, vt = np.linalg.svd((a * weights[:, None]).T @ b)
    sign = float(np.sign(np.linalg.det(vt.T @ u.T)))
    return np.asarray(vt.T @ np.diag([1.0, 1.0, sign]) @ u.T, dtype=np.float64)


Pair = tuple[FloatArray, FloatArray]  # where details were, and where they went (half widths)


def plain_turn(pair: Pair, lens: Lens, near: float) -> tuple[FloatArray, FloatArray]:
    """The rotation most details of ``pair`` agree on through ``lens``, and how far off (half
    widths) each one is from it."""
    start, end = pair
    a, b = lens.rays(start), lens.rays(end)
    weights = np.ones(len(a))
    for step in range(6):
        rotation = _likeliest(a, b, weights)
        off = np.linalg.norm(lens.points(a @ rotation.T) - end, axis=1)
        loose = near * max(1.0, 2.0 / (step + 1))
        weights = 1.0 / (1.0 + (off / loose) ** 2) ** 2
    return rotation, np.asarray(off, dtype=np.float64)


def misfit(pairs: Sequence[Pair], lens: Lens, near: float) -> float:
    """How badly ``pairs`` are plain turns seen through ``lens``: 0 is exactly, 1 not at all.
    Details further off than ``near`` (half widths) count as lost, however far."""
    total = 0.0
    for pair in pairs:
        _, off = plain_turn(pair, lens, near)
        total += float(np.mean(np.minimum(off / near, 1.0) ** 2))
    return total / max(1, len(pairs))


def _nearest(pairs: Sequence[Pair], config: LensConfig, near: float) -> Lens:
    """The best of a few lenses of every kind and width."""
    lenses = [
        Lens(float(width), curve)
        for curve in config.kinds
        for width in np.arange(*config.widths)
        if curve * width / 2 <= STEEPEST
    ]
    return min(lenses, key=lambda lens: misfit(pairs, lens, near))


def _curved(lens: Lens, curve: float) -> Lens:
    """``lens`` with another curve that shows the same half way to the edge, where most of a
    turn is read: the width alone would have to follow every change of the curve."""
    half_way = np.array([0.5])
    low, high = 20.0, min(300.0, 178.0 / max(abs(curve), 1e-3))
    wanted = float(lens.angle(half_way)[0])
    for _ in range(30):
        middle = (low + high) / 2
        if float(replace(lens, width=middle, curve=curve).angle(half_way)[0]) < wanted:
            low = middle
        else:
            high = middle
    return replace(lens, width=(low + high) / 2, curve=curve)


def _refined(pairs: Sequence[Pair], lens: Lens, config: LensConfig, near: float) -> Lens:
    cost = misfit(pairs, lens, near)
    wider, curvier, stretched = config.steps
    for halving in range(config.halvings + 1):
        share = 0.5**halving
        better = True
        while better:
            better = False
            for sign in (share, -share):
                for other in (
                    replace(lens, width=lens.width + sign * wider),
                    _curved(lens, lens.curve + sign * curvier),
                    replace(lens, stretch=lens.stretch + sign * stretched),
                ):
                    if (
                        not config.curves[0] <= other.curve <= config.curves[1]
                        or not 1 / config.most_stretch <= other.stretch <= config.most_stretch
                        or not config.widths[0] <= other.width <= config.widths[1]
                        or abs(other.curve) * other.width / 2 > STEEPEST
                    ):
                        continue
                    now = misfit(pairs, other, near)
                    if now < cost - 1e-6:
                        lens, cost, better = other, now, True
    return lens


def _alike(a: Lens, b: Lens, share: float) -> bool:
    reach = np.array([0.25, 0.5, 0.75])  # where most of a picture's details are
    angles = a.angle(reach), b.angle(reach)
    apart = np.abs(angles[0] / angles[1] - 1.0).max()
    return bool(max(apart, abs(a.stretch / b.stretch - 1.0)) <= share)


def fit(pairs: Sequence[Pair], config: LensConfig | None = None) -> Lens | None:
    """The lens ``pairs`` were seen through; None when they do not tell."""
    config = config or LensConfig()
    if len(pairs) < config.fewest:
        return None
    near = config.near_px / (config.width / 2)
    lens = _refined(pairs, _nearest(pairs, config, near), config, near)
    room = config.widths[2] / 2
    inside = config.widths[0] + room <= lens.width <= config.widths[1] - room
    if not inside or misfit(pairs, lens, near) > config.most_misfit:
        return None
    one, other = (_refined(pairs[k::2], lens, config, near) for k in range(2))
    return lens if _alike(one, other, config.agree) else None


# From a recording -----------------------------------------------------------------------


def follow(before: GrayFrame, after: GrayFrame, config: LensConfig | None = None) -> Pair | None:
    """Where the details of one picture went in the other."""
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
    good &= np.linalg.norm(end - start, axis=1) > config.still_px
    if good.sum() < config.fewest_details:
        return None
    middle = np.array([(width - 1) / 2, (height - 1) / 2])
    return (start[good] - middle) / (width / 2), (end[good] - middle) / (width / 2)


def telling(pairs: Sequence[Pair], config: LensConfig | None = None) -> list[Pair]:
    """The pairs that are clear turns of the camera, the furthest turned first."""
    config = config or LensConfig()
    near = 2 * config.near_px / (config.width / 2)  # the lens is not known yet
    found = []
    for k, pair in enumerate(pairs):
        turns = [plain_turn(pair, lens, near) for lens in (Lens(), Lens(105.0, 0.95))]
        rotation, off = max(turns, key=lambda turn: float(np.mean(turn[1] < near)))
        angle = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
        if angle >= config.least_deg and np.mean(off < near) >= config.share:
            found.append((-angle, k))
    return [pairs[k] for _, k in sorted(found)[: config.used]]


def _grab(
    tools: Tools, info: MediaInfo, area: Area, second: float, config: LensConfig
) -> list[GrayFrame]:
    """The picture (its ``area``) at a moment, and the one a little later."""
    across, down = analysis_frame_size(info, area, 360)
    height = 2 * round(config.width * down / across / 2)
    later = max(1, round(config.apart_s * float(output_rate(info))))
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error"),
        *("-ss", f"{file_seconds(info, second):.4f}", "-i", str(info.path)),
        *("-map", f"0:{info.video.index}", "-an", "-sn", "-dn", "-frames:v", str(later + 1)),
        *("-vf", f"{area.crop_filter},scale={config.width}:{height}:flags=area"),
        *("-f", "rawvideo", "-pix_fmt", "gray", "-"),
    ]
    try:
        raw = subprocess.run(
            args, capture_output=True, check=False, creationflags=NO_WINDOW, timeout=60
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    size = height * config.width
    if len(raw) < (later + 1) * size:
        return []
    frames = np.frombuffer(raw[: (later + 1) * size], dtype=np.uint8)
    return [frames.reshape(-1, height, config.width)[k] for k in (0, later)]


def lens_of(
    tools: Tools,
    info: MediaInfo,
    area: Area,
    *,
    progress: Callable[[float], None] | None = None,
    config: LensConfig | None = None,
) -> Lens | None:
    """The lens of a recording whose picture is in ``area``, or None where it does not tell."""
    config = config or LensConfig()
    lasts = info.duration or 0.0
    count = min(config.most, int(lasts / config.every_s))
    if count < 2 * config.fewest:
        return None
    edges = np.linspace(0.0, lasts, count + 1)
    seconds = [(a + b) / 2 for a, b in pairwise(edges)]

    def one(second: float) -> Pair | None:
        frames = _grab(tools, info, area, second, config)
        return follow(frames[0], frames[1], config) if len(frames) == 2 else None

    pairs = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for done, pair in enumerate(pool.map(one, seconds), 1):
            if pair is not None:
                pairs.append(pair)
            if progress is not None and done % 8 == 0:
                progress(done / count)
    return fit(telling(pairs, config), config)


# From other recordings ------------------------------------------------------------------


def _camera(info: MediaInfo, area: Area) -> str:
    """What recordings of one camera have in common: their size and their picture's shape."""
    shape = round(100 * area.width / max(1, area.height))
    return f"{info.video.width}x{info.video.height}-{shape}"


def remember(folder: Path, info: MediaInfo, area: Area, lens: Lens) -> None:
    """Keep the lens a recording told, a file for each (many are measured side by side)."""
    which = hashlib.sha256(f"{info.path.name}|{info.path.stat().st_size}".encode()).hexdigest()
    path = folder / f"{_camera(info, area)}.{which[:12]}.lens.json"
    with contextlib.suppress(OSError):  # an unwritable folder only costs the others theirs
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(astuple(lens)), encoding="utf-8")


def recall(folder: Path, info: MediaInfo, area: Area) -> Lens | None:
    """The middle one of the lenses that recordings like this one told; None without any."""
    known = []
    for path in sorted(folder.glob(f"{_camera(info, area)}.*.lens.json")):
        with contextlib.suppress(OSError, ValueError, TypeError):
            width, curve, stretch = json.loads(path.read_text(encoding="utf-8"))
            known.append(Lens(float(width), float(curve), float(stretch)))
    known.sort(key=lambda lens: float(lens.angle(np.array([0.5]))[0]))
    return known[len(known) // 2] if known else None
