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
import math
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.measure import DecodeReport, Pairs, analysis_frame_size, decode_frames
from fpvedit.media import MediaInfo, Tools, output_rate
from fpvedit.motion import Lens
from fpvedit.picture import Area

FloatArray = NDArray[np.float64]
GrayFrame = NDArray[np.uint8]

WORKERS = 4  # threads that follow the details of a pair
STEEPEST = 80.0  # deg: a straight-line lens draws what is further off out of any picture


@dataclass(frozen=True)
class LensConfig:
    # The pairs of pictures looked at: one of them every so many seconds, at most so many;
    # the two so far apart in time, for the quad to turn between them. With one in 0.5 s the
    # lens differed by 3% with the moments that happened to be picked, now by 1%.
    every_s: float = 0.1
    most: int = 1800
    apart_s: float = 1 / 30
    least_s: float = 20.0  # a shorter recording does not tell
    width: int = 480
    details: int = 250
    fewest_details: int = 40
    kept: int = (
        80  # details of a pair the lens is fitted to: more pairs tell more than more details
    )
    back_px: float = 0.7  # followed there and back, a detail ends this near where it began
    still_px: float = 0.5  # what does not move while the rest does was drawn on the picture
    # Of those, the ones that turn at least this far tell, the furthest turned first: the way
    # the quad flies moves the details too, and that counts less the faster it turns. The
    # share of details that go along with the turn is at least this.
    least_deg: float = 1.5
    share: float = 0.4
    used: int = 120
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


Pair = tuple[FloatArray, FloatArray]  # where details were, and where they went (half widths)


@dataclass(frozen=True)
class _Row:
    """Pairs one behind the other, to be worked on all at once."""

    start: FloatArray
    end: FloatArray
    first: NDArray[np.int64]  # where each pair begins
    which: NDArray[np.int64]  # the pair each detail is of

    @classmethod
    def of(cls, pairs: Sequence[Pair]) -> _Row:
        sizes = [len(start) for start, _ in pairs]
        first = np.cumsum([0, *sizes[:-1]])
        which = np.repeat(np.arange(len(pairs)), sizes)
        return cls(
            np.concatenate([start for start, _ in pairs]),
            np.concatenate([end for _, end in pairs]),
            np.asarray(first, dtype=np.int64),
            np.asarray(which, dtype=np.int64),
        )

    def mean(self, values: FloatArray) -> FloatArray:
        """The mean of ``values`` (one a detail) of each pair."""
        return np.asarray(np.add.reduceat(values, self.first) / np.bincount(self.which))


def plain_turns(row: _Row, lens: Lens, near: float) -> tuple[FloatArray, FloatArray]:
    """The rotation most details of each pair agree on through ``lens``, and how far off (half
    widths) each detail is from its pair's."""
    a, b = lens.rays(row.start), lens.rays(row.end)
    each = a[:, :, None] * b[:, None, :]
    weights = np.ones(len(a))
    for step in range(6):
        # The rotation R with b ~ R a, for every pair.
        u, _, vt = np.linalg.svd(np.add.reduceat(each * weights[:, None, None], row.first))
        vt[:, 2] *= np.sign(np.linalg.det(vt) * np.linalg.det(u))[:, None]
        rotation = (u @ vt).transpose(0, 2, 1)
        there = np.einsum("nij,nj->ni", rotation[row.which], a)
        off = np.linalg.norm(lens.points(there) - row.end, axis=1)
        loose = near * max(1.0, 2.0 / (step + 1))
        weights = 1.0 / (1.0 + (off / loose) ** 2) ** 2
    return rotation, np.asarray(off, dtype=np.float64)


def misfit(pairs: Sequence[Pair] | _Row, lens: Lens, near: float) -> float:
    """How badly ``pairs`` are plain turns seen through ``lens``: 0 is exactly, 1 not at all.
    Details further off than ``near`` (half widths) count as lost, however far."""
    row = pairs if isinstance(pairs, _Row) else _Row.of(pairs)
    _, off = plain_turns(row, lens, near)
    return float(row.mean(np.minimum(off / near, 1.0) ** 2).mean())


def _nearest(row: _Row, config: LensConfig, near: float) -> Lens:
    """The best of a few lenses of every kind and width."""
    lenses = [
        Lens(float(width), curve)
        for curve in config.kinds
        for width in np.arange(*config.widths)
        if curve * width / 2 <= STEEPEST
    ]
    return min(lenses, key=lambda lens: misfit(row, lens, near))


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


def _refined(row: _Row, lens: Lens, config: LensConfig, near: float) -> Lens:
    cost = misfit(row, lens, near)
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
                    now = misfit(row, other, near)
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
    row = _Row.of(pairs)
    lens = _refined(row, _nearest(row, config, near), config, near)
    room = config.widths[2] / 2
    inside = config.widths[0] + room <= lens.width <= config.widths[1] - room
    if not inside or misfit(row, lens, near) > config.most_misfit:
        return None
    one, other = (_refined(_Row.of(pairs[k::2]), lens, config, near) for k in range(2))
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
    which = np.flatnonzero(good)
    if len(which) > config.kept:
        which = which[np.linspace(0, len(which) - 1, config.kept).astype(np.int64)]
    middle = np.array([(width - 1) / 2, (height - 1) / 2])
    return (start[which] - middle) / (width / 2), (end[which] - middle) / (width / 2)


def telling(pairs: Sequence[Pair], config: LensConfig | None = None) -> list[Pair]:
    """The pairs that are clear turns of the camera, the furthest turned first."""
    config = config or LensConfig()
    if not pairs:
        return []
    near = 2 * config.near_px / (config.width / 2)  # the lens is not known yet
    row = _Row.of(pairs)
    angles, shares = [], []
    for lens in (Lens(), Lens(105.0, 0.95)):
        rotation, off = plain_turns(row, lens, near)
        cosine = (np.trace(rotation, axis1=1, axis2=2) - 1) / 2
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        shares.append(row.mean((off < near).astype(np.float64)))
    better = np.argmax(shares, axis=0)
    angle, share = (np.take_along_axis(np.array(v), better[None], 0)[0] for v in (angles, shares))
    clear = np.flatnonzero((angle >= config.least_deg) & (share >= config.share))
    return [pairs[k] for k in clear[np.argsort(-angle[clear], kind="stable")][: config.used]]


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
    fps = float(output_rate(info))
    total = round(fps * (info.duration or 0.0))
    later = max(1, round(config.apart_s * fps))
    step = max(later + 1, round(config.every_s * fps), math.ceil(total / config.most))
    count = total // step
    if total < config.least_s * fps or count < 2 * config.fewest:
        return None
    across, down = analysis_frame_size(info, area, 360)
    size = config.width, 2 * round(config.width * down / across / 2)
    which = Pairs(step, (step - later) // 2, later)
    # One run through the whole recording: opening it anew for every pair took longer than
    # everything else on a 4K one.
    pairs: list[Pair] = []
    waiting: deque[Future[Pair | None]] = deque()
    before: GrayFrame | None = None

    def collect(room: int) -> None:
        while len(waiting) > room:
            pair = waiting.popleft().result()
            if pair is not None:
                pairs.append(pair)

    with (
        ThreadPoolExecutor(WORKERS) as pool,
        closing(decode_frames(tools, info, area, size, fps, DecodeReport(), which)) as frames,
    ):
        for seen, frame in enumerate(frames, 1):
            if before is None:
                before = frame
                continue
            waiting.append(pool.submit(follow, before, frame, config))
            before = None
            collect(4 * WORKERS)  # so that only a few pictures are kept
            if progress is not None and seen % 32 == 0:
                progress(min(1.0, seen / (2 * count)))
        collect(0)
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
