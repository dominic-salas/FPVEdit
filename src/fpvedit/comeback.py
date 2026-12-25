"""The view before a fast turn compared with the view after it.

A fast turn smears the picture, so following it from frame to frame reads it short: a yaw
spin of 360 degrees may read 240. But the quad seldom goes far in that second, and a trick
that goes all the way round comes back to the scene it left. So the sharpest pictures just
before and just after each turn are compared: where the same details are found again, how
they moved says how the camera is turned now against before, however little was seen in
between. Whole turns do not show in that; the track takes the likeliest number of them
(`trickreader.track.returned`).

Many views look alike, so a match counts only when enough details agree on one turn and
several pairs of pictures say the same.
"""

from __future__ import annotations

import itertools
import math
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import load_cache, save_cache
from fpvedit.lens import Lens
from fpvedit.media import NO_WINDOW, MediaInfo, Tools
from fpvedit.motion import solve_rotation
from fpvedit.osd import glyph_pixels
from fpvedit.seeking import file_seconds
from fpvedit.trickreader.strokes import Stroke
from fpvedit.trickreader.track import SameScene

FloatArray = NDArray[np.float64]
GrayFrame = NDArray[np.uint8]

VERSION = 1  # bump when the answers change (it is part of their cache's keys)
CACHE_NAME = "comebacks.json"
WORKERS = 4  # each runs an FFmpeg of its own for a moment


@dataclass(frozen=True)
class ComebackConfig:
    # Turns worth checking: at least this far (deg), this fast at their peak (deg/s), and
    # over within this long (s); tricks of several turns in one go are checked whole too.
    degrees: float = 150.0
    peak: float = 250.0
    seconds: float = 2.4
    joined_s: float = 0.12
    # The pictures: this far (s) before and after the turn, and this far into it, at this
    # rate and width; the sharpest few of each side are compared.
    around_s: float = 0.3
    into_s: float = 0.07
    fps: float = 30.0
    width: int = 640
    sharpest: int = 3
    details: int = 1500
    alike: float = 0.8  # a detail's best match is at least this much nearer than its next
    apart_deg: float = 4.0  # details on one turn agree within this (they are not all far)
    # Burned into the picture, a detail stays in its place; scenery is seldom back within
    # this many px, so what hardly moved is left out.
    still_px: float = 3.0
    # Believed with this many details and share of them, and this many pairs that agree
    # (within `agree_deg`); fewer details need more pairs.
    enough: int = 10
    share: float = 0.26
    pairs: int = 2
    few: int = 7
    few_pairs: int = 4
    agree_deg: float = 20.0
    unsure: float = 5.0  # deg: a match is this good


@dataclass(frozen=True)
class Turn:
    start: float  # s
    end: float


def turns_to_check(strokes: Sequence[Stroke], config: ComebackConfig | None = None) -> list[Turn]:
    """The fast turns, and the runs of turns with no calm between them, longest first."""
    config = config or ComebackConfig()
    runs: list[list[Stroke]] = []
    for stroke in strokes:
        if runs and stroke.start - runs[-1][-1].end <= config.joined_s:
            runs[-1].append(stroke)
        else:
            runs.append([stroke])
    found = {
        (part[0].start, part[-1].end)
        for run in runs
        for a, b in itertools.combinations(range(len(run) + 1), 2)
        for part in [run[a:b]]
        if (b - a == 1 or b - a == len(run))
        and part[-1].end - part[0].start <= config.seconds
        and sum(s.degrees for s in part) >= config.degrees
        and max(s.peak for s in part) >= config.peak
    }
    return [Turn(a, b) for a, b in sorted(found, key=lambda one: (one[0] - one[1], one[0]))]


def _grab(tools: Tools, info: MediaInfo, start: float, end: float, config: ComebackConfig) -> Any:
    """Gray pictures from ``start`` to ``end`` s, the black bars beside them cut off."""
    height = 2 * round(config.width * info.video.height / max(1, info.video.width) / 2)
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error"),
        *("-ss", f"{file_seconds(info, start):.3f}", "-t", f"{end - start:.3f}"),
        *("-i", str(info.path), "-map", f"0:{info.video.index}", "-an", "-sn", "-dn"),
        *("-vf", f"fps={config.fps:g},scale={config.width}:{height}"),
        *("-f", "rawvideo", "-pix_fmt", "gray", "-"),
    ]
    try:
        raw = subprocess.run(
            args, capture_output=True, check=False, creationflags=NO_WINDOW, timeout=60
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    count = len(raw) // (height * config.width)
    flat = np.frombuffer(raw[: count * height * config.width], dtype=np.uint8)
    frames = flat.reshape(count, height, config.width)
    if count == 0:
        return []
    lit = np.flatnonzero(frames.max(axis=0).mean(axis=0) > 12)
    if len(lit) < config.width // 4:
        return []
    return [np.ascontiguousarray(f[:, lit[0] : lit[-1] + 1]) for f in frames]


Details = tuple[NDArray[np.float32], Any]  # where each is, and what it looks like (or None)


def _details(frame: GrayFrame, config: ComebackConfig) -> Details:
    finder = cv2.SIFT.create(config.details, contrastThreshold=0.01)
    osd = cv2.dilate(glyph_pixels(frame).astype(np.uint8), np.ones((7, 7), np.uint8))
    points, looks = finder.detectAndCompute(frame, np.asarray(1 - osd, np.uint8))
    at = np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
    return at, looks


def _matched(
    a: Details, b: Details, size: tuple[int, int], lens: Lens | None, config: ComebackConfig
) -> tuple[int, int, FloatArray] | None:
    """(details that agree, details matched, the turn of the scene) between two pictures."""
    if a[1] is None or b[1] is None or min(len(a[0]), len(b[0])) < config.few:
        return None
    pairs = [
        (near.queryIdx, near.trainIdx)
        for near, next_ in (m for m in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if len(m) == 2)
        if near.distance < config.alike * next_.distance
    ]
    kept = [(i, j) for i, j in pairs if float(np.hypot(*(a[0][i] - b[0][j]))) > config.still_px]
    if len(kept) < config.few:
        return None
    height, width = size
    # The lens's width is that of the whole picture, bars and all.
    half = (width if lens is None else config.width) / 2
    first, second = (
        (lens or Lens()).rays((points.astype(np.float64) - [width / 2, height / 2]) / half)
        for points in (a[0][[i for i, _ in kept]], b[0][[j for _, j in kept]])
    )
    fit = solve_rotation(
        first, second, math.radians(config.apart_deg), 400, np.random.default_rng(0)
    )
    return None if fit is None else (fit[1], len(kept), fit[0])


def _angle(rotation: FloatArray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


def compare(
    before: Sequence[tuple[float, GrayFrame]],
    after: Sequence[tuple[float, GrayFrame]],
    lens: Lens | None = None,
    config: ComebackConfig | None = None,
) -> SameScene | None:
    """How the camera turned from the pictures ``before`` a turn to those ``after`` it
    ((s, picture) each, through ``lens``); None when they do not clearly show the same scene."""
    config = config or ComebackConfig()

    def sharp(given: Sequence[tuple[float, GrayFrame]]) -> list[tuple[float, GrayFrame, Details]]:
        order = sorted(given, key=lambda one: -float(cv2.Laplacian(one[1], cv2.CV_32F).var()))
        return [(t, f, _details(f, config)) for t, f in order[: config.sharpest]]

    found = [
        (*match, a[0], b[0])
        for a, b in itertools.product(sharp(before), sharp(after))
        for match in [_matched(a[2], b[2], a[1].shape[:2], lens, config)]
        if match is not None
    ]
    if not found:
        return None
    agreed, matched, turn, start, end = max(found, key=lambda one: one[0])
    pairs = sum(_angle(other[2].T @ turn) <= config.agree_deg for other in found if other[0] >= 5)
    many = agreed >= config.enough and pairs >= config.pairs
    several = agreed >= config.few and pairs >= config.few_pairs
    if agreed < config.share * matched or not (many or several):
        return None
    x, y, z = np.degrees(cv2.Rodrigues(turn)[0].ravel())
    return SameScene(start, end, (float(x), float(y), float(z)), config.unsure)


def find(
    tools: Tools,
    info: MediaInfo,
    turn: Turn,
    lens: Lens | None = None,
    config: ComebackConfig | None = None,
) -> SameScene | None:
    """`compare` for one turn of a recording."""
    config = config or ComebackConfig()
    first = max(0.0, turn.start - config.around_s)
    frames = _grab(tools, info, first, turn.end + config.around_s, config)
    timed = [(first + k / config.fps, frame) for k, frame in enumerate(frames)]
    before = [one for one in timed if one[0] <= turn.start + config.into_s]
    after = [one for one in timed if one[0] >= turn.end - config.into_s]
    return compare(before, after, lens, config)


def _key(info: MediaInfo, turn: Turn, lens: Lens | None) -> str:
    stat = info.path.stat()
    seen = "" if lens is None else f"|{lens.width:.1f}|{lens.bend:.3f}|{lens.stretch:.3f}"
    span = f"{turn.start:.2f}|{turn.end:.2f}"
    return f"{info.path}|{stat.st_size}|{stat.st_mtime_ns}|{span}{seen}|v{VERSION}"


def find_all(
    tools: Tools,
    wanted: Sequence[tuple[MediaInfo, Sequence[Turn], Lens | None]],
    *,
    cache_dir: Path | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> list[list[SameScene]]:
    """The turns of each recording (seen through its lens, if known) whose views before and
    after show the same scene. The answers, "none" too, are cached in ``cache_dir``."""
    path = cache_dir / CACHE_NAME if cache_dir is not None else None
    cache = load_cache(path)
    todo = {_key(info, t, lens): (info, t, lens) for info, turns, lens in wanted for t in turns}
    todo = {key: one for key, one in todo.items() if key not in cache}
    if todo:
        with ThreadPoolExecutor(WORKERS) as pool:
            answers = pool.map(lambda one: find(tools, *one), todo.values())
            for done, (key, scene) in enumerate(zip(todo, answers, strict=True), 1):
                cache[key] = (
                    [scene.start, scene.end, *scene.turned, scene.unsure] if scene else None
                )
                if progress is not None:
                    progress("Comparing the views around the tricks", done / len(todo))
                if done % 50 == 0:
                    save_cache(path, cache)  # a cancelled run keeps what it found
        save_cache(path, cache)
    return [
        [
            SameScene(row[0], row[1], (row[2], row[3], row[4]), row[5])
            for t in turns
            for row in [cache.get(_key(info, t, lens))]
            if isinstance(row, list) and len(row) == 6
        ]
        for info, turns, lens in wanted
    ]
