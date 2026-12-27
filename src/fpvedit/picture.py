"""Find the part of the frame that shows the flight: the active picture and the OSD mask.

Goggle DVRs often record a 4:3 picture pillarboxed inside 16:9, and burn the flight
controller's on-screen display (OSD: timers, voltage, warnings) into the image. Black
bars halve measured motion, and OSD text is static high-contrast detail that makes a
moving scene look still, so analysis crops the bars and ignores the OSD.

Both are estimated from a few frames spread over the whole recording. Only keyframes
are decoded for this: they are intra-coded, so they are clean even in HEVC MPEG-TS
files whose frames right after a seek decode as grey garbage, and decoding them is
cheap. Large indexed files (an action camera's 4K MP4) are sampled by seeking straight
to each keyframe instead: reading the whole file just for its keyframes took longer than
measuring it, and over a network drive it showed as analysis stuck at 0 %.
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.media import NO_WINDOW, MediaInfo, Tools

GrayFrame = NDArray[np.uint8]
BoolMask = NDArray[np.bool_]

SAMPLE_FRAMES = 24
MIN_FRAMES = 6
# Sample frames of larger recordings are scaled down while decoding: finding bars and the
# OSD needs no more detail, and a 4K grey frame is 8 MB to pipe, store and crop.
SAMPLE_MAX_WIDTH = 1920
# Recordings larger than this, in a container with an index (MP4, MOV), are sampled by
# seeking; smaller ones and MPEG-TS (no index, frames after a seek can be garbage) are read.
SEEK_PIXELS = 1920 * 1080
SEEK_CONTAINERS = frozenset({"mov", "mp4"})
SEEK_AT_ONCE = 8  # FFmpeg runs at a time while seeking for samples


@dataclass(frozen=True)
class Area:
    """A rectangle in decoded (post-rotation) pixels."""

    x: int
    y: int
    width: int
    height: int

    @property
    def crop_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"


@dataclass(frozen=True)
class PictureConfig:
    # A column/row belongs to the picture if, in most frames, it is clearly brighter than
    # the bars or carries noise (analog video is never perfectly flat).
    level_above_black: float = 8.0
    noise_std: float = 2.0
    min_active_fraction: float = 0.5  # of the frame, per axis; otherwise keep it all
    edge_inset_fraction: float = 0.004  # skip the soft transition into the bars
    # OSD glyphs: bright strokes with a dark outline, present in most sampled frames.
    glyph_level: int = 170
    glyph_outline: int = 90
    glyph_presence: float = 0.3
    # Other burned-in overlays (frame arms, logos): unchanging and detailed.
    static_stability: float = 0.8
    static_change: int = 10
    static_edge: int = 25
    max_overlay_box: float = 0.02  # larger static regions are scenery, not overlay


def decoded_size(info: MediaInfo) -> tuple[int, int]:
    width, height = info.video.width, info.video.height
    return (height, width) if info.video.rotation % 180 == 90 else (width, height)


def sample_size(info: MediaInfo, max_width: int | None = SAMPLE_MAX_WIDTH) -> tuple[int, int]:
    """The size of `sample_frames`' frames: the decoded size, or smaller if wider than
    ``max_width`` (the aspect ratio is kept)."""
    width, height = decoded_size(info)
    if max_width is None or width <= max_width:
        return width, height
    return max_width - max_width % 2, max(2, round(height * max_width / width / 2) * 2)


def scale_area(area: Area, source: tuple[int, int], target: tuple[int, int]) -> Area:
    """``area`` of a ``source``-sized frame, as the same part of a ``target``-sized one
    (even offsets and sizes, for FFmpeg)."""
    if source == target:
        return area
    fx, fy = target[0] / source[0], target[1] / source[1]
    x0, y0 = round(area.x * fx), round(area.y * fy)
    x1, y1 = round((area.x + area.width) * fx), round((area.y + area.height) * fy)
    x0, y0 = x0 + x0 % 2, y0 + y0 % 2
    x1, y1 = min(x1 - (x1 - x0) % 2, target[0]), min(y1 - (y1 - y0) % 2, target[1])
    return Area(x0, y0, max(2, x1 - x0), max(2, y1 - y0))


def sample_frames(
    tools: Tools,
    info: MediaInfo,
    count: int = SAMPLE_FRAMES,
    max_width: int | None = SAMPLE_MAX_WIDTH,
) -> list[GrayFrame]:
    """Up to ``count`` grey frames spread over the recording, at full resolution or at
    most ``max_width`` wide (`sample_size`).

    Keyframes only, unless the file has too few of them (long-GOP or intra-refresh
    streams); then every frame is decoded once and frames are picked by time.
    """
    duration = info.duration or 0.0
    if seeks_for_samples(info) and duration > 0:
        frames = _seek_grab(tools, info, count, max_width)
        if len(frames) >= min(MIN_FRAMES, count):
            return frames[:count]
    step = max(duration / count, 0.5) if duration > 0 else 1.0
    frames = _grab(tools, info, step, max_width, keyframes_only=True)
    if len(frames) < min(MIN_FRAMES, count) and duration > step * MIN_FRAMES:
        frames = _grab(tools, info, step, max_width, keyframes_only=False)
    return frames[:count]


def seeks_for_samples(info: MediaInfo) -> bool:
    """Whether `sample_frames` seeks to its frames instead of reading the whole file."""
    large = info.video.width * info.video.height > SEEK_PIXELS
    return large and bool(SEEK_CONTAINERS & set(info.format_name.split(",")))


def _seek_grab(tools: Tools, info: MediaInfo, count: int, max_width: int | None) -> list[GrayFrame]:
    """One keyframe near each of ``count`` evenly spaced times, each found by seeking."""
    duration = info.duration or 0.0
    times = [duration * (k + 0.5) / count for k in range(count)]
    with ThreadPoolExecutor(SEEK_AT_ONCE) as pool:
        found = list(pool.map(lambda at: _keyframe_at(tools, info, at, max_width), times))
    return [frame for frame in found if frame is not None and float(frame.std()) > 3.0]


def _keyframe_at(
    tools: Tools, info: MediaInfo, at: float, max_width: int | None
) -> GrayFrame | None:
    """The keyframe at or before ``at`` seconds, grey, at `sample_size`; None if none."""
    width, height = sample_size(info, max_width)
    shrink = f"scale={width}:{height}:flags=area," if (width, height) != decoded_size(info) else ""
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "quiet"),
        *("-noaccurate_seek", "-ss", f"{at:.3f}", "-skip_frame", "nokey", "-i", str(info.path)),
        *("-map", f"0:{info.video.index}", "-an", "-sn", "-dn", "-frames:v", "1"),
        *("-vf", f"{shrink}format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"),
    ]
    raw = subprocess.run(args, capture_output=True, check=False, creationflags=NO_WINDOW).stdout
    if len(raw) < width * height:
        return None
    return np.frombuffer(raw[: width * height], dtype=np.uint8).reshape(height, width)


def _grab(
    tools: Tools, info: MediaInfo, step: float, max_width: int | None, *, keyframes_only: bool
) -> list[GrayFrame]:
    width, height = sample_size(info, max_width)
    full = decoded_size(info)
    pick = f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{step:.3f})'"
    shrink = f",scale={width}:{height}:flags=area" if (width, height) != full else ""
    args = [tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "quiet"]
    if keyframes_only:
        args += ["-skip_frame", "nokey"]
    args += [
        *("-i", str(info.path), "-map", f"0:{info.video.index}", "-an", "-sn", "-dn"),
        *("-vf", f"{pick}{shrink},format=gray", "-fps_mode", "passthrough"),
        *("-f", "rawvideo", "-pix_fmt", "gray", "-"),
    ]
    # Errors are not fatal here: a damaged recording simply yields fewer frames, and
    # the main analysis pass reports decoding problems.
    raw = subprocess.run(args, capture_output=True, check=False, creationflags=NO_WINDOW).stdout
    size = width * height
    usable = len(raw) // size
    frames = np.frombuffer(raw[: usable * size], dtype=np.uint8).reshape(usable, height, width)
    return [frame for frame in frames if float(frame.std()) > 3.0]  # drop blank/grey frames


def detect_active_area(
    frames: list[GrayFrame], full: tuple[int, int], config: PictureConfig | None = None
) -> Area:
    """Bounding box of the picture inside black bars; the whole frame if unsure."""
    config = config or PictureConfig()
    width, height = full
    whole = Area(0, 0, width, height)
    if len(frames) < 2:
        return whole
    stack = np.stack(frames).astype(np.float32)
    columns = _active_profile(stack, axis=1, config=config)
    rows = _active_profile(stack, axis=2, config=config)
    xs, ys = np.flatnonzero(columns), np.flatnonzero(rows)
    if len(xs) == 0 or len(ys) == 0:
        return whole
    x0, x1 = _inset(int(xs[0]), int(xs[-1]) + 1, width, config)
    y0, y1 = _inset(int(ys[0]), int(ys[-1]) + 1, height, config)
    if (
        x1 - x0 < config.min_active_fraction * width
        or y1 - y0 < config.min_active_fraction * height
    ):
        return whole
    return Area(x0, y0, x1 - x0, y1 - y0)


def _active_profile(stack: NDArray[np.float32], *, axis: int, config: PictureConfig) -> BoolMask:
    """Per column (axis=1) or row (axis=2): does it show picture in most frames?"""
    means = stack.mean(axis=axis)
    noise = stack.std(axis=axis)
    black = float(np.median(np.percentile(means, 1, axis=1)))
    lit = (means > black + config.level_above_black) | (noise > config.noise_std)
    return np.asarray(lit.mean(axis=0) >= 0.5)


def _inset(start: int, end: int, size: int, config: PictureConfig) -> tuple[int, int]:
    """Trim the soft edge next to a bar and keep even offsets and sizes for FFmpeg."""
    inset = max(1, round(config.edge_inset_fraction * size))
    if start > 0:
        start += inset
    if end < size:
        end -= inset
    start += start % 2
    end -= (end - start) % 2
    return start, max(start + 2, end)


def detect_overlay(frames: list[GrayFrame], config: PictureConfig | None = None) -> BoolMask | None:
    """Mask of burned-in overlay pixels (OSD text and icons) at the frames' size.

    ``frames`` must already be cropped and scaled like the analysis frames. Returns
    None when there are too few frames to tell overlay from scenery.
    """
    config = config or PictureConfig()
    if len(frames) < MIN_FRAMES:
        return None
    stack = np.stack(frames)
    kernel = np.ones((3, 3), np.uint8)
    glyphs = np.zeros(stack.shape[1:], dtype=np.float64)
    for frame in stack:
        darkest_nearby = np.asarray(cv2.erode(frame, kernel), dtype=np.int16)
        bright = frame >= config.glyph_level
        outlined = darkest_nearby < frame.astype(np.int16) - config.glyph_outline
        glyphs += bright & outlined
    glyph_mask = glyphs / len(stack) >= config.glyph_presence

    changes = np.abs(np.diff(stack.astype(np.int16), axis=0))
    stable = (changes < config.static_change).mean(axis=0) >= config.static_stability
    median = np.median(stack, axis=0).astype(np.uint8)
    edges = np.asarray(cv2.morphologyEx(median, cv2.MORPH_GRADIENT, kernel)) > config.static_edge
    mask = (glyph_mask | (stable & edges)).astype(np.uint8)

    # Join the strokes of each OSD element and cover its whole box, so digits that
    # change between samples are masked too. Large static regions are scenery.
    mask = np.asarray(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5)))
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filled = np.zeros_like(mask)
    for index in range(1, count):
        x, y, w, h, _ = (int(v) for v in stats[index])
        if w * h <= config.max_overlay_box * mask.size:
            filled[y : y + h, x : x + w] = 1
    grown = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    return np.asarray(grown, dtype=bool)


def fit_frames(frames: list[GrayFrame], area: Area, size: tuple[int, int]) -> list[GrayFrame]:
    """Crop to ``area`` and scale to the analysis ``size`` (width, height)."""
    return [
        np.asarray(
            cv2.resize(
                frame[area.y : area.y + area.height, area.x : area.x + area.width],
                size,
                interpolation=cv2.INTER_AREA,
            ),
            dtype=np.uint8,
        )
        for frame in frames
    ]


OSD_HEIGHT = 270  # the OSD items are found on samples this high
OSD_GAP = 22  # and gaps in a row up to this wide are part of the item: one character's place


def osd_items(
    frames: list[GrayFrame], area: Area, config: PictureConfig | None = None
) -> tuple[tuple[float, float, float, float], ...]:
    """The burned-in OSD items (`detect_overlay`) inside ``area`` of the sampled
    ``frames``, each as (left, top, width, height) shares of that area; none when there
    are too few frames to tell. The characters of a row are one item, so what is small or
    faint between them (a decimal point) is in it. The score overlay keeps clear of these."""
    if not frames or area.width <= 0 or area.height <= 0:
        return ()
    size = (max(2, round(OSD_HEIGHT * area.width / area.height)), OSD_HEIGHT)
    mask = detect_overlay(fit_frames(frames, area, size), config)
    if mask is None or not mask.any():
        return ()
    # The empty border keeps an item near the picture's edge from being drawn out to it.
    padded = np.pad(mask.astype(np.uint8), ((0, 0), (OSD_GAP, OSD_GAP)))
    closed = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, np.ones((1, OSD_GAP + 1), np.uint8))
    rows = closed[:, OSD_GAP:-OSD_GAP]
    count, _, stats, _ = cv2.connectedComponentsWithStats(rows, connectivity=8)
    width, height = size
    return tuple(
        (x / width, y / height, w / width, h / height)
        for x, y, w, h, _ in (tuple(int(v) for v in stats[k]) for k in range(1, count))
    )
