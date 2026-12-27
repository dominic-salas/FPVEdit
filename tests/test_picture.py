from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from fpvedit.media import MediaInfo, VideoStream, find_tools, probe
from fpvedit.picture import (
    Area,
    decoded_size,
    detect_active_area,
    detect_overlay,
    fit_frames,
    osd_items,
    sample_frames,
    sample_size,
    scale_area,
    seeks_for_samples,
)
from media_fixtures import ffmpeg_available, make_clip

WIDTH, HEIGHT = 320, 180
BAR = 40  # 4:3 picture (240 px) between two 40 px bars


def scene(seed: int, *, level: int = 120, spread: int = 60) -> np.ndarray:
    """Blocky texture, so optical flow and differences are well defined."""
    rng = np.random.default_rng(seed)
    small = rng.integers(level - spread, level + spread + 1, size=(HEIGHT // 6, WIDTH // 6))
    big = np.kron(small, np.ones((6, 6))).astype(np.uint8)
    return np.pad(big, ((0, HEIGHT - big.shape[0]), (0, WIDTH - big.shape[1])), mode="edge")


def pillarboxed(frame: np.ndarray, black: int = 4) -> np.ndarray:
    out = frame.copy()
    out[:, :BAR] = black
    out[:, WIDTH - BAR :] = black
    return out


def with_osd(frame: np.ndarray, seed: int) -> np.ndarray:
    """White text-like boxes with a dark outline; the 'digits' change between frames."""
    out = frame.copy()
    rng = np.random.default_rng(seed)
    for x, y in ((60, 10), (200, 10), (60, 150), (190, 150)):
        out[y : y + 14, x : x + 40] = 0
        strokes = rng.integers(0, 2, size=(5, 18)).astype(bool)
        glyph = np.kron(strokes, np.ones((2, 2), dtype=bool))
        out[y + 2 : y + 12, x + 2 : x + 38][glyph] = 255
    return out


def test_finds_the_4_3_picture_between_bars() -> None:
    frames = [pillarboxed(scene(i)) for i in range(8)]
    area = detect_active_area(frames, (WIDTH, HEIGHT))
    assert abs(area.x - BAR) <= 3 and abs(area.x + area.width - (WIDTH - BAR)) <= 3
    assert (area.y, area.height) == (0, HEIGHT)
    assert area.x % 2 == 0 and area.width % 2 == 0


def test_dark_night_picture_still_counts_as_picture() -> None:
    # Analog night footage is dark but noisy; the bars are flat.
    frames = [pillarboxed(scene(i, level=14, spread=10)) for i in range(8)]
    area = detect_active_area(frames, (WIDTH, HEIGHT))
    assert abs(area.x - BAR) <= 3 and abs(area.width - (WIDTH - 2 * BAR)) <= 6


def test_a_few_broken_frames_do_not_move_the_bars() -> None:
    frames = [pillarboxed(scene(i)) for i in range(8)]
    frames[2] = np.full((HEIGHT, WIDTH), 128, dtype=np.uint8)  # grey decode garbage
    area = detect_active_area(frames, (WIDTH, HEIGHT))
    assert abs(area.x - BAR) <= 3


@pytest.mark.parametrize("count", [0, 1])
def test_without_bars_or_frames_the_whole_frame_is_used(count: int) -> None:
    frames = [scene(i) for i in range(count)]
    assert detect_active_area(frames, (WIDTH, HEIGHT)) == Area(0, 0, WIDTH, HEIGHT)
    assert detect_active_area([scene(i) for i in range(8)], (WIDTH, HEIGHT)) == Area(
        0, 0, WIDTH, HEIGHT
    )


def test_overlay_mask_covers_osd_boxes_and_little_else() -> None:
    frames = [with_osd(scene(i), seed=i) for i in range(12)]
    mask = detect_overlay(frames)
    assert mask is not None
    osd = np.zeros_like(mask)
    for x, y in ((60, 10), (200, 10), (60, 150), (190, 150)):
        osd[y : y + 14, x : x + 40] = True
    assert mask[osd].mean() > 0.95
    assert mask[~osd].mean() < 0.05


def test_overlay_needs_enough_frames() -> None:
    assert detect_overlay([scene(0), scene(1)]) is None


def test_fit_frames_crops_then_scales() -> None:
    frame = pillarboxed(scene(0))
    (fitted,) = fit_frames([frame], Area(BAR, 0, WIDTH - 2 * BAR, HEIGHT), (120, 90))
    assert fitted.shape == (90, 120)
    assert int(np.min(fitted)) > 4  # no bar pixels left


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1280, 720), (1280, 720)),
        ((1920, 1080), (1920, 1080)),
        ((2704, 1520), (1920, 1080)),
        ((3840, 2160), (1920, 1080)),
        ((4000, 3000), (1920, 1440)),  # 4:3 keeps its shape
    ],
)
def test_samples_of_large_recordings_are_at_most_1920_wide(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    video = VideoStream(0, "hevc", *size, Fraction(1), 30.0)
    info = MediaInfo(Path("x.mp4"), "mov", 1.0, 0.0, video, None)
    assert sample_size(info) == expected
    assert sample_size(info, None) == size


def test_an_area_found_in_small_samples_is_scaled_back_to_the_recording() -> None:
    whole = Area(0, 0, 1920, 1080)
    assert scale_area(whole, (1920, 1080), (3840, 2160)) == Area(0, 0, 3840, 2160)
    bars = scale_area(Area(240, 0, 1440, 1080), (1920, 1080), (3840, 2160))
    assert bars == Area(480, 0, 2880, 2160)
    odd = scale_area(Area(241, 1, 1439, 1079), (1920, 1080), (2704, 1520))
    assert odd.x % 2 == odd.y % 2 == odd.width % 2 == odd.height % 2 == 0
    assert odd.x + odd.width <= 2704 and odd.y + odd.height <= 1520


@pytest.mark.integration
@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH")
def test_bars_of_a_large_pillarboxed_recording_are_found_in_its_own_pixels(tmp_path: Path) -> None:
    clip = make_clip(
        tmp_path / "big.mp4", width=2704, height=1520, fps=24, seconds=3, pillarbox=True
    )
    tools, info = find_tools(), probe(find_tools(), clip)
    frames = sample_frames(tools, info)
    assert frames and frames[0].shape == (1080, 1920), "samples are scaled down while decoding"
    sample = detect_active_area(frames, sample_size(info))
    area = scale_area(sample, sample_size(info), decoded_size(info))
    assert area.height == 1520
    assert abs(area.x - 339) <= 12 and abs(area.width - 2026) <= 24  # 4:3 of 1520 rows


@pytest.mark.parametrize(
    ("size", "container", "seeks"),
    [
        ((2880, 2160), "mov,mp4,m4a,3gp,3g2,mj2", True),  # an action camera's 4K MP4
        ((1920, 1080), "mov,mp4,m4a,3gp,3g2,mj2", False),
        ((3840, 2160), "mpegts", False),  # no index; frames after a seek can be garbage
        ((1280, 720), "mpegts", False),
    ],
)
def test_only_large_indexed_recordings_are_sampled_by_seeking(
    size: tuple[int, int], container: str, seeks: bool
) -> None:
    video = VideoStream(0, "hevc", *size, Fraction(1), 60.0)
    assert seeks_for_samples(MediaInfo(Path("x"), container, 60.0, 0.0, video, None)) is seeks


@pytest.mark.integration
@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH")
def test_samples_found_by_seeking_are_spread_over_the_recording(tmp_path: Path) -> None:
    clip = make_clip(tmp_path / "cam.mp4", width=2560, height=1440, fps=24, seconds=8)
    tools, info = find_tools(), probe(find_tools(), clip)
    assert seeks_for_samples(info)
    frames = sample_frames(tools, info, count=8)
    assert len(frames) == 8 and frames[0].shape == (1080, 1920)
    # The picture moves over time: frames from different places differ.
    distinct = {
        round(float(np.mean(np.abs(f.astype(int) - frames[0].astype(int))))) for f in frames
    }
    assert len(distinct) >= 4


def test_osd_items_are_boxes_round_each_item_as_shares_of_the_picture() -> None:
    frames = [with_osd(scene(i), seed=i) for i in range(12)]
    items = osd_items(frames, Area(0, 0, WIDTH, HEIGHT))
    for x, y in ((60, 10), (200, 10), (60, 150), (190, 150)):
        centre = ((x + 20) / WIDTH, (y + 7) / HEIGHT)
        assert any(a <= centre[0] <= a + w and b <= centre[1] <= b + h for a, b, w, h in items), (
            centre
        )
    # Each box is about one item's size, not a slab of the picture, and little else is
    # taken for OSD.
    assert all(w < 0.25 and h < 0.2 for _, _, w, h in items)
    assert sum(w * h for _, _, w, h in items) < 4 * (44 / WIDTH) * (18 / HEIGHT) + 0.01


def test_a_number_is_one_osd_item_with_its_decimal_point() -> None:
    # "4.88" at the right edge: three digits, and a point too faint to be found by itself,
    # so it isn't drawn here: its place must be kept clear all the same.
    digits, point = ((258, 150), (282, 150), (294, 150)), (273, 159)
    frames = []
    for seed in range(12):
        frame = scene(seed)
        for x, y in digits:
            frame[y : y + 11, x : x + 9] = 0
            frame[y + 2 : y + 9, x + 2 : x + 7] = 255
        frames.append(frame)
    items = osd_items(frames, Area(0, 0, WIDTH, HEIGHT))
    over = [
        (a * WIDTH, (a + w) * WIDTH)
        for a, b, w, h in items
        if a * WIDTH <= point[0] <= (a + w) * WIDTH and b * HEIGHT <= point[1] <= (b + h) * HEIGHT
    ]
    assert len(over) == 1
    left, right = over[0]
    assert left <= 260 and 301 <= right <= 308  # the whole number, not on to the edge


def test_no_osd_items_without_an_osd_or_enough_frames() -> None:
    plain = osd_items([scene(i) for i in range(12)], Area(0, 0, WIDTH, HEIGHT))
    assert sum(w * h for _, _, w, h in plain) < 0.01  # at most a few specks of texture
    assert osd_items([with_osd(scene(0), 0)], Area(0, 0, WIDTH, HEIGHT)) == ()
