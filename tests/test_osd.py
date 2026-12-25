"""Reading the throttle from a burned-in OSD: synthetic frames drawn with OpenCV's own font
(Betaflight's fonts are not shipped), on noisy scenery, with a timer counting seconds."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from fpvedit import osd
from fpvedit.osd import (
    FPS,
    HEIGHT,
    WIDTH,
    Throttle,
    find_elements,
    find_throttle,
    read_osd,
    strip_of,
)
from fpvedit.picture import Area
from fpvedit.rating import throttle_notes
from osd_fixtures import HdClip

PITCH = 32  # analog OSD: 30 characters across the 960 px picture


def draw(frame: np.ndarray, text: str, right: int, baseline: int) -> None:
    """Right-aligned OSD text: white glyphs with a black outline, one per 32 px."""
    for k, ch in enumerate(reversed(text)):
        if ch == " ":
            continue
        x = right - (k + 1) * PITCH + 7
        for colour, thickness in ((0, 7), (255, 2)):
            cv2.putText(frame, ch, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, thickness)


def throttle_values(n: int, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    value, out = 30.0, []
    for i in range(n):
        if i % 4 == 0:
            value = float(np.clip(value + rng.normal(0, 18), 0, 100))
        out.append(round(value))
    return out


def osd_frames(
    seconds: int = 40, *, timer: bool = True, seed: int = 0
) -> tuple[list[np.ndarray], list[int]]:
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    values = throttle_values(n, seed)
    frames = []
    for i in range(n):
        base = 90 + 40 * np.sin(np.linspace(0, 6, WIDTH) + i / 15)[None, :]
        frame = np.clip(base + rng.normal(0, 12, (HEIGHT, WIDTH)), 0, 255).astype(np.uint8)
        draw(frame, f"{values[i]:3d}", 920, 590)  # the throttle
        if timer:
            second = 5 + i // int(FPS)
            draw(frame, f"{second // 60:02d}:{second % 60:02d}", 920, 650)
        draw(frame, "4.2V", 920, 250)  # the voltage: static
        frames.append(frame)
    return frames, values


def throttle_of(frames: list[np.ndarray]) -> np.ndarray | None:
    """`read_osd` without FFmpeg: metrics and elements from samples, strips, the throttle."""
    metrics, elements = osd.plan(frames[:: max(1, len(frames) // 150)])
    strips = {box: np.stack([strip_of(f, box, metrics) for f in frames]) for box in elements}
    found = find_throttle(elements, strips, int(FPS), metrics=metrics)
    return None if found is None else found[1]


def test_the_throttle_is_found_and_read() -> None:
    frames, truth = osd_frames()
    values = throttle_of(frames)
    assert values is not None
    read = np.isfinite(values)
    assert read.mean() >= 0.8
    assert np.mean(values[read] == np.array(truth)[read]) >= 0.97


def test_without_a_running_timer_nothing_is_guessed() -> None:
    frames, _ = osd_frames(timer=False)
    assert throttle_of(frames) is None


def test_scenery_without_an_osd_has_no_elements() -> None:
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, (HEIGHT, WIDTH), dtype=np.uint8) for _ in range(30)]
    assert find_elements(frames) == []


@pytest.mark.integration
def test_read_throttle_on_an_encoded_recording(tmp_path: Path) -> None:
    from fpvedit.media import find_tools, probe
    from media_fixtures import ffmpeg_available

    if not ffmpeg_available():
        pytest.skip("ffmpeg/ffprobe not on PATH")
    frames, truth = osd_frames(seconds=30, seed=2)
    path = tmp_path / "osd.mp4"
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray"),
            *("-s", f"{WIDTH}x{HEIGHT}", "-r", f"{FPS:g}", "-i", "-"),
            *("-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p"),
            str(path),
        ],
        input=b"".join(f.tobytes() for f in frames),
        check=True,
    )
    tools = find_tools()
    throttle = read_osd(tools, probe(tools, path), Area(0, 0, WIDTH, HEIGHT)).throttle
    assert throttle is not None
    n = min(len(truth), len(throttle.values))
    read = np.isfinite(throttle.values[:n])
    assert read.mean() >= 0.8
    assert np.mean(throttle.values[:n][read] == np.array(truth[:n])[read]) >= 0.95


def series(values: list[float], fps: float = FPS) -> Throttle:
    return Throttle(fps, np.array(values, dtype=np.float64))


def test_throttle_notes_name_how_a_trick_was_flown() -> None:
    fps = int(FPS)
    cruise = [40.0] * (2 * fps)
    # A flip at 2 s: cut to 5% for half a second, then punched to 90%.
    punch = series(cruise + [5.0] * (fps // 2) + [90.0] * fps + [50.0] * (2 * fps))
    assert throttle_notes(0.0, 5.0, [2.2], punch) == ["throttle punch"]
    # A dive: off the throttle through the turn and after it.
    dive = series(cruise + [2.0] * (3 * fps))
    assert throttle_notes(0.0, 5.0, [2.5], dive) == ["throttle off"]
    # Flown on the throttle the whole time.
    assert throttle_notes(0.0, 4.0, [], series([75.0] * (4 * fps))) == ["high throttle"]


def test_throttle_notes_need_a_readable_throttle() -> None:
    assert throttle_notes(0.0, 4.0, [1.0], None) == []
    mostly_unread = series([np.nan] * (4 * int(FPS) - 3) + [80.0] * 3)
    assert throttle_notes(0.0, 4.0, [1.0], mostly_unread) == []


def test_what_the_osd_says_is_cached_beside_the_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fpvedit import pipeline
    from fpvedit.analysis import analyze
    from fpvedit.media import find_tools, probe
    from media_fixtures import Span, ffmpeg_available, make_flight

    if not ffmpeg_available():
        pytest.skip("ffmpeg/ffprobe not on PATH")
    tools = find_tools()
    info = probe(tools, make_flight(tmp_path / "f.ts", [Span("active", 12)]))
    config = pipeline.PipelineConfig().analysis
    analysis = analyze(tools, info, config, cache_dir=tmp_path)
    calls: list[int] = []
    says = [osd.Readings(), osd.Readings(altitude=osd.Reading(FPS, np.array([1.5, np.nan])))]

    def counted(*args: object, **kwargs: object) -> osd.Readings:
        calls.append(1)
        return says[len(calls) - 1]

    monkeypatch.setattr(osd, "read_osd", counted)
    first = pipeline._osd_readings(tools, info, analysis, tmp_path, config)
    again = pipeline._osd_readings(tools, info, analysis, tmp_path, config)
    assert first == again == osd.Readings()  # nothing on screen
    assert len(calls) == 1  # the second answer came from the cache
    (kept,) = tmp_path.glob(f"*.osd-v{osd.VERSION}.npz")
    kept.unlink()
    pipeline._osd_readings(tools, info, analysis, tmp_path, config)
    known = pipeline._osd_readings(tools, info, analysis, tmp_path, config)
    assert len(calls) == 2 and known.throttle is None and known.altitude is not None
    assert known.altitude.values == pytest.approx([1.5, np.nan], nan_ok=True)


# --- digital (HD) OSD: 16:9, a wider and narrower grid, clean picture ---

HD_MODES = [(1280, 720, 60), (1280, 720, 90), (1920, 1080, 30)]


def test_a_picture_is_read_at_its_own_aspect() -> None:
    assert osd.read_size(Area(0, 0, 960, 720)) == (WIDTH, HEIGHT)
    assert osd.read_size(Area(160, 0, 954, 720)) == (WIDTH, HEIGHT)
    assert osd.read_size(Area(0, 0, 1280, 720)) == (1280, 720)
    assert osd.read_size(Area(0, 0, 1920, 1080)) == (1280, 720)


def test_the_analog_layout_is_kept_exactly() -> None:
    frames, _ = osd_frames()
    metrics, elements = osd.plan(frames[::8])
    assert metrics == osd.Metrics.analog()
    assert elements == find_elements(frames[::8])


@pytest.mark.parametrize("pitch", [20, 24, 28])
def test_the_character_pitch_is_measured_from_the_elements(pitch: int) -> None:
    clip = HdClip(fps=int(FPS), pitch=pitch)
    frames = list(clip.frames())
    metrics, elements = osd.plan(frames[:: len(frames) // 150])
    assert (metrics.width, metrics.height) == (1280, 720)
    assert abs(metrics.pitch - pitch) <= 1
    assert len(elements) >= 5  # throttle, timer, voltage, RSSI and LQ


@pytest.mark.parametrize("pitch", [20, 24, 28])
def test_the_hd_throttle_is_found_and_read(pitch: int) -> None:
    # A 24 s flight: the timer's tens digit only reaches 2, so numbering the digits
    # by the tens digit alone is ambiguous; the first rollover is a 0.
    clip = HdClip(fps=int(FPS), pitch=pitch)
    values = throttle_of(list(clip.frames()))
    assert values is not None
    read = np.isfinite(values)
    truth = clip.throttle_series(len(values))
    assert read.mean() >= 0.8
    assert np.mean(values[read] == truth[read]) >= 0.97


@pytest.mark.parametrize(("pitch", "blinks"), [(24, True), (25.6, False), (28, False)])
def test_the_altitude_is_found_among_the_other_numbers_and_read(pitch: float, blinks: bool) -> None:
    clip = HdClip(fps=int(FPS), pitch=pitch, altitude=True, blinks=blinks)
    frames = list(clip.frames())
    read = osd.read_frames(frames, *osd.plan(frames[:: len(frames) // 150]))
    assert read.altitude is not None and read.throttle is not None
    values = read.altitude.values
    truth = np.array([clip.altitude_at(i / FPS) for i in range(len(values))])
    seen = np.isfinite(values)
    assert seen.mean() >= (0.4 if blinks else 0.75)
    assert np.mean(np.abs(values[seen] - truth[seen]) < 0.06) >= 0.98


def test_the_digits_come_from_the_clock_and_not_from_a_picture() -> None:
    # Two of a pilot's flights: an icon before the clock, and a picture of a clock's width.
    clip = HdClip(fps=int(FPS), altitude=True, icons=True)
    frames = list(clip.frames())
    read = osd.read_frames(frames, *osd.plan(frames[:: len(frames) // 150]))
    assert read.altitude is not None
    values = read.altitude.values
    truth = np.array([clip.altitude_at(i / FPS) for i in range(len(values))])
    seen = np.isfinite(values)
    assert seen.mean() >= 0.75
    assert np.mean(np.abs(values[seen] - truth[seen]) < 0.06) >= 0.98


def test_the_clock_is_read_wherever_in_a_second_the_recording_starts() -> None:
    clip = HdClip(fps=int(FPS), altitude=True)
    frames = list(clip.frames())
    metrics, elements = osd.plan(frames[:: len(frames) // 150])
    timed = 0
    for box in elements:
        if not 5 <= osd.characters(box[2], metrics) <= 8:
            continue
        strips = np.stack([osd.strip_of(frame, box, metrics) for frame in frames])
        for late in range(0, int(FPS), 3):
            timer = osd._timer(strips[late:], int(FPS), metrics)
            assert timer is None or len(timer.last) == len(timer.tens)
            timed += timer is not None and osd.learn_digits(timer) is not None
    assert timed == 4  # the clock, and nothing else


def test_a_height_no_flight_keeps_is_a_misread_one() -> None:
    config = osd.OsdConfig()
    climbing = np.round(np.linspace(0.2, 12.0, 400), 1)
    assert not osd._stuck(climbing, config)
    assert not osd._stuck(np.append(np.full(900, 0.0), climbing), config)  # armed, on the ground
    assert osd._stuck(np.append(np.full(900, 7.2), climbing), config)


def test_other_numbers_are_not_taken_for_an_altitude() -> None:
    clip = HdClip(fps=int(FPS))  # a pack voltage with one decimal, and no altitude
    frames = list(clip.frames())
    assert osd.read_frames(frames, *osd.plan(frames[:: len(frames) // 150])).altitude is None


def test_climbing_follows_the_altitude_and_gives_up_over_long_gaps() -> None:
    from fpvedit.pipeline import climbing

    values = np.arange(120, dtype=np.float64) * 2.0 / FPS  # 2 m/s for 10 s, blinking
    values[::3] = np.nan
    values[60:90] = np.nan  # 2.5 s unread
    climb = climbing(osd.Reading(FPS, values), 600, 60.0)
    assert climb is not None and len(climb) == 600
    assert climb[60:280] == pytest.approx(2.0)
    assert np.isnan(climb[310:440]).all()
    assert climb[470:580] == pytest.approx(2.0)
    assert climbing(None, 600, 60.0) is None
    assert climbing(osd.Reading(FPS, np.full(9, np.nan)), 600, 60.0) is None


def test_hd_without_a_running_timer_nothing_is_guessed() -> None:
    clip = HdClip(fps=int(FPS), arm=40.0, disarm=50.0, seconds=30.0)  # never armed
    assert throttle_of(list(clip.frames())) is None


@pytest.mark.integration
@pytest.mark.parametrize(("width", "height", "fps"), HD_MODES)
def test_read_throttle_on_an_encoded_hd_recording(
    tmp_path: Path, width: int, height: int, fps: int
) -> None:
    from fpvedit.media import find_tools, probe
    from media_fixtures import ffmpeg_available

    if not ffmpeg_available():
        pytest.skip("ffmpeg/ffprobe not on PATH")
    clip = HdClip(width=width, height=height, fps=fps)
    path = clip.write(tmp_path / "hd.mp4")
    tools = find_tools()
    throttle = read_osd(tools, probe(tools, path), Area(0, 0, width, height)).throttle
    assert throttle is not None
    truth = clip.throttle_series(len(throttle.values))
    read = np.isfinite(throttle.values)
    assert read.mean() >= 0.8
    assert np.mean(throttle.values[read] == truth[read]) >= 0.95
