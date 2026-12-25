"""Seeking to late shots keeps exactly the frames decoding from the start keeps."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from fpvedit.combo import COMBO_VERSION, ComboRun
from fpvedit.highlights import Interval
from fpvedit.media import find_tools, frame_times, output_rate, probe
from fpvedit.overlay import ass_script
from fpvedit.pipeline import PipelineConfig, render_trim
from fpvedit.render import (
    EncodeConfig,
    expected_frame_count,
    first_frame_time,
    render,
    snap_to_frames,
    validate_output,
)
from media_fixtures import Span, ffmpeg_available, make_flight

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH"),
]

FAST = EncodeConfig(preset="ultrafast")


def _digests(path: Path) -> list[str]:
    lines = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "framemd5", "-"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return [line.split(",")[-1].strip() for line in lines if not line.startswith("#")]


def _gap_clip(path: Path) -> Path:
    """60 fps with 1.13 s of frames missing at 20 s, like a DVR recording with signal loss."""
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=60:d=30"),
            *("-vf", "select='not(between(t,20.0,21.13))'", "-fps_mode", "passthrough"),
            *("-c:v", "libx264", "-preset", "ultrafast", "-g", "120", str(path)),
        ],
        check=True,
    )
    return path


@pytest.mark.parametrize("kind", ["ts", "mp4", "gap"])
def test_seeking_keeps_the_same_frames(kind: str, tmp_path: Path) -> None:
    if kind == "gap":
        source = _gap_clip(tmp_path / "gap.mp4")
    else:
        # MPEG-TS starts at a nonzero timestamp and has audio starting with the video.
        source = make_flight(
            tmp_path / f"flight.{kind}",
            [Span("active", 14), Span("flip", 10), Span("active", 14)],
            fps=60 if kind == "mp4" else 30,
        )
    tools = find_tools()
    info = probe(tools, source)
    times = frame_times(tools, info)
    rate = output_rate(info)
    intervals = snap_to_frames([Interval(12.3, 15.0), Interval(19.5, 23.25)], rate)
    expected = expected_frame_count(intervals, rate, times)
    digests, sounds = [], []
    for seek in (False, True):
        output, sound = tmp_path / f"seek{seek}.mp4", tmp_path / f"seek{seek}.wav"
        render(
            tools,
            info,
            intervals,
            output,
            encode=FAST,
            work_dir=tmp_path,
            seek=seek,
            sound=sound,
            length=expected / float(rate),
        )
        validate_output(
            tools,
            output,
            expected_duration=expected / float(rate),
            rate=rate,
            expected_frames=expected,
            segments=len(intervals),
            sound=False,  # the picture alone; join_parts adds the sound
        )
        digests.append(_digests(output))
        sounds.append(_samples(sound))
    assert first_frame_time(tools, info) is not None
    assert len(digests[0]) == expected
    assert digests[0] == digests[1]
    # The sound is exactly as long as the picture, and the same whether or not it seeked.
    assert len(sounds[0]) == round(expected / float(rate) * 48000) * 2
    assert np.abs(sounds[0].astype(np.int32) - sounds[1]).max() <= 1


def _samples(path: Path) -> np.ndarray:
    """The WAV's 16-bit samples (interleaved stereo)."""
    data = path.read_bytes()
    start = data.index(b"data") + 8
    return np.frombuffer(data[start:], dtype="<i2")


def _gap_clip_with_click(path: Path, click: float) -> Path:
    """`_gap_clip` with sound that keeps going through the gap and one click at ``click``."""
    tone = f"if(between(t,{click},{click + 0.02}),0.8*sin(2*PI*2000*t),0)"
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=60:d=30"),
            *("-f", "lavfi", "-i", f"aevalsrc='{tone}':s=48000:d=30"),
            *("-filter:v", "select='not(between(t,20.0,21.13))'", "-fps_mode", "passthrough"),
            *("-c:v", "libx264", "-preset", "ultrafast", "-g", "120", "-c:a", "aac"),
            str(path),
        ],
        check=True,
    )
    return path


def test_sound_and_overlay_stay_with_the_picture_across_a_gap(tmp_path: Path) -> None:
    source = _gap_clip_with_click(tmp_path / "gap.mp4", click=25.0)
    tools = find_tools()
    info = probe(tools, source)
    times = frame_times(tools, info)
    assert times is not None
    rate = output_rate(info)
    segments = snap_to_frames([Interval(19.5, 26.5)], rate)
    spans_drawn: list[list[tuple[float, float]]] = []

    def draw(spans: list[tuple[float, float]]) -> str:
        spans_drawn.append(spans)
        return ass_script(ComboRun(COMBO_VERSION), start=0.0, end=1.0)

    final = tmp_path / "edit.mp4"
    render_trim(
        tools,
        info,
        segments,
        final,
        force=False,
        config=PipelineConfig(encode=FAST),
        times=times,
        draw=draw,
    )
    sound = tmp_path / "edit.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(final), "-ac", "1", "-ar", "48000", str(sound)],
        check=True,
    )
    samples = _samples(sound).astype(np.float64)
    loud = np.flatnonzero(np.abs(samples) > 0.3 * 32768)
    assert len(loud), "the click is missing from the edit"
    heard = float(loud[0] / 48000)
    # Where the picture shows the frame at 25 s: the frames kept before it, at 60 fps.
    margin = 0.5 / float(rate)
    shown = float(np.searchsorted(times, 25.0 - margin) - np.searchsorted(times, 19.5 - margin))
    shown /= float(rate)
    assert abs(heard - shown) < 0.03, f"click heard at {heard:.3f} s, shown at {shown:.3f} s"
    # The overlay is timed on the same kept stretches: as long as the picture.
    frames = expected_frame_count(segments, rate, times)
    drawn = sum(end - start for start, end in spans_drawn[0])
    assert abs(drawn - frames / float(rate)) < 2 / float(rate)
