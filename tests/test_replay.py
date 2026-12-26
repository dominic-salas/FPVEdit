"""A replay is the whole recording with its combo score drawn over it, and the recording
is only read."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from fpvedit.combo import COMBO_VERSION, Combo, ComboRun, Trick
from fpvedit.errors import InvalidInputError, OutputExistsError
from fpvedit.highlights import Interval
from fpvedit.media import find_tools, probe
from fpvedit.pipeline import render_replay, render_score_clip, score_clip_span
from fpvedit.render import EncodeConfig, Fit, build_filter_graph
from media_fixtures import ffmpeg_available, make_clip

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH"),
]

FAST = EncodeConfig(preset="ultrafast")
ROLL = Trick(0.5, 1.0, "roll", 1.0, True, 312)
RUN = ComboRun(COMBO_VERSION, (Combo((ROLL, ROLL), 1248, "NICE!", "57FF6B"),))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_overlay_is_drawn_on_the_picture_before_it_is_scaled() -> None:
    plain = build_filter_graph(
        [Interval(0.0, 1.0)], video_index=0, rate=Fraction(30), overlay="ass=x"
    )
    assert ",ass=x,scale=in_range" in plain
    fitted = build_filter_graph(
        [Interval(0.0, 1.0)],
        video_index=0,
        rate=Fraction(30),
        fit=Fit(1920, 1080, Fraction(30)),
        overlay="ass=x",
    )
    assert fitted.index("ass=x") < fitted.index("scale=1920:1080")
    # A crop that fills the frame would cut the text off: it is drawn after.
    filled = build_filter_graph(
        [Interval(0.0, 1.0)],
        video_index=0,
        rate=Fraction(30),
        fit=Fit(1080, 1920, Fraction(30), fill=True),
        overlay="ass=x",
    )
    assert filled.index("crop=1080:1920") < filled.index("ass=x")


def test_replay_keeps_the_whole_recording_and_draws_on_it(tmp_path: Path) -> None:
    tools = find_tools()
    source = make_clip(
        tmp_path / "flight.mp4", width=640, height=360, fps=30, seconds=3.0, audio=True
    )
    before = digest(source)
    plain = tmp_path / "plain.mp4"
    replay = tmp_path / "replay.mp4"
    empty = ComboRun(1)
    length = render_replay(tools, source, RUN, replay, force=False, encode=FAST)
    render_replay(tools, source, empty, plain, force=False, encode=FAST)
    assert digest(source) == before
    assert length == pytest.approx(3.0, abs=0.05)
    info = probe(tools, replay)
    assert info.audio is not None
    assert info.duration == pytest.approx(3.0, abs=0.1)
    # The drawn frames differ from the plain ones while the combo is on screen.
    frame = _frame(tools.ffmpeg, replay, 1.3)
    clean = _frame(tools.ffmpeg, plain, 1.3)
    assert np.abs(frame.astype(int) - clean.astype(int)).mean() > 1.0


@pytest.mark.parametrize("audio", [True, False])
@pytest.mark.parametrize("make", [render_replay, render_score_clip])
def test_each_trick_is_heard_in_the_finished_video(
    tmp_path: Path, make: Callable[..., float], audio: bool
) -> None:
    tools = find_tools()
    source = make_clip(
        tmp_path / "flight.mp4", width=320, height=180, fps=30, seconds=4.0, audio=audio
    )
    sounds = [tone(tmp_path / f"{k + 1}.wav", 1000 + 1000 * k) for k in range(2)]
    tricks = tuple(Trick(end - 0.4, end, "roll", 1.0, True, 250) for end in (1.0, 2.0, 3.0))
    run = ComboRun(COMBO_VERSION, (Combo(tricks, 2250, "NICE!", "57FF6B"),))
    final = tmp_path / "video.mp4"
    make(tools, source, run, final, force=False, encode=FAST, sounds=sounds)
    # The first trick plays the first sound, the second the next one, which then repeats.
    for end, played, other in ((1.0, 1000, 2000), (2.0, 2000, 1000), (3.0, 2000, 1000)):
        assert loudness(tools.ffmpeg, final, end + 0.05, played) > 20
        assert loudness(tools.ffmpeg, final, end - 0.15, played) < 2  # not before it lands
        assert loudness(tools.ffmpeg, final, end + 0.05, other) < 2


def tone(path: Path, frequency: int) -> Path:
    source = f"sine=frequency={frequency}:sample_rate=48000:d=0.2"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source, "-af", "volume=6dB", str(path)],
        check=True,
    )
    return path


def loudness(ffmpeg: str, path: Path, at: float, frequency: int) -> float:
    """How strong ``frequency`` is in the 0.1 s of the video's sound from ``at``."""
    raw = subprocess.run(
        [
            *(ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "48000"),
            *("-f", "f32le", "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout
    heard = np.frombuffer(raw, dtype=np.float32)[round(at * 48000) :][:4800]
    return float(np.abs(np.fft.rfft(heard * np.hanning(4800)))[frequency // 10])


def test_replay_does_not_replace_an_existing_file(tmp_path: Path) -> None:
    tools = find_tools()
    source = make_clip(tmp_path / "flight.mp4", width=320, height=180, fps=30, seconds=1.0)
    replay = tmp_path / "replay.mp4"
    replay.write_bytes(b"keep")
    with pytest.raises(OutputExistsError):
        render_replay(tools, source, RUN, replay, force=False, encode=FAST)
    assert replay.read_bytes() == b"keep"


def _frame(ffmpeg: str, path: Path, at: float) -> np.ndarray:
    raw = subprocess.run(
        [
            *(ffmpeg, "-v", "error", "-ss", str(at), "-i", str(path), "-frames:v", "1"),
            *("-vf", "scale=160:90", "-f", "rawvideo", "-pix_fmt", "gray", "-"),
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.uint8)


def combo_between(start: float, end: float) -> Combo:
    return Combo(
        (
            Trick(start, start + 0.5, "roll", 1.0, True, 250),
            Trick(end - 0.5, end, "roll", 1.0, True, 250),
        ),
        1000,
        "NICE!",
        "57FF6B",
    )


@pytest.mark.parametrize(
    ("start", "end", "length", "expected"),
    [
        (10.0, 11.0, 100.0, (0.875, 15.875)),  # short: lead-in added, at least 15 s
        (143.9, 165.4, 300.0, (141.9, 167.9)),  # fits as it is
        (0.5, 2.0, 100.0, (0.0, 15.0)),  # at the start of the recording
        (20.0, 80.0, 100.0, (52.5, 82.5)),  # too long: the end is kept
        (1.0, 3.0, 8.0, (0.0, 8.0)),  # a recording shorter than a clip
    ],
)
def test_score_clip_shows_the_combo_within_15_to_30_s(
    start: float, end: float, length: float, expected: tuple[float, float]
) -> None:
    assert score_clip_span(combo_between(start, end), length) == pytest.approx(expected)


def test_score_clip_is_vertical_and_reads_only_the_recording(tmp_path: Path) -> None:
    tools = find_tools()
    source = make_clip(
        tmp_path / "flight.mp4", width=640, height=360, fps=30, seconds=3.0, audio=True
    )
    before = digest(source)
    clip = tmp_path / "clip.mp4"
    length = render_score_clip(tools, source, RUN, clip, force=False, encode=FAST)
    assert digest(source) == before
    info = probe(tools, clip)
    assert (info.video.width, info.video.height) == (1080, 1920)
    assert length == pytest.approx(3.0, abs=0.05)


def test_no_combo_means_no_score_clip(tmp_path: Path) -> None:
    tools = find_tools()
    source = make_clip(tmp_path / "flight.mp4", width=320, height=180, fps=30, seconds=1.0)
    with pytest.raises(InvalidInputError):
        render_score_clip(
            tools, source, ComboRun(1), tmp_path / "clip.mp4", force=False, encode=FAST
        )
