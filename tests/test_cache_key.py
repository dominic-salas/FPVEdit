"""The measurement cache survives code edits, so measuring-code edits must be decided."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path

import pytest

import fpvedit
from fpvedit.analysis import MEASUREMENT_MODULES, MEASUREMENT_VERSION
from fpvedit.media import MediaInfo, Tools, VideoStream

# The measuring code that MEASUREMENT_VERSION describes (line endings normalised). Version 1
# kept its number when recordings above 1080p got a faster decode (no loop filter, GPU
# scaling): their measurements move by under 1 %, and recordings up to 1080p are unchanged.
# It kept it again when large indexed recordings (4K MP4) took their layout samples by
# seeking: only those recordings can sample other frames; MPEG-TS and up to 1080p are as before.
# And again when a frame rate read as a whole multiple of the average (HDZero 90 fps files
# that say 180) took the average: those recordings were refused before, so none is cached.
# And again when playlists and files whose clock starts over were refused: only those inputs
# change (they are now refused), and every recording still accepted measures the same.
# And again when picture.py gained osd_items for the trick overlay's placement: it is not
# called while measuring, so cached measurements are unchanged.
# Version 2 also keeps how the middle of the picture moves, which shows an orbit.
# Version 10 kept its number when the motion was measured in stretches, by several processes:
# answers differ no more than with another seed for the random samples (`stretches`).
# Version 4 measures through each recording's own lens (`lens`), version 11 told from five times
# as many moments of it.
PINNED = {11: "93b3b1f53aae2051539289134dd38b01d94fd9ba0b093811b9e4d9776a2f21fe"}


def test_measuring_code_matches_its_measurement_version() -> None:
    package = Path(fpvedit.__file__).parent
    digest = hashlib.sha256()
    for name in MEASUREMENT_MODULES:
        digest.update((package / name).read_bytes().replace(b"\r\n", b"\n"))
    assert PINNED.get(MEASUREMENT_VERSION) == digest.hexdigest(), (
        "The measuring code changed. If cached measurements would now differ, bump "
        "analysis.MEASUREMENT_VERSION; either way, pin this hash for the version: "
        + digest.hexdigest()
    )


def test_frame_times_are_listed_once_per_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from fpvedit import pipeline
    from fpvedit.analysis import AnalysisConfig

    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"x")
    info = MediaInfo(clip, "mov", 1.0, 0.0, VideoStream(0, "h264", 64, 36, Fraction(30), 1.0), None)
    calls: list[Path] = []

    def listed(tools: Tools, info: MediaInfo) -> np.ndarray:
        calls.append(info.path)
        return np.array([0.0, 1 / 30, 2 / 30])

    monkeypatch.setattr(pipeline, "frame_times", listed)
    tools = Tools("ffmpeg", "ffprobe", 7)
    first = pipeline._frame_times(tools, info, tmp_path, AnalysisConfig())
    again = pipeline._frame_times(tools, info, tmp_path, AnalysisConfig())
    assert first is not None and again is not None
    assert np.allclose(first, again) and len(calls) == 1
