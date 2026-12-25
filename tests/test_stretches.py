"""Motion measured in stretches: the same with helper processes and without, whatever
happens to them, and none is left behind."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from fpvedit import stretches
from fpvedit.motion import MotionConfig, MotionEstimator
from fpvedit.stretches import HELPERS_SETTING, MotionReader, MotionSetup, helpers_here

SIZE = (240, 136)
SETUP = MotionSetup(SIZE, np.ones(SIZE[::-1], dtype=bool), 60.0, MotionConfig(), None, None)


@pytest.fixture(scope="module")
def frames() -> list[np.ndarray]:
    """A picture sliding along: 100 frames of it."""
    noise = np.random.default_rng(1).integers(0, 256, (40, 160), dtype=np.uint8)
    import cv2

    wide = cv2.resize(noise, (640, 136), interpolation=cv2.INTER_CUBIC)
    return [np.ascontiguousarray(wide[:, 2 * n : 2 * n + 240]) for n in range(100)]


@pytest.fixture(autouse=True)
def _short(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stretches, "STRETCH", 30)
    monkeypatch.setattr(stretches, "LEAD", 6)


def read(frames: list[np.ndarray], helpers: int) -> np.ndarray:
    with MotionReader(SETUP, helpers) as reader:
        for frame in frames:
            reader.add(frame)
        return reader.finish()


def test_helpers_give_the_same_answer(frames: list[np.ndarray]) -> None:
    alone, helped = read(frames, 0), read(frames, 2)
    assert len(alone) == len(frames)
    assert np.isnan(alone[0]).all() and np.isfinite(alone[1:, :4]).all()
    assert np.array_equal(alone, helped, equal_nan=True)
    # The first stretch is what one estimator says from the start; the others join on to it.
    whole = MotionEstimator(*SIZE, SETUP.usable, 60.0, SETUP.config)
    rows = np.stack([whole(a, b) for a, b in pairwise(frames)])
    assert np.array_equal(alone[1:30], rows[:29], equal_nan=True)
    apart = np.abs(alone[1:, :3] - rows[:, :3])  # deg/s, of about 60 to the right
    assert np.median(apart) < 0.5 and apart.max() < 10


def test_a_short_recording_starts_no_helper(frames: list[np.ndarray]) -> None:
    with MotionReader(SETUP, 2) as reader:
        assert len(reader.finish()) == 0
    with MotionReader(SETUP, 2) as reader:
        for frame in frames[:30]:
            reader.add(frame)
        assert len(reader.finish()) == 30 and not reader._helpers


def test_a_helper_that_is_ended_is_done_without(frames: list[np.ndarray]) -> None:
    alone = read(frames, 0)
    with MotionReader(SETUP, 2) as reader:
        for number, frame in enumerate(frames):
            reader.add(frame)
            if number == 70:
                for helper in reader._helpers:
                    helper.process.kill()
        helped = reader.finish()
        assert not reader._helpers
    assert np.array_equal(alone, helped, equal_nan=True)


def test_an_error_in_a_helper_is_raised(frames: list[np.ndarray]) -> None:
    broken = MotionSetup(SIZE, np.ones((9, 9), dtype=bool), 60.0, MotionConfig(), None, None)
    reader = MotionReader(broken, 1)
    with pytest.raises(IndexError), reader:
        for frame in frames:
            reader.add(frame)
        reader.finish()
    assert not reader._helpers


def test_helpers_end_with_the_reader(frames: list[np.ndarray]) -> None:
    with pytest.raises(KeyError), MotionReader(SETUP, 2) as reader:
        for frame in frames[:70]:
            reader.add(frame)
        processes = [helper.process for helper in reader._helpers]
        assert len(processes) == 2 and all(process.is_alive() for process in processes)
        raise KeyError("stopped")
    assert not any(process.is_alive() for process in processes)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="looks processes up in /proc")
def test_helpers_end_when_their_process_is_killed(tmp_path: Path) -> None:
    script = tmp_path / "parent.py"
    script.write_text(
        "import os, signal, sys\n"
        "import numpy as np\n"
        "from test_stretches import SETUP\n"
        "from fpvedit.stretches import MotionReader\n"
        "if __name__ == '__main__':\n"
        "    reader = MotionReader(SETUP, 2)\n"
        "    reader._start_helpers()\n"
        "    print(*[h.process.pid for h in reader._helpers], flush=True)\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    path = os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)])
    ran = subprocess.run(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": path},
    )
    helpers = [int(pid) for pid in ran.stdout.split()]
    assert ran.returncode < 0 and len(helpers) == 2
    end = time.monotonic() + 20
    while any(_runs(pid) for pid in helpers) and time.monotonic() < end:
        time.sleep(0.1)
    assert not any(_runs(pid) for pid in helpers)


def _runs(pid: int) -> bool:
    try:
        return ") Z" not in Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False


def test_how_many_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(HELPERS_SETTING, raising=False)
    monkeypatch.setattr("os.cpu_count", lambda: 24)
    assert helpers_here() == stretches.HELPERS
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    assert helpers_here() == 0
    monkeypatch.setenv(HELPERS_SETTING, "1")
    assert helpers_here() == 1
