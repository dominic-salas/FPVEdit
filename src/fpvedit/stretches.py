"""The motion of a whole recording, measured in stretches by several processes at once.

Finding how the camera moved between two frames is most of the work of measuring a
recording, and it needs only the few frames before them. So the small grey frames are cut
into stretches of `STRETCH`, each with the `LEAD` frames before it to start from, and every
stretch goes to a helper process that has nothing to do. The stretches are the same with
helpers and without, and so is the answer.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from types import TracebackType
from typing import Self

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.motion import OTHER, Lens, MotionConfig, MotionEstimator

FloatArray = NDArray[np.float64]
GrayFrame = NDArray[np.uint8]

STRETCH = 300  # frames
LEAD = 20  # frames measured before a stretch, whose answers are left out
HELPERS = 3  # with the process that reads the frames, the CPUs one analysis is given
HELPERS_SETTING = "FPVEDIT_MOTION_HELPERS"  # a number, to use fewer (0: none) or more


@dataclass(frozen=True)
class MotionSetup:
    """What a `MotionEstimator` is made from, small enough to hand to another process."""

    size: tuple[int, int]
    usable: NDArray[np.bool_]
    fps: float
    config: MotionConfig
    lens: Lens | None
    frame_rate: float | None

    def measure(self, frames: GrayFrame, lead: int) -> FloatArray:
        """A row for each of ``frames`` after the first ``lead``: its motion since the frame
        before it, NaN for the first frame of a recording."""
        estimator = MotionEstimator(
            *self.size, self.usable, self.fps, self.config, self.lens, self.frame_rate
        )
        rows = np.full((len(frames), OTHER.stop), np.nan)
        for index in range(1, len(frames)):
            rows[index] = estimator(frames[index - 1], frames[index])
        return rows[lead:]


def helpers_here() -> int:
    """How many helper processes this computer has room for."""
    asked = os.environ.get(HELPERS_SETTING, "")
    if asked.isdigit():
        return int(asked)
    if multiprocessing.current_process().daemon:  # it may not start processes of its own
        return 0
    return HELPERS if (os.cpu_count() or 1) > HELPERS else 0


@dataclass
class _Stretch:
    number: int
    lead: int
    frames: GrayFrame


@dataclass
class _Helper:
    process: BaseProcess
    line: Connection
    busy: _Stretch | None = None


class MotionReader:
    """Takes a recording's small frames one by one and gives the motion of them all.

    Use it in a ``with`` block: the helpers end with it, whatever happens inside.
    """

    def __init__(self, setup: MotionSetup, helpers: int | None = None) -> None:
        self._setup = setup
        self._room = helpers_here() if helpers is None else helpers
        self._helpers: list[_Helper] = []
        self._frames: list[GrayFrame] = []  # of the stretch being filled, its lead first
        self._lead = 0
        self._first: _Stretch | None = None  # kept until there is more: see `_filled`
        self._count = 0
        self._rows: dict[int, FloatArray] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for helper in self._helpers:
            helper.line.close()
            helper.process.terminate()
        for helper in self._helpers:
            helper.process.join()
        self._helpers.clear()

    def add(self, frame: GrayFrame) -> None:
        self._frames.append(frame)
        if len(self._frames) - self._lead == STRETCH:
            self._filled()

    def finish(self) -> FloatArray:
        """The motion of every frame added, one row each."""
        if len(self._frames) > self._lead:
            self._filled()
        if self._first is not None:  # a short recording is not worth starting helpers for
            self._measure(self._first)
        while any(helper.busy for helper in self._helpers):
            self._collect()
        rows = [self._rows[number] for number in range(self._count)]
        return np.concatenate(rows) if rows else np.empty((0, OTHER.stop))

    def _filled(self) -> None:
        stretch = _Stretch(self._count, self._lead, np.stack(self._frames))
        self._count += 1
        self._frames = self._frames[-LEAD:]
        self._lead = len(self._frames)
        if stretch.number == 0:
            self._first = stretch
            return
        if self._first is not None:
            first, self._first = self._first, None
            self._start_helpers()
            self._hand_out(first)
        self._hand_out(stretch)

    def _start_helpers(self) -> None:
        context = multiprocessing.get_context("spawn")  # the same on Windows and Linux
        for _ in range(self._room):
            ours, theirs = context.Pipe()
            process = context.Process(target=_help, args=(theirs, self._setup), daemon=True)
            try:
                process.start()
            except OSError:  # no room for another process: go on with those there are
                ours.close()
                return
            finally:
                theirs.close()
            self._helpers.append(_Helper(process, ours))

    def _hand_out(self, stretch: _Stretch) -> None:
        """Give ``stretch`` to a helper, once one is free; without helpers do it here."""
        while self._helpers:
            free = next((helper for helper in self._helpers if helper.busy is None), None)
            if free is None:
                self._collect()
                continue
            try:
                free.line.send((stretch.frames, stretch.lead))
            except OSError:
                self._lose(free)
                continue
            free.busy = stretch
            return
        self._measure(stretch)

    def _collect(self) -> None:
        """Wait for a helper to be done and take its answer."""
        lines = {helper.line: helper for helper in self._helpers if helper.busy is not None}
        for line in wait(list(lines)):
            helper = lines[line]  # type: ignore[index]
            stretch, helper.busy = helper.busy, None
            if stretch is None:  # pragma: no cover - only busy helpers are waited for
                continue
            try:
                answer = helper.line.recv()
            except (EOFError, OSError):  # it was ended, say for want of memory
                self._lose(helper)
                self._measure(stretch)
                continue
            if isinstance(answer, BaseException):
                raise answer
            self._rows[stretch.number] = answer

    def _lose(self, helper: _Helper) -> None:
        self._helpers.remove(helper)
        helper.line.close()
        helper.process.terminate()
        helper.process.join()

    def _measure(self, stretch: _Stretch) -> None:
        self._rows[stretch.number] = self._setup.measure(stretch.frames, stretch.lead)


def _help(line: Connection, setup: MotionSetup) -> None:
    """A helper: measures the stretches it is sent until the other end is closed, also when
    the process there was ended without a word."""
    cv2.setNumThreads(1)  # the other CPUs have a helper each
    with contextlib.suppress(EOFError, OSError, KeyboardInterrupt):
        while True:
            frames, lead = line.recv()
            try:
                answer: FloatArray | Exception = setup.measure(frames, lead)
            except Exception as error:
                answer = error
            line.send(answer)
