"""The throttle and altitude, read from the Betaflight OSD burned into the DVR picture.

The OSD font is not known in advance (and Betaflight's fonts cannot ship with FPVEdit), so
the digits are learned from the recording itself: the flight timer's last digit counts
0-9 once a second. Steps:

The picture is read in the recording's own active area at its own aspect (4:3 analog,
16:9 digital), 720 rows high. How big the characters are comes from the recording: the
spacing of the characters in the wide elements (the timer above all), which `Metrics`
turns into the strip and cell sizes. Analog's 32 px characters are the fixed case.

1. Glyph pixels (bright strokes with a dark outline) present in most sampled frames mark
   the OSD elements: the throttle, the timers, the voltage...
2. One pass at `FPS` keeps only a narrow strip around each element, as stroke strength.
3. The running timer is the element whose tens digit changes every 10 s. Averaged over
   each second, its last digit gives ten digit images in counting order; of the ten ways
   to number them, the one under which the tens digit reads steady and steps up by one at
   each rollover is kept.
4. The throttle is the element whose readings (1-3 right-aligned digits) stay within
   0-100 and change the most. Each character is cut at its fixed screen position and
   matched to the nearest digit (with a few pixels of slack); a reading needs every
   character to match clearly, and a 3-frame majority smooths it.
5. The altitude is the element with one decimal ("12.3m") that starts near the ground and
   then changes smoothly. It is read in the unit shown.

Frames that cannot be read (static, the OSD blanked, analog breakup) stay NaN, never a
guess. What is not on screen gives None.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from fpvedit.media import NO_WINDOW, MediaInfo, Tools
from fpvedit.picture import Area

FloatArray = NDArray[np.float64]
Strip = NDArray[np.float32]

VERSION = 8  # bump when the readings change (it names their cache)
FPS = 12.0  # throttle samples per second
WIDTH, HEIGHT = 960, 720  # a 4:3 picture is read at this size (analog OSD: 32 px a character)
SAMPLES = 150  # frames sampled to find the OSD elements
HD_COLUMNS = 50  # character columns of the digital (MSP DisplayPort) OSD, for a first guess
SQUARE_ENOUGH = 0.04  # aspect within this of 4:3 is read at WIDTH x HEIGHT
NUMBERING_MARGIN = 0.15  # a numbering of the digits other than the first must fit this much better


@dataclass(frozen=True)
class Metrics:
    """Sizes in the picture that is read, all following from the character pitch."""

    width: int  # picture size that is read
    height: int
    pitch: int  # distance between character centres
    strip_h: int  # rows of a glyph strip, centred on its element
    left: int  # columns kept left of an element's right edge ...
    right: int  # ... and right of it
    cell: int  # width of a centred character cut (even)
    slack: int  # pixels a character may sit off its expected place
    trim: int  # columns cut from each side of a digit template
    gap: int  # pixels a character's cell is wider than its ink, for counting characters
    apart: int  # least distance between two character centres
    join: tuple[int, int]  # glyphs this close (across, down) belong to one element

    @staticmethod
    def analog() -> Metrics:
        """The fixed layout of an analog OSD in a 4:3 picture: 30 characters across."""
        return Metrics(WIDTH, HEIGHT, 32, 36, 110, 4, 22, 6, 3, 18, 18, (40, 9))

    @staticmethod
    def scaled(width: int, height: int, pitch: int, glyph_h: int = 0) -> Metrics:
        """Sizes for characters ``pitch`` apart (and glyphs ``glyph_h`` tall, if known)."""

        def of(analog: float) -> int:
            return round(analog * pitch / 32)

        return Metrics(
            width,
            height,
            pitch,
            strip_h=max(36, 2 * round(0.7 * glyph_h)),
            left=of(110),
            right=max(2, of(4)),
            cell=2 * round(0.375 * pitch),
            slack=max(3, of(6)),
            trim=max(2, of(3)),
            gap=of(18),
            apart=max(6, of(18)),
            join=(round(1.25 * pitch), max(3, round(0.2 * pitch))),
        )


@dataclass(frozen=True)
class OsdConfig:
    glyph_level: int = 170  # a glyph stroke is at least this bright ...
    glyph_outline: int = 90  # ... and this much brighter than its darkest 7x7 neighbour
    presence: float = 0.25  # share of sampled frames a glyph pixel shows in
    min_score: float = 0.5  # a character must match its digit at least this well ...
    min_margin: float = 0.03  # ... and this much better than any other digit
    pitch_off: float = 3.0  # px: the characters' true distance is this near the measured one
    pitch_better: float = 1.03  # ... if that fits the digits this many times better
    blank_ink: float = 0.3  # a character with less ink than this share of usual is blank
    # The altitude: seen in this share of the samples, down to the first height and over a
    # range of the second at least, and seldom further than the third from those around it.
    altitude_seen: float = 0.1
    altitude_ground: float = 5.0
    altitude_range: float = 3.0
    altitude_jump: float = 4.0
    altitude_jumps: float = 0.05  # share
    altitude_unit: float = 0.8  # what follows the number is the same this often at least
    # ... and above this height (m), no one number is read in more than this share of them.
    altitude_still: float = 1.0
    altitude_same: float = 0.4


@dataclass(frozen=True)
class Reading:
    """A number on screen, sampled at `fps` from the first video frame; NaN = unread."""

    fps: float
    values: FloatArray

    def between(self, start: float, end: float) -> FloatArray:
        """The samples from ``start`` to ``end`` (seconds), NaN where unread."""
        a, b = max(0, round(start * self.fps)), max(0, round(end * self.fps))
        return self.values[a:b]

    @property
    def coverage(self) -> float:
        return float(np.isfinite(self.values).mean()) if len(self.values) else 0.0


@dataclass(frozen=True)
class Throttle(Reading):
    """Throttle in percent."""


@dataclass(frozen=True)
class Readings:
    """What the OSD told of a recording."""

    throttle: Throttle | None = None
    altitude: Reading | None = None  # in the unit shown: metres, or feet


Box = tuple[int, int, int, int]  # x, y, width, height in the picture that is read


def glyph_pixels(frame: NDArray[np.uint8], config: OsdConfig | None = None) -> NDArray[np.bool_]:
    config = config or OsdConfig()
    darkest = cv2.erode(frame, np.ones((7, 7), np.uint8)).astype(np.int16)
    return (frame >= config.glyph_level) & (darkest < frame.astype(np.int16) - config.glyph_outline)


def strokes(img: NDArray[np.uint8]) -> Strip:
    """Stroke strength of OSD glyphs (bright, outlined), softened; the scenery drops out."""
    a = img.astype(np.float32)
    darkest = cv2.erode(img, np.ones((7, 7), np.uint8)).astype(np.float32)
    s = np.clip((a - 150) / 60, 0, 1) * np.clip((a - darkest - 60) / 60, 0, 1)
    return np.asarray(cv2.GaussianBlur(s, (5, 5), 1.2), dtype=np.float32)


def _presence(frames: list[NDArray[np.uint8]], config: OsdConfig) -> FloatArray:
    """The share of the frames each pixel shows a glyph stroke in."""
    return np.asarray(np.mean([glyph_pixels(f, config) for f in frames], axis=0))


def _elements(presence: FloatArray, config: OsdConfig, metrics: Metrics) -> list[Box]:
    mask = (presence >= config.presence).astype(np.uint8)
    joined = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, metrics.join)
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if 12 <= h <= 80 and w >= 12 and area >= 60:
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def find_elements(
    frames: list[NDArray[np.uint8]],
    config: OsdConfig | None = None,
    metrics: Metrics | None = None,
) -> list[Box]:
    """Boxes of the OSD elements (runs of glyphs on one line) in sampled frames."""
    if not frames:
        return []
    config = config or OsdConfig()
    return _elements(_presence(frames, config), config, metrics or Metrics.analog())


def read_size(area: Area) -> tuple[int, int]:
    """The size an area is read at: 720 rows, as wide as its own aspect (WIDTH for 4:3)."""
    aspect = area.width / max(1, area.height)
    if abs(aspect - WIDTH / HEIGHT) < SQUARE_ENOUGH:
        return WIDTH, HEIGHT
    return max(2, 2 * round(HEIGHT * aspect / 2)), HEIGHT


def _first_guess(width: int, height: int) -> Metrics:
    """Metrics before anything is measured: the analog layout, or the digital 50-column grid."""
    if (width, height) == (WIDTH, HEIGHT):
        return Metrics.analog()
    return Metrics.scaled(width, height, round(width / HD_COLUMNS))


def _estimate_pitch(presence: FloatArray, elements: list[Box], guess: Metrics) -> int:
    """The character pitch the wide elements repeat at (the guess if nothing repeats)."""
    low, high = round(0.75 * guess.pitch), round(1.35 * guess.pitch)
    score = np.zeros(high + 1)
    for x, y, w, h in elements:
        if w < 3 * low or w <= high + low:
            continue  # too few characters to repeat
        profile = presence[y : y + h, x : x + w].sum(axis=0)
        profile = profile - profile.mean()
        auto = np.correlate(profile, profile, mode="full")[len(profile) - 1 :]
        if auto[0] > 0:
            score[low : high + 1] += auto[low : high + 1] / auto[0]
    if not score.max() > 0:
        return guess.pitch
    return int(np.argmax(score))


def plan(
    frames: list[NDArray[np.uint8]], config: OsdConfig | None = None
) -> tuple[Metrics, list[Box]]:
    """The metrics and the OSD elements of a recording, from frames spread over it."""
    config = config or OsdConfig()
    if not frames:
        return Metrics.analog(), []
    height, width = frames[0].shape
    guess = _first_guess(width, height)
    presence = _presence(frames, config)
    elements = _elements(presence, config, guess)
    pitch = _estimate_pitch(presence, elements, guess)
    if guess == Metrics.analog() and abs(pitch - guess.pitch) <= 0.12 * guess.pitch:
        return guess, elements  # the analog OSD, exactly
    glyph_h = int(np.median([h for _, _, _, h in elements])) if elements else 0
    return Metrics.scaled(width, height, pitch, glyph_h), elements


def characters(width: int, metrics: Metrics | None = None) -> int:
    """Characters in an element this many pixels wide."""
    metrics = metrics or Metrics.analog()
    return max(1, round((width + metrics.gap) / metrics.pitch))


def strip_of(frame: NDArray[np.uint8], box: Box, metrics: Metrics | None = None) -> Strip:
    """The stroke strip of one element: ``strip_h`` rows around its middle, ``left`` columns
    left of its right edge (zero beyond the picture)."""
    m = metrics or Metrics.analog()
    x, y, w, h = box
    mid, right = y + h // 2, x + w
    pad = np.pad(frame, ((m.strip_h, m.strip_h), (m.left, m.right)))
    rows = slice(mid + m.strip_h - m.strip_h // 2, mid + m.strip_h + m.strip_h // 2)
    cols = slice(right, right + m.left + m.right)
    return strokes(np.ascontiguousarray(pad[rows, cols]))


def _norm(a: NDArray[np.float32]) -> NDArray[np.float32]:
    v = a - a.mean(axis=(-2, -1), keepdims=True)
    return np.asarray(v / (np.linalg.norm(v, axis=(-2, -1), keepdims=True) + 1e-6), np.float32)


def _centres(profile: FloatArray, apart: int) -> list[int]:
    """Column peaks of a smoothed ink profile, at least ``apart`` apart."""
    p = np.convolve(profile, np.ones(9) / 9, mode="same")
    if not p.max() > 0:
        return []
    picked: list[int] = []
    for i in np.argsort(-p):
        if p[i] < 0.25 * p.max():
            break
        if all(abs(int(i) - j) >= apart for j in picked):
            picked.append(int(i))
    return sorted(picked)


def _cut(s: Strip, centre: int, m: Metrics, slack: int = 0) -> Strip:
    cell = m.cell
    pad = np.pad(s, ((slack, slack), (cell + slack, cell + slack)))
    c = centre + cell + slack
    return pad[:, c - cell // 2 - slack : c + cell // 2 + slack]


def _flips(cells: NDArray[np.float32], fps: int) -> int:
    """Where in each second a 1 Hz counter's last digit changes, as a frame."""
    n = _norm(cells).reshape(len(cells), -1)
    change = 1 - (n[1:] * n[:-1]).sum(axis=1)
    return int(np.argmax([change[p::fps].mean() for p in range(fps)])) + 1


def _per_second(cells: NDArray[np.float32], fps: int, phase: int) -> NDArray[np.float32]:
    """The cell averaged over each second, the seconds starting at frame ``phase``."""
    starts = np.arange(phase, len(cells) - fps + 1, fps)
    if not len(starts):
        return np.zeros((0, *cells.shape[1:]), np.float32)
    return np.stack([cells[s + 1 : s + fps - 1].mean(axis=0) for s in starts]).astype(np.float32)


@dataclass(frozen=True)
class _Timer:
    last: NDArray[np.float32]  # per second
    tens: NDArray[np.float32]
    rollovers: NDArray[np.int64]  # seconds at which the tens digit changed
    pitch: int


def _timer(strips: NDArray[np.float32], fps: int, m: Metrics) -> _Timer | None:
    cs = _centres(strips.mean(axis=0).sum(axis=0).astype(np.float64), m.apart)
    if len(cs) < 2:
        return None
    seconds = np.stack([_cut(s, cs[-1], m) for s in strips])
    phase = _flips(seconds, fps)  # the tens change too seldom to tell when
    last = _per_second(seconds, fps, phase)
    tens = _per_second(np.stack([_cut(s, cs[-2], m) for s in strips]), fps, phase)
    if len(tens) < 12:
        return None
    nt = _norm(tens)
    same = (nt[1:] * nt[:-1]).sum(axis=(1, 2))
    # A rollover is a clear drop below how steady the tens digit usually is.
    rollovers = np.flatnonzero(same < float(np.median(same)) - 0.2) + 1
    return _Timer(last, tens, rollovers, cs[-1] - cs[-2])


def _regular(rollovers: NDArray[np.int64]) -> list[int]:
    """Rollovers with another exactly 10 s later or earlier (a running timer)."""
    found = set(int(r) for r in rollovers)
    return sorted(r for r in found if r + 10 in found or r - 10 in found)


def learn_digits(timer: _Timer) -> tuple[float, NDArray[np.float32]] | None:
    """Templates for 0-9 from a running timer, and how well they read it (0-3); None for
    something that does not count the seconds. The tens digit rolling over means the last
    digit is 0, so that numbering stands unless another fits clearly better (a short
    flight, with tens digits 0-2 only, cannot tell the numberings apart by itself)."""
    regular = _regular(timer.rollovers)
    if not regular:
        return None
    r0 = regular[0]
    by_phase = np.zeros((10, *timer.last.shape[1:]), np.float32)
    counts = np.zeros(10)
    for k in range(len(timer.last)):
        by_phase[(k - r0) % 10] += timer.last[k]
        counts[(k - r0) % 10] += 1
    if counts.min() == 0:
        return None
    by_phase /= counts[:, None, None]
    # A clock's last digit is another one every second, and the same one every ten.
    last = _norm(timer.last).reshape(len(timer.last), -1)
    likest = (last @ _norm(by_phase).reshape(10, -1).T).argmax(axis=1)
    ink = timer.tens.reshape(len(timer.tens), -1).sum(axis=1)
    shown = ink >= 0.3 * np.median(ink)  # off the screen, it says nothing
    counting = float((likest == (np.arange(len(last)) - r0) % 10)[shown].mean())
    if counting < 0.5:
        return None
    best: tuple[float, NDArray[np.float32]] | None = None
    tens = _norm(timer.tens).reshape(len(timer.tens), -1)
    rolled = np.isin(np.arange(1, len(timer.tens)), timer.rollovers)
    both = shown[1:] & shown[:-1]
    for offset in range(10):
        temps = np.roll(by_phase, offset, axis=0)
        read = (tens @ _norm(temps).reshape(10, -1).T).argmax(axis=1)
        steps = np.diff(read)
        follows = np.where(rolled, steps % 6 == 1, steps == 0)[both].mean()
        fit = float(follows + (read[shown] <= 5).mean() + counting)
        if best is None or fit > best[0] + NUMBERING_MARGIN:
            best = (fit, temps)
    return best


def read_values(
    strips: NDArray[np.float32],
    digits: NDArray[np.float32],
    pitch: int,
    m: Metrics,
    config: OsdConfig | None = None,
) -> FloatArray:
    """Read a right-aligned number of 1-3 digits in every strip; NaN where unclear."""
    config = config or OsdConfig()
    cs = _centres(strips.mean(axis=0).sum(axis=0).astype(np.float64), m.apart)
    out = np.full(len(strips), np.nan)
    if not cs:
        return out
    right = cs[-1]
    places = [c for c in (right - 2 * pitch, right - pitch, right) if c >= 0]
    core = digits[:, m.slack : digits.shape[1] - m.slack, m.trim : m.cell - m.trim]
    usual = float(np.median([_cut(s, right, m).sum() for s in strips]))
    for i, s in enumerate(strips):
        if _cut(s, right, m).sum() < config.blank_ink * usual:
            continue  # right-aligned: the last character always has ink
        text, ok = "", True
        for c in places:
            cell = _cut(s, c, m)
            if cell.sum() < config.blank_ink * usual:
                if text:
                    ok = False  # a gap inside the number
                continue
            big = _cut(s, c, m, m.slack)
            scores = np.array([cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED).max() for t in core])
            top = np.sort(scores)
            if top[-1] < config.min_score or top[-1] - top[-2] < config.min_margin:
                ok = False
                break
            text += str(int(scores.argmax()))
        if ok and text and int(text) <= 100:
            out[i] = float(int(text))
    return _majority(out)


def _majority(values: FloatArray) -> FloatArray:
    """Each sample becomes the value at least two of its three neighbours agree on."""
    out = values.copy()
    for i in range(1, len(values) - 1):
        window = values[i - 1 : i + 2]
        window = window[np.isfinite(window)]
        if len(window) >= 2:
            seen, counts = np.unique(window, return_counts=True)
            if counts.max() >= 2:
                out[i] = seen[counts.argmax()]
    return out


@dataclass(frozen=True)
class Digits:
    """The digits 0-9 as a recording draws them."""

    timer: Box  # the element they were learned from
    images: NDArray[np.float32]
    pitch: int


def digits_of(
    elements: list[Box], strips: dict[Box, NDArray[np.float32]], fps: int, m: Metrics
) -> Digits | None:
    """The digits learned from the running timer (four digits and a colon, often with an icon
    or a short word before them); None without one."""
    best: tuple[float, Digits] | None = None
    for box in elements:
        if not 5 <= characters(box[2], m) <= 8:
            continue
        timer = _timer(strips[box], fps, m)
        if timer is None or len(_regular(timer.rollovers)) < 2:
            continue
        # Another number may seem to count for a while, but does not read as a clock.
        learned = learn_digits(timer)
        if learned is not None and (best is None or learned[0] > best[0]):
            best = (learned[0], Digits(box, learned[1], timer.pitch))
    return best[1] if best is not None else None


def find_throttle(
    elements: list[Box],
    strips: dict[Box, NDArray[np.float32]],
    fps: int,
    config: OsdConfig | None = None,
    metrics: Metrics | None = None,
    digits: Digits | None = None,
) -> tuple[Box, FloatArray] | None:
    """The throttle element and its readings, given every element's strips."""
    m = metrics or Metrics.analog()
    digits = digits or digits_of(elements, strips, fps, m)
    if digits is None:
        return None
    best: tuple[float, Box, FloatArray] | None = None
    for box in elements:
        if box == digits.timer or not 1 <= characters(box[2], m) <= 3:
            continue
        values = read_values(strips[box], digits.images, digits.pitch, m, config)
        read = np.isfinite(values)
        if read.mean() < 0.2 or float(np.nanstd(values)) <= 5:
            continue
        changes = float(np.mean(np.diff(values[read]) != 0))
        score = float(read.mean()) * changes
        if best is None or score > best[0]:
            best = (score, box, values)
    return (best[1], best[2]) if best is not None else None


LINE = 9  # characters of a line kept for the altitude: its label, "-123.4" and the unit


def line_of(frame: NDArray[np.uint8], box: Box, m: Metrics) -> NDArray[np.uint8]:
    """The strokes of the line an element starts, from its left edge on (0-255)."""
    x, y, _, h = box
    top, left = y + h // 2 - m.strip_h // 2 - m.slack, x - m.pitch // 2
    rows, cols = m.strip_h + 2 * m.slack, (LINE + 1) * m.pitch
    out = np.zeros((rows, cols), np.uint8)
    a, b = max(0, top), max(0, left)
    piece = frame[a : top + rows, b : left + cols]
    out[a - top : a - top + piece.shape[0], b - left : b - left + piece.shape[1]] = piece
    return np.asarray(strokes(out) * 255, np.uint8)


BLANK, OTHER = -1, -2  # what a character is when it is not a digit


def _line_digits(
    lines: NDArray[np.uint8], digits: Digits, m: Metrics, config: OsdConfig
) -> NDArray[np.int64]:
    """What each character of every line is, on the grid that shows the most digits."""
    core = digits.images[:, m.slack : digits.images.shape[1] - m.slack, m.trim : m.cell - m.trim]
    high, wide = core.shape[1:]
    fits = np.empty(
        (len(lines), 10, lines.shape[1] - high + 1, lines.shape[2] - wide + 1), np.float32
    )
    for i, line in enumerate(lines):
        image = line.astype(np.float32)
        for d, digit in enumerate(core):
            fits[i, d] = cv2.matchTemplate(image, digit, cv2.TM_CCOEFF_NORMED)
    best = fits.max(axis=1)
    # The characters stand a fraction of a pixel further apart than whole ones (25.6 in a
    # screen of 50), which over a line comes to half of one.
    clear = np.maximum(best - config.min_score, 0.0).mean(axis=0)  # letters fit a digit a bit
    cells = fits.shape[3] // m.pitch
    clear = np.pad(clear, ((0, 0), (0, 2 * m.pitch)))
    fitted = (0.0, 0, np.zeros(cells, np.int64))
    off = np.arange(-config.pitch_off, config.pitch_off + 0.01, 0.2)
    for pitch in m.pitch + off[np.argsort(np.abs(off), kind="stable")]:
        steps = np.round(np.arange(cells) * pitch).astype(np.int64)
        grid = np.stack([clear[:, step : step + m.pitch] for step in steps]).sum(axis=0)
        row, column = (int(v) for v in np.unravel_index(int(grid.argmax()), grid.shape))
        if grid[row, column] > fitted[0] * config.pitch_better:
            fitted = (float(grid[row, column]), row, column + steps)
    _, row, places = fitted
    near = max(1, m.slack // 3)
    ink = lines.astype(np.float32).sum(axis=1).cumsum(axis=1)
    found = np.full((len(lines), cells), OTHER)
    amounts = np.empty((len(lines), cells))
    for k in range(cells):
        at = min(int(places[k]), fits.shape[3] - 1)
        window = fits[:, :, max(0, row - near) : row + near + 1, max(0, at - near) : at + near + 1]
        scores = window.max(axis=(2, 3))
        ranked = np.sort(scores, axis=1)
        sure = ranked[:, -1] >= config.min_score
        sure &= ranked[:, -1] - ranked[:, -2] >= config.min_margin
        found[sure, k] = scores.argmax(axis=1)[sure]
        amounts[:, k] = ink[:, min(at + wide, ink.shape[1]) - 1] - ink[:, at]
    if (found >= 0).any():
        found[amounts < config.blank_ink * float(np.median(amounts[found >= 0]))] = BLANK
    return found


def _decimal(line: Sequence[int], first: int) -> tuple[float, int]:
    """The number with one decimal that starts at character ``first``, and the character
    after it (a unit may look like a digit); NaN if there is no such number."""
    nothing = (math.nan, OTHER)
    k, text = first, ""
    negative = line[k] == BLANK  # a minus has as little ink as a blank
    k += negative
    while k < len(line) and line[k] >= 0:
        text += str(line[k])
        k += 1
    if not 1 <= len(text) <= 3 or k + 1 >= len(line):
        return nothing
    if line[k] != BLANK or line[k + 1] < 0:  # the point, then a digit
        return nothing
    value = float(f"{text}.{line[k + 1]}")
    rest = [*line[k + 2 : k + 4], BLANK, BLANK]
    if rest[1] >= 0:
        return nothing
    return -value if negative else value, rest[0] if rest[0] >= 0 else BLANK


def read_altitude(
    lines: NDArray[np.uint8],
    digits: Digits,
    fps: float,
    m: Metrics,
    config: OsdConfig | None = None,
) -> FloatArray | None:
    """The altitude on each line (`line_of`), NaN where unread; None if it is not one."""
    config = config or OsdConfig()
    if len(lines) == 0:
        return None
    read = [[int(c) for c in row] for row in _line_digits(lines, digits, m, config)]
    # The number starts after the label, where most lines read as one. The label may look
    # like a digit itself, so of two starts as good the later is right.
    starts = [[_decimal(row, first) for row in read] for first in range(min(4, len(read[0])))]
    numbers = max(
        reversed(starts), key=lambda tried: sum(not math.isnan(value) for value, _ in tried)
    )
    # What follows the number is its unit, always the same; more decimals would change.
    after = [mark for value, mark in numbers if not math.isnan(value) and mark >= 0]
    unit = max(set(after), key=after.count) if after else BLANK
    if after.count(unit) < config.altitude_unit * len(after):
        return None
    values = np.array([v if mark in (unit, BLANK) else math.nan for v, mark in numbers])
    values, jumps = _smooth(values, round(fps / 4), config.altitude_jump)
    known = values[np.isfinite(values)]
    if (
        len(known) < max(1.0, config.altitude_seen * len(values))
        or jumps > config.altitude_jumps
        or known.min() > config.altitude_ground
        or np.ptp(known) < config.altitude_range
        or _stuck(known, config)
    ):
        return None
    return values


def _stuck(known: FloatArray, config: OsdConfig) -> bool:
    """Whether one number is read far more than a flight could stay at that height: on one
    recording four different small numbers all read as 7.2."""
    said, times = np.unique(known[known > config.altitude_still], return_counts=True)
    return len(said) > 0 and int(times.max()) > config.altitude_same * len(known)


def _smooth(values: FloatArray, reach: int, jump: float) -> tuple[FloatArray, float]:
    """``values`` without those that stray over ``jump`` from the ones within ``reach``
    samples, and the share that did."""
    out = values.copy()
    known = np.flatnonzero(np.isfinite(values))
    for i in known:
        around = values[max(0, i - reach) : i + reach + 1]
        if abs(values[i] - float(np.nanmedian(around))) > jump:
            out[i] = np.nan
    lost = len(known) - int(np.isfinite(out).sum())
    return out, lost / max(1, len(known))


def _decode(
    tools: Tools, info: MediaInfo, area: Area, rate: str, size: tuple[int, int]
) -> Iterator[NDArray[np.uint8]]:
    """Gray frames of the active picture at ``size``, at the FFmpeg ``fps`` rate."""
    width, height = size
    args = [
        *(tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error"),
        *("-i", str(info.path), "-map", f"0:{info.video.index}", "-an", "-sn", "-dn"),
        *("-vf", f"{area.crop_filter},scale={width}:{height},fps={rate},format=gray"),
        *("-f", "rawvideo", "-pix_fmt", "gray", "-"),
    ]
    frame_bytes = width * height
    with subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW
    ) as process:
        stdout = process.stdout
        if stdout is None:
            return
        while True:
            raw = stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            yield np.frombuffer(raw, np.uint8).reshape(height, width)


def read_osd(
    tools: Tools,
    info: MediaInfo,
    area: Area,
    *,
    progress: Callable[[float], None] | None = None,
    config: OsdConfig | None = None,
) -> Readings:
    """Read the throttle and the altitude of a recording, where they are on screen."""
    duration = info.duration or 0.0
    if duration <= 0:
        return Readings()
    size = read_size(area)
    sample_rate = f"{min(FPS, SAMPLES / duration):.4f}"
    metrics, elements = plan(list(_decode(tools, info, area, sample_rate, size)), config)
    expected = max(1, int(duration * FPS))

    def frames() -> Iterator[NDArray[np.uint8]]:
        for count, frame in enumerate(_decode(tools, info, area, f"{FPS:g}", size)):
            yield frame
            if progress is not None and count % 60 == 0:
                progress(min(1.0, count / expected))

    return read_frames(frames(), metrics, elements, config) if elements else Readings()


def read_frames(
    frames: Iterable[NDArray[np.uint8]],
    metrics: Metrics,
    elements: list[Box],
    config: OsdConfig | None = None,
) -> Readings:
    """What the ``elements`` (`plan`) say in frames taken `FPS` times a second."""
    strips: dict[Box, list[Strip]] = {box: [] for box in elements}
    lines: dict[Box, list[NDArray[np.uint8]]] = {
        box: [] for box in elements if 3 <= characters(box[2], metrics) <= LINE
    }
    for frame in frames:
        for box in elements:
            strips[box].append(strip_of(frame, box, metrics))
        for box in lines:
            lines[box].append(line_of(frame, box, metrics))
    stacked = {box: np.stack(s) for box, s in strips.items() if s}
    digits = digits_of(elements, stacked, int(FPS), metrics) if stacked else None
    if digits is None:
        return Readings()
    found = find_throttle(elements, stacked, int(FPS), config, metrics, digits)
    best: FloatArray | None = None
    for box, line in lines.items():
        if box == digits.timer or (found is not None and box == found[0]):
            continue
        values = read_altitude(np.stack(line), digits, FPS, metrics, config)
        if values is not None and (
            best is None or np.isfinite(values).sum() > np.isfinite(best).sum()
        ):
            best = values
    return Readings(
        Throttle(FPS, found[1]) if found is not None else None,
        Reading(FPS, best) if best is not None else None,
    )
