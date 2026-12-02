"""Combo scoring for a flight replay: each trick's points, chains of linked tricks, and a
rating word per chain, in the spirit of skateboarding games.

A trick is a fast turn (named by `tricks.py`, or by gravity when `attitude.py` measured
it), a power loop, a tic-toc, a trippy spin or a close pass. Tricks that follow each other
within ``link_gap_s`` with no reset between them (hovering, cruising with nothing turning,
lost footage) form one combo. A combo is worth the sum of its tricks times how many there
are, up to ``max_multiplier``. Close passes add to a combo but never make one alone. A
crash before the next trick bails it and it scores nothing. The same trick is worth less
each time it comes back in a flight, so variety pays, and a trick flown as one
smooth rotation earns a bonus.

Every number here comes from the motion the analysis measured, so the same recording
always gives the same score. The names are descriptions of the rotation (`tricks.py`), not
a recognised trick.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import fast_turns
from fpvedit.flight import rolling_median, runs
from fpvedit.rating import ClipSignals
from fpvedit.tricks import (
    TRIPPY,
    TrickConfig,
    name_fast_turn,
    name_measured,
    power_loop_frames,
    tic_toc_frames,
    trippy_frames,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

COMBO_VERSION = 1
# Points for a turn by how many whole turns it went: half, full, one and a half, double...
SIZE_POINTS = ((0.5, 100), (1.0, 250), (1.5, 400), (2.0, 600), (2.5, 900), (3.0, 1200))
# Tricks whose points do not come from their size.
FIXED_POINTS = {
    "power loop": 300,
    "tic-toc": 300,
    TRIPPY: 350,
    "tornado dive": 450,
    "close pass": 150,
}
# Two axes at once, or rolls strung together, are worth more than a plain turn that size.
STYLE_BONUS = {
    "rodeo flip": 1.6,
    "hurricane flip": 1.6,
    "makita flip": 1.6,
    "inverted yaw spin": 1.6,
    "corkscrew": 1.3,
}
# The rating word under a combo, by its points: (below this, word, colour as RRGGBB).
WORDS = (
    (500, "OK!", "7CF2FF"),
    (1_500, "NICE!", "57FF6B"),
    (4_000, "GREAT!", "FFE135"),
    (10_000, "AWESOME!", "FF7A1A"),
    (None, "INSANE!!", "FF2D95"),
)
BAIL = "BAIL!"


@dataclass(frozen=True)
class ComboConfig:
    link_gap_s: float = 2.5  # the next trick starts this soon after the last one ends
    reset_s: float = 1.0  # this long idle between tricks ends the combo
    idle_rate: float = 25.0  # deg/s: below this and `idle_speed` the quad is idling
    idle_speed: float = 0.12  # picture widths/s
    full_turn_deg: float = 240.0  # what a full flip measures from the picture (blur)
    min_turns: float = 0.5  # smaller turns are not tricks
    repeat_values: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25)  # the same trick again
    clean_bonus: float = 0.25
    clean_dip: float = 0.5  # a turn whose rate falls below this share of its peak ...
    clean_rise: float = 0.8  # ... and rises again above this share is not clean
    bail_after_s: float = 2.5  # a crash this soon after a combo's last trick bails it
    pass_floor: float = 1.0  # close pass: approach rate (1/s) above this ...
    pass_quantile: float = 0.95  # ... and above this quantile of the flight ...
    pass_prominence: float = 0.75  # ... and this far above the median over ...
    pass_baseline_s: float = 4.0  # ... this long around it
    pass_gap_s: float = 1.5
    max_multiplier: int = 10  # a combo's points are its tricks' sum times at most this


@dataclass(frozen=True)
class Trick:
    start: float  # seconds
    end: float
    name: str
    turns: float  # how many whole turns (0 for tricks scored by kind)
    clean: bool
    points: int  # after repeats and the clean bonus


@dataclass(frozen=True)
class Combo:
    tricks: tuple[Trick, ...]
    points: int  # sum of the tricks times how many there are; 0 when bailed
    word: str
    colour: str  # RRGGBB
    bailed: bool = False

    @property
    def start(self) -> float:
        return self.tricks[0].start

    @property
    def end(self) -> float:
        return self.tricks[-1].end

    @property
    def chain(self) -> str:
        """The tricks in order, repeats grouped: "Back flip x3 + Roll x2"."""
        parts: list[tuple[str, int]] = []
        for trick in self.tricks:
            if parts and parts[-1][0] == trick.name:
                parts[-1] = (trick.name, parts[-1][1] + 1)
            else:
                parts.append((trick.name, 1))
        return " + ".join(
            f"{title(name)} x{count}" if count > 1 else title(name) for name, count in parts
        )


@dataclass(frozen=True)
class ComboRun:
    version: int
    combos: tuple[Combo, ...] = field(default_factory=tuple)

    @property
    def total(self) -> int:
        return sum(c.points for c in self.combos)

    @property
    def best(self) -> Combo | None:
        scored = [c for c in self.combos if not c.bailed]
        return max(scored, key=lambda c: c.points) if scored else None


def title(name: str) -> str:
    """A trick name as shown on screen: "back flip" -> "Back flip"."""
    return name[:1].upper() + name[1:]


def shorten_chain(chain: str, limit: int) -> str:
    """The end of a combo's chain that fits on one line of ``limit`` letters."""
    if len(chain) <= limit:
        return chain
    parts = chain.split(" + ")
    while len(parts) > 1 and len(" + ".join(["...", *parts])) > limit:
        parts.pop(0)
    return " + ".join(["...", *parts])


def size_points(turns: float) -> int:
    """Points for a turn of ``turns`` whole turns (rounded down to a half)."""
    points = 0
    for size, value in SIZE_POINTS:
        if turns + 1e-9 >= size:
            points = value
    return points


def word_for(points: int) -> tuple[str, str]:
    for below, word, colour in WORDS:
        if below is None or points < below:
            return word, colour
    raise AssertionError("WORDS ends with an open bound")


def is_clean(rate: FloatArray, config: ComboConfig) -> bool:
    """One smooth rotation: the rate rises and falls once, without dropping away and
    picking up again in the middle."""
    if len(rate) < 3:
        return True
    peak = float(np.max(rate))
    if peak <= 0:
        return False
    low, high = config.clean_dip * peak, config.clean_rise * peak
    above, dipped = False, False
    for value in rate:
        if value >= high:
            if dipped:
                return False
            above = True
        elif above and value < low:
            dipped = True
    return True


def find_tricks(
    signals: ClipSignals,
    usable: BoolArray,
    config: ComboConfig | None = None,
    trick_config: TrickConfig | None = None,
) -> list[tuple[float, float, str, float, bool]]:
    """Every trick in usable footage, in time order: (start s, end s, name, whole turns,
    clean). Points come later, once repeats are known (`score_combos`)."""
    config = config or ComboConfig()
    trick_config = trick_config or TrickConfig()
    fps = signals.fps
    rotation = np.nan_to_num(signals.rotation)
    confidence = np.nan_to_num(signals.confidence)
    rate = np.linalg.norm(rotation, axis=1)
    found: list[tuple[float, float, str, float, bool]] = []
    taken = np.zeros(len(rotation), dtype=bool)

    def inside(start: int, end: int) -> bool:
        return bool(usable[start:end].mean() >= 0.8) if end > start else False

    trippy = trippy_frames(rotation, confidence, np.nan_to_num(signals.approach), fps) & usable
    for start, end in runs(trippy):
        found.append((start / fps, end / fps, TRIPPY, 0.0, True))
        taken[start:end] = True
    for start, end in tic_toc_frames(rotation, fps, trick_config):
        if inside(start, end) and not taken[start:end].any():
            found.append((start / fps, end / fps, "tic-toc", 0.0, True))
            taken[start:end] = True
    for start, end in fast_turns(rotation, fps):
        if not inside(start, end) or taken[start:end].any():
            continue
        peak = start + int(np.argmax(rate[start:end]))
        turn = signals.attitude.turn_at(peak / fps) if signals.attitude else None
        if turn is not None and turn.checked and signals.attitude is not None:
            name = name_measured(turn, signals.attitude, trick_config)
            turns = turn.degrees / 360.0
        else:
            name = name_fast_turn(rotation, confidence, peak, fps, trick_config)
            turns = float(np.linalg.norm(rotation[start:end].sum(axis=0))) / fps
            turns /= config.full_turn_deg
        if turns + 1e-9 < config.min_turns:
            continue
        clean = is_clean(rate[start:end], config)
        found.append((start / fps, end / fps, name, turns, clean))
        taken[start:end] = True
    loops = power_loop_frames(rotation, usable, fps, trick_config) > 0
    for start, end in runs(loops):
        if not taken[start:end].any():
            found.append((start / fps, end / fps, "power loop", 0.0, True))
            taken[start:end] = True
    approach = np.nan_to_num(signals.approach)
    if usable.any():
        # As the montage finds them: fast, and sudden against the flying around it.
        close = max(config.pass_floor, float(np.quantile(approach[usable], config.pass_quantile)))
        baseline = rolling_median(approach, max(1, round(config.pass_baseline_s * fps)))
        sudden = usable & ~taken & (approach - baseline >= config.pass_prominence)
        sudden &= approach >= close
        gap = max(1, round(config.pass_gap_s * fps))
        for start, end in runs(sudden):
            index = start + int(np.argmax(approach[start:end]))
            time = index / fps
            if not found or all(abs(time - f[0]) * fps >= gap for f in found):
                found.append((time - 0.25, time + 0.25, "close pass", 0.0, True))
    return sorted(found)


def _points(name: str, turns: float) -> int:
    if name in FIXED_POINTS:
        return FIXED_POINTS[name]
    return round(size_points(turns) * STYLE_BONUS.get(name, 1.0))


def _reset_between(
    end: float, start: float, signals: ClipSignals, usable: BoolArray, config: ComboConfig
) -> bool:
    """Whether the flying between two tricks broke the combo: footage lost, or idling for
    ``reset_s`` or more."""
    fps = signals.fps
    low, high = round(end * fps), round(start * fps)
    if high <= low:
        return False
    if not usable[low:high].all():
        return True
    idle = (np.nan_to_num(signals.rate[low:high]) < config.idle_rate) & (
        np.nan_to_num(signals.speed[low:high]) < config.idle_speed
    )
    longest = max((b - a for a, b in runs(idle)), default=0)
    return longest >= config.reset_s * fps


def score_combos(
    signals: ClipSignals, usable: BoolArray, config: ComboConfig | None = None
) -> ComboRun:
    """The combos of one recording, in time order."""
    config = config or ComboConfig()
    found = find_tricks(signals, usable, config)
    seen: dict[str, int] = {}
    tricks: list[Trick] = []
    for start, end, name, turns, clean in found:
        count = seen.get(name, 0)
        seen[name] = count + 1
        repeat = config.repeat_values[min(count, len(config.repeat_values) - 1)]
        value = _points(name, turns) * repeat * (1.0 + config.clean_bonus * clean)
        tricks.append(Trick(start, end, name, turns, clean, round(value)))
    groups: list[list[Trick]] = []
    for trick in tricks:
        last = groups[-1][-1] if groups else None
        linked = (
            last is not None
            and trick.start - last.end <= config.link_gap_s
            and not _reset_between(last.end, trick.start, signals, usable, config)
            and not any(last.end <= c < trick.start for c in signals.crashes)
        )
        if linked:
            groups[-1].append(trick)
        else:
            groups.append([trick])
    combos = []
    for group in groups:
        if all(t.name == "close pass" for t in group):
            continue  # passes add to a combo but do not make one on their own
        end = group[-1].end
        bailed = any(group[0].start <= c <= end + config.bail_after_s for c in signals.crashes)
        multiplier = min(len(group), config.max_multiplier)
        points = 0 if bailed else sum(t.points for t in group) * multiplier
        word, colour = (BAIL, "FF3B3B") if bailed else word_for(points)
        combos.append(Combo(tuple(group), points, word, colour, bailed))
    return ComboRun(COMBO_VERSION, tuple(combos))


def run_to_json(run: ComboRun) -> str:
    """A flight's combos as text, to keep with its score."""
    return json.dumps(asdict(run), separators=(",", ":"))


def run_from_json(text: str) -> ComboRun | None:
    """The combos `run_to_json` wrote; None when they were written by another version."""
    try:
        data = json.loads(text)
        if data.get("version") != COMBO_VERSION:
            return None
        combos = tuple(
            Combo(
                tricks=tuple(Trick(**trick) for trick in combo["tricks"]),
                points=int(combo["points"]),
                word=str(combo["word"]),
                colour=str(combo["colour"]),
                bailed=bool(combo["bailed"]),
            )
            for combo in data["combos"]
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return ComboRun(COMBO_VERSION, combos)
