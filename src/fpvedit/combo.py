"""Combo scoring for a flight replay: each trick's points, chains of linked tricks, and a
rating word per chain, in the spirit of skateboarding games.

A trick is a fast turn (named by `tricks.py`, or by gravity when `attitude.py` measured
it), a power loop, a tic-toc or a trippy spin. Close passes are left out: the approach
signal fires too often to score. Tricks that follow each other within ``link_gap_s`` with
no reset between them (hovering, cruising with nothing turning, lost footage) form one
combo. A trick's points come from its name alone, so every back flip is worth the same and
the tally on screen adds up; a combo is worth that tally times how many tricks it has, up
to ``MAX_MULTIPLIER``. A crash before the next trick bails it and it scores nothing.

Every number here comes from the motion the analysis measured, so the same recording
always gives the same score. The names are descriptions of the rotation (`tricks.py`), not
a recognised trick.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import fast_turns
from fpvedit.flight import runs
from fpvedit.learned import NOT_A_TRICK, LearnedNames, Turn
from fpvedit.rating import ClipSignals
from fpvedit.tricks import (
    REVERSE_S,
    TRIPPY,
    TrickConfig,
    half_yaw,
    name_fast_turn,
    name_measured,
    name_turn,
    power_loop_frames,
    split_s_frames,
    tic_toc_frames,
    trippy_frames,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

COMBO_VERSION = 2
# Points for a turn by how many whole turns it went: half, full, one and a half, double...
SIZE_POINTS = ((0.5, 100), (1.0, 250), (1.5, 400), (2.0, 600), (2.5, 900), (3.0, 1200))
# Tricks whose points do not come from their size.
FIXED_POINTS = {
    "power loop": 300,
    "tic-toc": 300,
    TRIPPY: 350,
    "tornado dive": 450,
    "split-S": 250,
    REVERSE_S: 250,
}
# Two axes at once, or rolls strung together, are worth more than a plain turn that size.
STYLE_BONUS = {
    "rodeo flip": 1.6,
    "hurricane flip": 1.6,
    "makita flip": 1.6,
    "inverted yaw spin": 1.6,
    "corkscrew": 1.3,
}
# The rating word of a combo, by its points: (below this, word, colour as RRGGBB). The
# colours are one sweep round the colour wheel, from cool to hot, so neighbours go together.
WORDS = (
    (500, "OK!", "38D9FF"),
    (1_500, "NICE!", "4F8BFF"),
    (4_000, "GREAT!", "9B5CFF"),
    (10_000, "AWESOME!", "FF3FA4"),
    (None, "INSANE!!", "FF6B2C"),
)
BAIL = "BAIL!"
BAIL_COLOUR = "8A8799"
LONE_COLOUR = "B9B7CC"  # a trick on its own, until its combo ends
MAX_MULTIPLIER = 10  # a combo's points are its tricks' sum times at most this


@dataclass(frozen=True)
class ComboConfig:
    link_gap_s: float = 2.5  # the next trick starts this soon after the last one ends
    reset_s: float = 1.0  # this long idle between tricks ends the combo
    idle_rate: float = 25.0  # deg/s: below this and `idle_speed` the quad is idling
    idle_speed: float = 0.12  # picture widths/s
    full_turn_deg: float = 240.0  # what a full flip measures from the picture (blur)
    min_turns: float = 0.5  # smaller turns are not tricks
    clean_dip: float = 0.5  # a turn whose rate falls below this share of its peak ...
    clean_rise: float = 0.8  # ... and rises again above this share is not clean
    bail_after_s: float = 2.5  # a crash this soon after a combo's last trick bails it
    # One trick, not two: a turn that pauses and goes on the same way within `join_gap_s`,
    # or a part turn (under `part_turns`) that is finished within `finish_gap_s`.
    join_gap_s: float = 0.35
    finish_gap_s: float = 0.8
    part_turns: float = 0.8
    same_way: float = 0.7  # cosine between the two turns' axes


@dataclass(frozen=True)
class Trick:
    start: float  # seconds
    end: float
    name: str
    turns: float  # how many whole turns (0 for tricks scored by kind)
    clean: bool
    points: int  # the same for every trick of the same name
    turn: tuple[float, float, float] | None = None  # net degrees (pitch, yaw, roll) if a turn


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
    def tally(self) -> tuple[tuple[str, int, int], ...]:
        """Each trick once, in the order first landed: (name, points each, how many)."""
        found: dict[str, tuple[int, int]] = {}
        for trick in self.tricks:
            points, count = found.get(trick.name, (trick.points, 0))
            found[trick.name] = (points, count + 1)
        return tuple((name, points, count) for name, (points, count) in found.items())

    @property
    def chain(self) -> str:
        """The tally as text: "Back flip 250 x3 + Yaw spin 250"."""
        return " + ".join(
            f"{title(name)} {points:,}" + (f" x{count}" if count > 1 else "")
            for name, points, count in self.tally
        )

    @property
    def multiplier(self) -> int:
        return multiplier_of(self.tricks)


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


def multiplier_of(tricks: Sequence[Trick]) -> int:
    """How many tricks there are, up to `MAX_MULTIPLIER`."""
    return min(len(tricks), MAX_MULTIPLIER)


def tier_of(points: int, tricks: Sequence[Trick]) -> int:
    """How far a combo of ``tricks`` worth ``points`` has climbed: -1 for a lone trick, else
    its word's place in `WORDS`."""
    if len(tricks) < 2:
        return -1
    return next(k for k, (below, *_) in enumerate(WORDS) if below is None or points < below)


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


def joined_turns(
    spans: Sequence[tuple[int, int]], rotation: FloatArray, fps: float, config: ComboConfig
) -> list[tuple[int, int, bool]]:
    """``spans`` (fast turns, in order) with each turn that pauses and goes on the same way
    joined into one: (start, end, joined). A pilot finishing a roll they stalled in makes
    one roll, not two."""
    out: list[tuple[int, int, bool]] = []
    for start, end in spans:
        if out:
            low, high, _ = out[-1]
            before, after = rotation[low:high].sum(axis=0), rotation[start:end].sum(axis=0)
            size = float(np.linalg.norm(before)) * float(np.linalg.norm(after))
            same = size > 0 and float(before @ after) / size >= config.same_way
            gap = (start - high) / fps
            part = float(np.linalg.norm(before)) / fps / config.full_turn_deg < config.part_turns
            if same and (gap <= config.join_gap_s or (part and gap <= config.finish_gap_s)):
                out[-1] = (low, end, True)
                continue
        out.append((start, end, False))
    return out


def find_tricks(
    signals: ClipSignals,
    usable: BoolArray,
    config: ComboConfig | None = None,
    trick_config: TrickConfig | None = None,
) -> list[tuple[float, float, str, float, bool, Turn | None]]:
    """Every trick in usable footage, in time order: (start s, end s, name, whole turns,
    clean, net degrees turned for a fast turn). Points come later (`score_combos`)."""
    config = config or ComboConfig()
    trick_config = trick_config or TrickConfig()
    fps = signals.fps
    rotation = np.nan_to_num(signals.rotation)
    confidence = np.nan_to_num(signals.confidence)
    rate = np.linalg.norm(rotation, axis=1)
    found: list[tuple[float, float, str, float, bool, Turn | None]] = []
    taken = np.zeros(len(rotation), dtype=bool)

    def inside(start: int, end: int) -> bool:
        return bool(usable[start:end].mean() >= 0.8) if end > start else False

    trippy = trippy_frames(rotation, confidence, np.nan_to_num(signals.approach), fps) & usable
    for start, end in runs(trippy):
        found.append((start / fps, end / fps, TRIPPY, 0.0, True, None))
        taken[start:end] = True
    for start, end in tic_toc_frames(rotation, fps, trick_config):
        if inside(start, end) and not taken[start:end].any():
            found.append((start / fps, end / fps, "tic-toc", 0.0, True, None))
            taken[start:end] = True
    divergence = np.nan_to_num(signals.approach)
    for start, end, split in split_s_frames(rotation, divergence, fps, trick_config):
        if inside(start, end) and not taken[start:end].any():
            found.append((start / fps, end / fps, split, 0.0, True, None))
            taken[start:end] = True
    for start, end, joined in joined_turns(fast_turns(rotation, fps), rotation, fps, config):
        if not inside(start, end) or taken[start:end].any():
            continue
        peak = start + int(np.argmax(rate[start:end]))
        turn = signals.attitude.turn_at(peak / fps) if signals.attitude else None
        if joined:
            # Gravity measured each part on its own; the whole is named from the picture.
            pitch, yaw, roll = (rotation[start:end].sum(axis=0) / fps).tolist()
            sure = float(np.mean(confidence[start:end])) >= trick_config.min_confidence
            name = name_turn(pitch, yaw, roll, trick_config) if sure else "flip"
            turns = float(np.linalg.norm(rotation[start:end].sum(axis=0))) / fps
            turns /= config.full_turn_deg
        elif turn is not None and turn.checked and signals.attitude is not None:
            name = name_measured(turn, signals.attitude, trick_config)
            turns = turn.degrees / 360.0
        else:
            name = name_fast_turn(rotation, confidence, peak, fps, trick_config)
            turns = float(np.linalg.norm(rotation[start:end].sum(axis=0))) / fps
            turns /= config.full_turn_deg
        if turns + 1e-9 < config.min_turns:
            continue
        pitch, yaw, roll = (rotation[start:end].sum(axis=0) / fps).tolist()
        turned = (float(pitch), float(yaw), float(roll))
        if half_yaw(turned, trick_config):
            continue
        clean = is_clean(rate[start:end], config)
        found.append((start / fps, end / fps, name, turns, clean, turned))
        taken[start:end] = True
    loops = power_loop_frames(rotation, usable, fps, trick_config) > 0
    for start, end in runs(loops):
        if not taken[start:end].any():
            found.append((start / fps, end / fps, "power loop", 0.0, True, None))
            taken[start:end] = True
    return sorted(found)


_SIZES = {"double": 2.0, "triple": 3.0, "half": 0.5, "quarter": 0.25, "3/4": 0.75}


def name_turns(name: str) -> float:
    """How many whole turns a trick's name says: "double back flip" 2, "1 1/2 rolls" 1.5."""
    words = name.split()
    first = words[0] if words else ""
    if first in _SIZES:
        return _SIZES[first]
    if first.endswith("x") and first[:-1].isdigit():
        return float(first[:-1])
    if first.isdigit() and len(words) > 1 and "/" in words[1]:
        top, bottom = words[1].split("/")
        return int(first) + int(top) / int(bottom)
    return 1.0


def trick_points(name: str) -> int:
    """A trick's points, from its name alone, so every trick of one name is worth the
    same and the tally on screen adds up."""
    if name in FIXED_POINTS:
        return FIXED_POINTS[name]
    base = name
    for size in (*_SIZES, "1x", "2x", "3x", "4x"):
        base = base.removeprefix(f"{size} ")
    return round(size_points(name_turns(name)) * STYLE_BONUS.get(base, 1.0))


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


def _combo_of(tricks: Sequence[Trick], bailed: bool) -> Combo:
    """A combo of ``tricks``: their points added up, times how many there are."""
    points = 0 if bailed else sum(t.points for t in tricks) * multiplier_of(tricks)
    word, colour = (BAIL, BAIL_COLOUR) if bailed else word_for(points)
    return Combo(tuple(tricks), points, word, colour, bailed)


def score_combos(
    signals: ClipSignals,
    usable: BoolArray,
    config: ComboConfig | None = None,
    learned: LearnedNames | None = None,
) -> ComboRun:
    """The combos of one recording, in time order, with the names the pilot taught the
    app (``learned``) where their answers agree."""
    config = config or ComboConfig()
    found = find_tricks(signals, usable, config)
    tricks = [
        Trick(start, end, name, turns, clean, trick_points(name), turned)
        for start, end, name, turns, clean, turned in found
    ]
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
        end = group[-1].end
        bailed = any(group[0].start <= c <= end + config.bail_after_s for c in signals.crashes)
        combos.append(_combo_of(group, bailed))
    run = ComboRun(COMBO_VERSION, tuple(combos))
    return relabel(run, learned) if learned is not None else run


def relabel(run: ComboRun, learned: LearnedNames) -> ComboRun:
    """``run`` with each turn renamed as the pilot taught (`learned.py`) and the points
    worked out again from the new names; tricks without a measured turn keep theirs, and
    turns taught to be "not a trick" leave (with their combo, if nothing else is left)."""
    combos = []
    for combo in run.combos:
        tricks = []
        for trick in combo.tricks:
            name = learned.name(trick.name, trick.turn)
            if name != NOT_A_TRICK:
                tricks.append(replace(trick, name=name, points=trick_points(name)))
        if tricks:
            combos.append(_combo_of(tricks, combo.bailed))
    return ComboRun(run.version, tuple(combos))


def run_to_json(run: ComboRun) -> str:
    """A flight's combos as text, to keep with its score."""
    return json.dumps(asdict(run), separators=(",", ":"))


def _trick(data: dict[str, Any]) -> Trick:
    turn = data.pop("turn", None)
    return Trick(**data, turn=(float(turn[0]), float(turn[1]), float(turn[2])) if turn else None)


def run_from_json(text: str) -> ComboRun | None:
    """The combos `run_to_json` wrote, their words in today's colours; None when they were
    written by another version."""
    try:
        data = json.loads(text)
        if data.get("version") != COMBO_VERSION:
            return None
        combos = tuple(
            Combo(
                tricks=tuple(_trick(trick) for trick in combo["tricks"]),
                points=int(combo["points"]),
                word=str(combo["word"]),
                colour=BAIL_COLOUR if combo["bailed"] else word_for(int(combo["points"]))[1],
                bailed=bool(combo["bailed"]),
            )
            for combo in data["combos"]
        )
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return ComboRun(COMBO_VERSION, combos)
