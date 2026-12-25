"""Combo scoring for a flight replay, in the spirit of skateboarding games: each trick has
its own points, tricks strung together make a combo, and the combo's points are the sum
of its tricks times a multiplier.

A trick is a fast turn (named by `tricks.py`, or by gravity when `attitude.py` measured
it), a power loop, a tic-toc or a trippy spin. Close passes are left out: the approach
signal fires too often to score. Tricks that follow each other within ``link_gap_s`` with
no reset between them (hovering, cruising with nothing turning, lost footage) form one
combo. A crash before the next trick bails it and it scores nothing.

The rules, as in the games:

* A trick's points come from how it rates for the movement the gyro has to show, the
  precision it takes and the risk of crashing (`TRICK_FACTORS`): a flip is 100, a power
  loop 400, a rodeo flip 540, a prop skid 600, a trippy spin 620.
* The same trick again in the flight is worth half as much each time (100%, 50%, 25%...),
  so no number of one trick adds up to twice it.
* The multiplier is how many different tricks the combo has, so one trick on its own is
  worth only its points, and three different tricks beat the same hard one three times.
* The streak word climbs with the combo's points: GOOD, GREAT, AWESOME, PERFECT, INSANE,
  UNREAL. A lone trick, or one trick repeated, gets no tier.

Every number comes from the motion the analysis measured, so the same recording always
gives the same score. The names describe the rotation (`tricks.py`); they are not a
recognised trick.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import fast_turns, spin_look
from fpvedit.flight import runs
from fpvedit.learned import NOT_A_TRICK, LearnedNames, Turn
from fpvedit.rating import ClipSignals
from fpvedit.trickreader import read_track
from fpvedit.trickreader.track import Track
from fpvedit.tricks import (
    REVERSE_S,
    TrickConfig,
    half_yaw,
    name_fast_turn,
    name_measured,
    name_turn,
    power_loop_frames,
    spin_name,
    split_s_frames,
    tic_toc_frames,
    trippy_frames,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

COMBO_VERSION = 6  # 3: a slow lens spin named only from gravity; 4: skate-game points;
# 5: points from movement, precision and risk; 6: tricks from the whole-flight reader
# Older versions kept the same tricks, scored the old way: they are scored again on load.
READABLE_VERSIONS = (2, 3, 4, 5, 6)
# Each Tricktionary trick (docs/tricks.md, in its order) rated 0-5 on three things, and its
# points worked out from them (`base_points`):
# - movement: what the gyro has to show. 0 no turn, 1 one turn on one axis, 2 one axis
#   held, reversed or stretched (a loop, rocks), 3 two axes one after the other, 4 two axes
#   at once or three moves, 5 three axes at once or a trick thrown into another.
# - precision: 0 anywhere in open air, 1 a clean exit, 2 lined up on an object, 3 through a
#   gap or a gentle tap, 4 held on an object (a reverse orbit, a wall ride), 5 millimetres
#   from it the whole time (skids, a roll timed to a gap).
# - risk of crashing: 0 high in the open, 1 low or upside down in the open, 2 close to an
#   object, 3 touching it or threading it, 4 blind to it (camera at the sky) or disarmed in
#   the air, 5 on the ground with the props near it or disarmed.
TRICK_FACTORS: dict[str, tuple[int, int, int]] = {
    "hover": (0, 0, 0),
    "skating": (0, 1, 1),
    "flips": (1, 0, 0),
    "rolls": (1, 0, 0),
    "flat yaw spin": (1, 0, 0),
    "regular shove-it": (1, 2, 2),
    "switch shove-it": (1, 2, 2),
    "dive": (1, 1, 2),
    "reverse dive": (1, 3, 2),
    "regular huck": (2, 2, 2),
    "switch huck": (2, 2, 2),
    "stall": (1, 2, 2),
    "wacky roll": (3, 0, 1),
    "disarm roll regular": (1, 1, 4),
    "disarm roll switch": (1, 1, 4),
    "disarm back flip": (1, 1, 4),
    "disarm front flip": (1, 1, 4),
    "tornado dive": (2, 2, 3),
    "power loop": (2, 3, 2),
    "sideways power loop": (3, 3, 2),
    "split-S": (3, 1, 2),
    "look back": (2, 1, 1),
    "flare stop": (1, 1, 1),
    "perch": (1, 4, 3),
    "disarm perch": (1, 4, 4),
    "gap": (0, 3, 3),
    "rail slide": (1, 5, 4),
    "nose up wall tap": (1, 3, 3),
    "nose down wall tap": (2, 3, 3),
    "regular wall tap": (1, 3, 3),
    "switch wall tap": (1, 3, 3),
    "inverted ceiling tap": (1, 4, 4),
    "flip ceiling tap": (2, 4, 4),
    "roll ceiling tap": (2, 4, 4),
    "bonk": (1, 3, 3),
    "wall ride regular": (1, 4, 3),
    "wall ride switch": (1, 4, 3),
    "regular fakie wall ride": (2, 4, 3),
    "switch fakie wall ride": (2, 4, 3),
    "wall ride rewind": (3, 4, 3),
    "skimming": (0, 3, 3),
    "flippy-floppy": (2, 1, 1),
    "tic-toc": (2, 2, 2),
    "rewind": (2, 2, 1),
    "regular sideways rewind": (2, 2, 1),
    "switch sideways rewind": (2, 2, 1),
    "Cali slide": (2, 4, 5),
    "skidding": (1, 4, 5),
    "prop skid": (1, 5, 5),
    "fakie skid": (2, 4, 5),
    "fakie prop skid": (2, 5, 5),
    "dark slide": (2, 5, 5),
    "knife edge": (1, 3, 3),
    "butter knife": (2, 3, 3),
    "knife edge roll": (1, 5, 3),
    "knife edge front flip": (3, 3, 3),
    "knife edge back flip": (3, 3, 3),
    "regular orbit": (2, 2, 2),
    "switch orbit": (2, 2, 2),
    "Matty flip": (2, 3, 3),
    "Vanny roll": (3, 2, 2),
    "juicy flick": (4, 2, 2),
    "throw back": (1, 1, 1),
    "Immelmann": (3, 1, 1),
    "moonwalk": (2, 3, 2),
    "split-S reverse": (3, 3, 3),
    "reverse power loop": (2, 4, 3),
    "barrel roll": (1, 1, 1),
    "corkscrew": (2, 1, 1),
    "regular rodeo flip": (5, 2, 2),
    "switch rodeo flip": (5, 2, 2),
    "sick flip": (4, 2, 1),
    "Rubix cube": (4, 1, 1),
    "regular hurricane flip": (4, 2, 2),
    "switch hurricane flip": (4, 2, 2),
    "makita flip regular": (3, 2, 2),
    "inward makita flip": (3, 3, 2),
    "laser flip": (4, 2, 1),
    "switch laser flip": (4, 2, 1),
    "double flip Matty": (3, 3, 3),
    "roll Matty flip": (3, 3, 3),
    "regular inverted yaw spin": (3, 2, 2),
    "switch inverted yaw spin": (3, 2, 2),
    "inverted yaw tic-toc": (4, 3, 3),
    "double flip inverted yaw spin": (5, 2, 2),
    "trippy spin": (3, 4, 4),
    "trippy spin direction change": (4, 4, 4),
    "trippy spin front flip": (5, 4, 4),
    "trippy spin back flip": (5, 4, 4),
    "trippy spin regular roll": (5, 4, 4),
    "trippy spin switch roll": (5, 4, 4),
    "trippy spin figure 8": (4, 5, 4),
    "figure 8": (3, 2, 2),  # not in the Tricktionary: two orbits, one each way
}  # the dictionary's "trippy spin hurricane flip" was dropped by a pilot
TRICK_ORDER = tuple(TRICK_FACTORS)
# The names the app gives, as the Tricktionary entry they stand for.
APP_NAMES = {
    "flip": "flips",
    "back flip": "flips",
    "front flip": "flips",
    "roll": "rolls",
    "yaw spin": "flat yaw spin",
    "rodeo flip": "regular rodeo flip",
    "hurricane flip": "regular hurricane flip",
    "makita flip": "makita flip regular",
    "inverted yaw spin": "regular inverted yaw spin",
    "orbit": "regular orbit",
    REVERSE_S: "split-S reverse",
}
# Points = 40 + 60 a movement step + 40 a precision step + 60 a risk step: a flip is 100,
# a power loop 400, a trippy spin 620, a prop skid 600. Risk weighs as much as movement.
POINTS_FROM = 40
MOVEMENT_POINTS = 60
PRECISION_POINTS = 40
RISK_POINTS = 60
# A trick landed again in the same flight is worth half what it was worth the time before
# (100%, 50%, 25%, 12%...), so any number of one trick adds up to less than twice it: 85
# back flips are worth under 200, less than one Immelmann (320). Only a different trick
# raises the multiplier, so variety beats repeating one trick, however hard.
REPEAT_SHARE = 0.5
MAX_MULTIPLIER = 10  # different tricks counted towards the multiplier
# The streak word for a combo of two or more tricks, by its points so far:
# (below this, word). Until a combo has two different tricks it says ``LONE`` or ``SAME``.
TIERS = (
    (600, "GOOD"),
    (1_500, "GREAT"),
    (4_000, "AWESOME"),
    (10_000, "PERFECT"),
    (25_000, "INSANE"),
    (None, "UNREAL"),
)
LONE = "JUST ONE"
SAME = "SAME TRICK"
BAIL = "BAIL!"
# One sweep round the colour wheel, cool cyan through blue, violet and magenta to hot
# orange and gold, so neighbouring tiers always go together and the streak visibly heats
# up (RRGGBB): the lone trick's grey, then one colour per tier, then a bail.
LONE_COLOUR = "B9B7CC"
TIER_COLOURS = ("38D9FF", "4F8BFF", "9B5CFF", "FF3FA4", "FF6B2C", "FFD23F")
BAIL_COLOUR = "8A8799"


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
    # A crash this soon after a combo's last trick bails it. A dive its pilot called failed hit
    # the ground 2.9 s after its half roll.
    bail_after_s: float = 3.0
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
    # The turn is in true degrees about the quad's axes (the whole-flight reader's), not in
    # what the picture showed about the camera's.
    quad_axes: bool = False


@dataclass(frozen=True)
class Combo:
    tricks: tuple[Trick, ...]
    points: int  # the tricks' points (repeats worth less) times the multiplier; 0 if bailed
    word: str
    colour: str  # RRGGBB
    bailed: bool = False
    # How many times each trick was landed in the flight's earlier combos (name, times).
    earlier: tuple[tuple[str, int], ...] = ()

    @property
    def start(self) -> float:
        return self.tricks[0].start

    @property
    def end(self) -> float:
        return self.tricks[-1].end

    @property
    def values(self) -> tuple[int, ...]:
        """What each trick added, in order: its points, less each time it repeats."""
        return repeat_values(self.tricks, self.earlier)

    @property
    def chain(self) -> str:
        """Each trick as it landed, with what it added: "Back flip 100 + Roll 100 + Back
        flip 75"."""
        return " + ".join(
            f"{title(trick.name)} {value:,}"
            for trick, value in zip(self.tricks, self.values, strict=True)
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


def repeat_values(
    tricks: Sequence[Trick], earlier: Sequence[tuple[str, int]] = ()
) -> tuple[int, ...]:
    """What each of ``tricks`` adds to its combo: its points the first time in the flight,
    then half as much each time the same trick comes again (`REPEAT_SHARE`), counting the
    times it was landed in ``earlier`` combos."""
    seen = dict(earlier)
    values = []
    for trick in tricks:
        times = seen.get(trick.name, 0)
        seen[trick.name] = times + 1
        values.append(round(trick.points * REPEAT_SHARE**times))
    return tuple(values)


def multiplier_of(tricks: Sequence[Trick]) -> int:
    """How many different tricks there are, up to `MAX_MULTIPLIER`."""
    return min(len({trick.name for trick in tricks}), MAX_MULTIPLIER)


def tier_of(points: int, tricks: Sequence[Trick]) -> int:
    """The streak tier of a combo of ``tricks`` worth ``points``: -1 until it has two
    different tricks, else 0 (`TIERS`' first word) upwards."""
    if len({trick.name for trick in tricks}) < 2:
        return -1
    for k, (below, _) in enumerate(TIERS):
        if below is None or points < below:
            return k
    raise AssertionError("TIERS ends with an open bound")


def word_for(points: int, tricks: Sequence[Trick]) -> tuple[str, str]:
    """The streak word and its colour for a combo of ``tricks`` worth ``points``: a lone
    trick says ``LONE`` and one trick over and over says ``SAME``, both in grey."""
    tier = tier_of(points, tricks)
    if tier < 0:
        return (LONE if len(tricks) < 2 else SAME), LONE_COLOUR
    return TIERS[tier][1], TIER_COLOURS[tier]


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
    if signals.track is not None:
        track = signals.track
        read = read_tricks(track, usable, signals.fps)
        # Where the gyro log does not reach, the picture's own turns are named.
        beyond = usable.copy()
        beyond[max(0, round(track.start * signals.fps)) : round(track.stop * signals.fps)] = False
        if not beyond.any():
            return read
        rest = find_tricks(replace(signals, track=None), beyond, config, trick_config)
        return sorted([*read, *rest], key=lambda trick: trick[:2])
    trick_config = trick_config or TrickConfig()
    fps = signals.fps
    rotation = np.nan_to_num(signals.rotation)
    confidence = np.nan_to_num(signals.confidence)
    rate = np.linalg.norm(rotation, axis=1)
    found: list[tuple[float, float, str, float, bool, Turn | None]] = []
    taken = np.zeros(len(rotation), dtype=bool)

    def inside(start: int, end: int) -> bool:
        return bool(usable[start:end].mean() >= 0.8) if end > start else False

    # A slow lens spin is named only when gravity saw where the camera looked; a spin
    # looking about level is a roll or a corkscrew, named from its turns below.
    lens = trippy_frames(rotation, confidence, np.nan_to_num(signals.approach), fps) & usable
    for start, end in runs(lens):
        spun = spin_name(spin_look(signals.attitude, start / fps, end / fps))
        if spun is not None:
            found.append((start / fps, end / fps, spun, 0.0, True, None))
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


PERCH_LEAD_S = 5.0


def read_tricks(
    track: Track, usable: BoolArray, fps: float, *, clean_fit: float = 0.5
) -> list[tuple[float, float, str, float, bool, Turn | None]]:
    """`find_tricks` from the whole-flight reader (`trickreader`): every trick it names in
    usable footage. A trick is clean when its steps fit well; its net turn is the sum of
    its strokes' turning about the quad's (pitch, yaw, roll)."""
    reading = read_track(track)
    found: list[tuple[float, float, str, float, bool, Turn | None]] = []
    for trick in reading.tricks:
        start, end = round(trick.start * fps), round(trick.end * fps)
        if trick.name == "perch":
            # Sitting still is cut from a montage as idle footage, so a perch asks only for
            # flying it can be in just before.
            if usable[max(0, start - round(PERCH_LEAD_S * fps)) : end].any():
                found.append((trick.start, trick.end, trick.name, 0.0, True, None))
            continue
        if end <= start or float(usable[start:end].mean()) < 0.8:
            continue
        net = np.zeros(3)
        for index in trick.strokes:
            stroke = reading.strokes[index]
            net += np.asarray(stroke.axis) * stroke.degrees
        turned = (float(net[0]), float(net[1]), float(net[2]))
        if not trick.strokes:  # an orbit: steady turning, not strokes
            found.append((trick.start, trick.end, trick.name, 1.0, True, None))
            continue
        clean = trick.fit >= clean_fit
        found.append((trick.start, trick.end, trick.name, name_turns(trick.name), clean, turned))
    return found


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


_FACTORS = {name.lower(): factors for name, factors in TRICK_FACTORS.items()}


def base_points(name: str) -> int:
    """Points for one of a trick, from how it rates for movement, precision and risk in
    `TRICK_FACTORS`. A name the Tricktionary lacks counts as a flip."""
    entry = APP_NAMES.get(name, name).lower()
    movement, precision, risk = _FACTORS.get(entry, _FACTORS["flips"])
    return (
        POINTS_FROM + MOVEMENT_POINTS * movement + PRECISION_POINTS * precision + RISK_POINTS * risk
    )


def trick_points(name: str) -> int:
    """A trick's points from its name alone: its points times how many turns the name says
    ("double back flip" twice a back flip's), to the nearest 10. A Tricktionary name that
    starts with "double" ("double flip Matty") is that trick, once."""
    if APP_NAMES.get(name, name).lower() in _FACTORS:
        return base_points(name)
    base = name
    for size in (*_SIZES, "1x", "2x", "3x", "4x"):
        base = base.removeprefix(f"{size} ")
    base = re.sub(r"^\d+ \d/\d ", "", base)
    if base.endswith("s") and base[:-1] in APP_NAMES:
        base = base[:-1]  # "1 1/2 rolls"
    return round(base_points(base) * name_turns(name) / 10) * 10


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


def combo_points(tricks: Sequence[Trick], earlier: Sequence[tuple[str, int]] = ()) -> int:
    """What ``tricks`` landed as one combo are worth: what each added (`repeat_values`)
    times how many different tricks there are."""
    return sum(repeat_values(tricks, earlier)) * multiplier_of(tricks)


def combo_of(
    tricks: Sequence[Trick], bailed: bool = False, earlier: Sequence[tuple[str, int]] = ()
) -> Combo:
    """A combo of ``tricks``, scored by the rules above, after the flight's ``earlier``
    landings (name, times)."""
    points = 0 if bailed else combo_points(tricks, earlier)
    word, colour = (BAIL, BAIL_COLOUR) if bailed else word_for(points, tricks)
    return Combo(tuple(tricks), points, word, colour, bailed, tuple(sorted(earlier)))


def flight_of(groups: Sequence[tuple[Sequence[Trick], bool]]) -> tuple[Combo, ...]:
    """The flight's combos from their tricks and whether each bailed, in time order, each
    scored after the tricks landed before it (a bailed combo's tricks did not land)."""
    landed: dict[str, int] = {}
    combos = []
    for tricks, bailed in groups:
        combos.append(combo_of(tricks, bailed, tuple(landed.items())))
        if not bailed:
            for trick in tricks:
                landed[trick.name] = landed.get(trick.name, 0) + 1
    return tuple(combos)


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
    tricks = []
    for start, end, shown, turns, clean, turned in found:
        name = specific_name(shown, turned)
        read = signals.track is not None and signals.track.start <= start < signals.track.stop
        tricks.append(Trick(start, end, name, turns, clean, trick_points(name), turned, read))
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
    scored = []
    for group in groups:
        end = group[-1].end
        bailed = any(group[0].start <= c <= end + config.bail_after_s for c in signals.crashes)
        scored.append((group, bailed))
    run = ComboRun(COMBO_VERSION, flight_of(scored))
    return relabel(run, learned) if learned is not None else run


def relabel(run: ComboRun, learned: LearnedNames) -> ComboRun:
    """``run`` with each turn renamed as the pilot taught (`learned.py`) and the points
    worked out again from the new names; tricks without a measured turn keep theirs, and
    turns taught to be "not a trick" leave (with their combo, if nothing else is left)."""
    groups = []
    for combo in run.combos:
        tricks = []
        for trick in combo.tricks:
            name = learned.name(trick.name, trick.turn, trick.quad_axes)
            if name != NOT_A_TRICK:
                tricks.append(replace(trick, name=name, points=trick_points(name)))
        if tricks:
            groups.append((tricks, combo.bailed))
    return ComboRun(run.version, flight_of(groups))


PLAIN_FLIP = re.compile(r"((?:double |triple |\d+x )?)flip")  # a flip on no named axis


def specific_name(name: str, turn: Turn | None) -> str:
    """``name``, or for a turn the rules could only call a plain "flip" (blurred, or its
    axes mixed), the turn's strongest axis: a back or front flip, a roll or a yaw spin.
    The overlay never shows a bare "flip", which is no Tricktionary trick, and a blurred
    back flip next to a clear one is the same trick, not a second one for the multiplier."""
    plain = PLAIN_FLIP.fullmatch(name)
    if plain is None or turn is None:
        return name
    pitch, yaw, roll = turn
    sizes = ((abs(pitch), "back flip" if pitch > 0 else "front flip"), (abs(roll), "roll"))
    size, kind = max((*sizes, (abs(yaw), "yaw spin")))
    if size <= 0:
        return name
    return plain.group(1) + kind


def run_to_json(run: ComboRun) -> str:
    """A flight's combos as text, to keep with its score."""
    return json.dumps(asdict(run), separators=(",", ":"))


def _trick(data: dict[str, Any]) -> Trick:
    turn = data.pop("turn", None)
    return Trick(**data, turn=(float(turn[0]), float(turn[1]), float(turn[2])) if turn else None)


def run_from_json(text: str) -> ComboRun | None:
    """The combos `run_to_json` wrote, scored again by today's rules (older versions kept
    the same tricks); None when the text cannot be read."""
    try:
        data = json.loads(text)
        if data.get("version") not in READABLE_VERSIONS:
            return None
        groups = []
        for combo in data["combos"]:
            tricks = []
            for item in combo["tricks"]:
                trick = _trick(item)
                name = specific_name(trick.name, trick.turn)
                tricks.append(replace(trick, name=name, points=trick_points(name)))
            groups.append((tricks, bool(combo["bailed"])))
        combos = flight_of(groups)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None
    return ComboRun(COMBO_VERSION, combos)
