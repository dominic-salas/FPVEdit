"""Trick names learned from the pilot's own answers.

The rules in `tricks.py` name a turn from the degrees it turned on each camera axis, tuned
on a trick dictionary flown by other pilots. A pilot's own flying, camera tilt and quad
turn the same tricks a little differently, so when they answer "right name?" in Review
(`app/review.py`) the answer is kept with the turn it was about (``my-names.jsonl`` in the
app's data folder): "yes" confirms the app's name, a picked name corrects it, "no" alone
says nothing about the right name and is left out.

A new turn takes a learned name when at least ``MIN_VOTES`` answered turns are close to it
(``RADIUS``) and at least ``AGREE`` of them gave that name. Otherwise the rules' name
stays, so a few answers change little and one odd answer changes nothing. Left and right
are the same trick: a turn is compared with its mirror image too. Turns the pilot calls
"not a trick" teach the same way, and a turn that learns it leaves the combo score.

Turns are measured in two ways that cannot be compared: by the picture's own axes, where a
turn reads about two thirds of what it was, and by the whole-flight reader in true degrees
about the quad's axes. An answer about the one teaches nothing about the other.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fpvedit.tricktionary import TEMPLATES

NAMES_FILE = "my-names.jsonl"
NOT_A_TRICK = "not a trick"  # an answer that takes the turn out of the score
UNSURE = "flip"  # the rules' name for a turn whose axes they cannot tell apart
# Names too general to show: a turn the rules call one of these is named after the
# closest Tricktionary turn instead (`closest_trick`).
GENERAL = frozenset({UNSURE})
# The names one turn can be given from its rotation alone. A dictionary clip of a trick
# that is about where the quad goes (a huck, a Matty flip) still turns like one of these,
# so its measured turn teaches that turn's name, never the position trick's.
TURN_NAMES = frozenset(
    {"back flip", "front flip", "roll", "yaw spin", "laser flip", "inverted yaw spin"}
)
TURN_OF = {
    "shove-it": "yaw spin",
    "huck": "roll",
    "wacky roll": "roll",
    "Matty flip": "front flip",
    "Rubix cube": "laser flip",
}
TURNS = tuple(
    (TURN_OF.get(name, name), turn)
    for name, turn in TEMPLATES
    if TURN_OF.get(name, name) in TURN_NAMES
)
# Before December 2026 the rules gave these names to other turns (a flip with a roll was
# a rodeo or hurricane flip, a roll with a yaw a makita flip). A "yes" to one of them
# confirmed the old meaning, so it teaches nothing now; a name the pilot picked stays.
RENAMED = frozenset({"rodeo flip", "hurricane flip", "makita flip"})
RADIUS = 0.35  # how close two turns must be, as a share of the larger one's size
MIN_VOTES = 2  # answered turns that must be close before a name is learned
AGREE = 2 / 3  # share of those that must give the same name
MIN_SIZE_DEG = 180.0  # small turns are compared as if they were this big

Turn = tuple[float, float, float]  # net degrees turned: pitch, yaw, roll (camera axes)


def mirrored(turn: Sequence[float]) -> Turn:
    """The same turn flown the other way round: yaw and roll change sign together, so a
    left roll matches a right roll and a roll still differs from a yaw spin."""
    pitch, yaw, roll = turn
    return (float(pitch), -float(yaw), -float(roll))


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """How different two turns are, as a share of the larger one (0 is the same)."""
    size = max(math.hypot(*a), math.hypot(*b), MIN_SIZE_DEG)
    return min(math.dist(a, b), math.dist(a, mirrored(b))) / size


def closest_trick(turn: Sequence[float]) -> str:
    """The name of the Tricktionary turn (`tricktionary.py`) closest to ``turn``: only a
    name one turn can be given (`TURN_NAMES`), never a trick defined by where it was."""
    return min(TURNS, key=lambda template: distance(template[1], turn))[0]


@dataclass(frozen=True)
class Example:
    turn: Turn
    name: str
    shown: str = ""  # the rules' name for the turn when it was answered
    quad_axes: bool = False  # true degrees about the quad's axes, not the picture's


@dataclass(frozen=True)
class LearnedNames:
    examples: tuple[Example, ...] = ()

    def close(self, turn: Sequence[float], quad_axes: bool = False) -> list[Example]:
        """The answered turns close to ``turn`` that were measured the same way."""
        same = (e for e in self.examples if e.quad_axes == quad_axes)
        return [e for e in same if distance(e.turn, turn) <= RADIUS]

    def name(self, shown: str, turn: Sequence[float] | None, quad_axes: bool = False) -> str:
        """The learned name for ``turn`` (``quad_axes``: how it was measured) if the pilot's
        answers agree on one, else ``shown`` (the rules' name). A turn the rules could only
        call a plain "flip" is named after the closest Tricktionary turn, so the app says
        which way it went."""
        if turn is None or len(turn) != 3:
            return shown
        votes = Counter(e.name for e in self.close(turn, quad_axes))
        total = sum(votes.values())
        if total >= MIN_VOTES:
            best, count = votes.most_common(1)[0]
            if count >= AGREE * total:
                return best
        return closest_trick(turn) if shown in GENERAL else shown

    def check(self) -> tuple[int, int, int]:
        """How well the answers teach, measured on the answers themselves: each answered
        turn is named from all the other answers (as a new flight's turn would be), and
        compared with what the pilot said. Returns (right now, right by the rules alone,
        answered turns checked)."""
        now = before = total = 0
        for i, example in enumerate(self.examples):
            if not example.shown:
                continue
            others = LearnedNames(self.examples[:i] + self.examples[i + 1 :])
            total += 1
            told = others.name(example.shown, example.turn, example.quad_axes)
            now += told == example.name
            before += example.shown == example.name
        return now, before, total


def from_answers(entries: Iterable[Mapping[str, Any]]) -> LearnedNames:
    """The examples in "right name?" answers (the latest one for each trick)."""
    latest: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        key = entry.get("key")
        if isinstance(key, str):
            latest[key] = entry
    examples = []
    for entry in latest.values():
        turn, answer, shown = entry.get("turn"), entry.get("answer"), entry.get("shown")
        if not isinstance(turn, list) or len(turn) != 3 or not isinstance(answer, str):
            continue
        if not all(isinstance(v, int | float) for v in turn):
            continue
        if answer == "yes" and shown in RENAMED:
            continue
        name = shown if answer == "yes" else answer
        if answer == "no" or not isinstance(name, str) or not name:
            continue
        turn3 = (float(turn[0]), float(turn[1]), float(turn[2]))
        said = shown if isinstance(shown, str) else ""
        examples.append(Example(turn3, name, said, entry.get("quad_axes") is True))
    return LearnedNames(tuple(examples))


def load(path: Path | None) -> LearnedNames:
    """The learned names in the answers file at ``path``; none when it is missing or
    unreadable (a damaged line is skipped)."""
    if path is None:
        return LearnedNames()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return LearnedNames()
    entries = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return from_answers(entries)
