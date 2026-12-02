"""The trick book: every trick the app can name, what it looks like through the camera, the
pilot's own examples of it, and whether its name has earned a place on screen.

Trick names come from how the camera turned (`tricks.py`), tuned on one public trick
dictionary. The pilot's answers to "which trick is this?" in Review were never used to tune
those rules, so they are a fair test of each name. Until a name has been checked often
enough and was mostly right, the score overlay and the FlowFlight card show the plain
family word instead ("Flip" for a rodeo flip), and the points stay the same either way.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from fpvedit.combo import Combo, ComboRun, Trick
from fpvedit.history import Flight


@dataclass(frozen=True)
class Entry:
    name: str
    family: str  # the plain word shown until the name is confirmed
    looks: str  # what it looks like through the camera
    named: bool = True  # whether the app gives this name (others are for labelling only)


ENTRIES = (
    Entry("back flip", "flip", "The horizon sweeps up through the picture and round again."),
    Entry("front flip", "flip", "The horizon sweeps down through the picture and round again."),
    Entry("roll", "roll", "The horizon turns around the middle of the picture."),
    Entry("yaw spin", "spin", "The horizon stays level while the world slides sideways."),
    Entry("corkscrew", "roll", "Rolls again and again while flying forward."),
    Entry(
        "rodeo flip", "flip", "A back flip and a roll in one turn: the horizon sweeps and tilts."
    ),
    Entry("hurricane flip", "flip", "A front flip and a roll in one turn."),
    Entry("makita flip", "flip", "A roll and a yaw spin in one turn."),
    Entry("inverted yaw spin", "flip", "A back flip and a yaw spin in one turn."),
    Entry("power loop", "loop", "A slow full loop, two seconds or more, with no fast flip in it."),
    Entry("tic-toc", "tic-toc", "Quarter turns rocking back and forth, about one a second."),
    Entry(
        "trippy spin",
        "spin",
        "A slow steady spin about the lens, looking up at sky or trees.",
    ),
    Entry("tornado dive", "dive", "The same slow spin about the lens, looking down at the ground."),
    Entry("close pass", "close pass", "Something rushes past close to the camera."),
    Entry("split-S", "flip", "Half roll, then half back flip, coming back the way it went.", False),
    Entry("Matty flip", "flip", "A front flip that climbs over an object.", False),
    Entry("juicy flick", "flip", "A flick over an object with a roll in it.", False),
    Entry("orbit", "orbit", "Circles a pole or tree that stays in the middle.", False),
    Entry("dive", "dive", "Drops straight down a face.", False),
)
BY_NAME = {entry.name: entry for entry in ENTRIES}
NOT_A_TRICK = "not a trick"
PICKS = (*(entry.name for entry in ENTRIES), NOT_A_TRICK)  # the "which trick?" list

# A name goes on screen once it was checked this often and was right this share of the time.
MIN_CHECKS = 4
MIN_RIGHT = 0.75

_SIZE = re.compile(r"^(?:double |triple |\d+x |quarter |half |3/4 |\d+ \d/\d )")


def base_name(name: str) -> str:
    """The trick without its size: "double back flip" and "1 1/2 rolls" -> the trick."""
    sized = _SIZE.match(name)
    if sized is None:
        return name
    rest = name[sized.end() :]
    plural = re.match(r"^\d+ \d/\d ", sized.group(0)) is not None
    return rest[:-1] if plural and rest.endswith("s") else rest


def family(name: str) -> str:
    """The plain word for ``name``'s kind of trick, with its size kept: "double flip"."""
    base = base_name(name)
    entry = BY_NAME.get(base)
    if entry is None or entry.family == base:
        return name
    size = name[: len(name) - len(base)] if name.endswith(base) else ""
    return f"{size}{entry.family}" if size else entry.family


@dataclass(frozen=True)
class Check:
    """How often a trick name was right when the pilot was asked about it."""

    right: int = 0
    asked: int = 0

    @property
    def confirmed(self) -> bool:
        return self.asked >= MIN_CHECKS and self.right >= MIN_RIGHT * self.asked

    @property
    def to_go(self) -> int:
        """Right answers still needed before the name goes on screen (0 when it is)."""
        if self.confirmed:
            return 0
        needed = max(MIN_CHECKS, self.asked)
        while self.right + (needed - self.asked) < MIN_RIGHT * needed:
            needed += 1
        return needed - self.asked


def checks(answers: Iterable[tuple[str, str]]) -> dict[str, Check]:
    """Each trick's check from (name shown, answer) pairs: "yes", "no" or the right name.
    Only the name the app showed is checked: a picked name was not the app's call."""
    found: dict[str, Check] = {}

    def add(name: str, right: bool) -> None:
        base = base_name(name)
        check = found.get(base, Check())
        found[base] = Check(check.right + right, check.asked + 1)

    for shown, answer in answers:
        if not shown:
            continue  # a shot the app named nothing in
        if answer == "yes":
            add(shown, True)
        elif answer == "no" or base_name(answer) != base_name(shown):
            add(shown, False)
        else:
            add(shown, True)
    return found


def renamer(found: dict[str, Check]) -> Callable[[str], str]:
    """The name to show for a trick: its own once confirmed, else its family word."""

    def shown(name: str) -> str:
        check = found.get(base_name(name))
        return name if check is not None and check.confirmed else family(name)

    return shown


def renamed(run: ComboRun, name: Callable[[str], str]) -> ComboRun:
    """``run`` with every trick shown as ``name`` gives it; the points stay."""

    def combo(c: Combo) -> Combo:
        tricks = tuple(dataclasses.replace(t, name=name(t.name)) for t in c.tricks)
        return dataclasses.replace(c, tricks=tricks)

    return dataclasses.replace(run, combos=tuple(combo(c) for c in run.combos))


@dataclass(frozen=True)
class Sighting:
    """Where a trick shows up in the pilot's scored flights, and the best one."""

    count: int
    flight: Flight
    trick: Trick


def sightings(flights: Sequence[Flight]) -> dict[str, Sighting]:
    """Each trick's count across ``flights``, with its best-scoring one to show."""
    found: dict[str, Sighting] = {}
    for flight in flights:
        run = flight.combo_run
        if run is None or not flight.source:
            continue
        for combo in run.combos:
            for trick in combo.tricks:
                base = base_name(trick.name)
                seen = found.get(base)
                if seen is None:
                    found[base] = Sighting(1, flight, trick)
                    continue
                better = trick.points > seen.trick.points
                found[base] = Sighting(
                    seen.count + 1,
                    flight if better else seen.flight,
                    trick if better else seen.trick,
                )
    return found
