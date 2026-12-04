"""The trick book: every trick the app can name, what it looks like through the camera, and
the pilot's own examples of it.

Trick names come from how the camera turned (`tricks.py`), tuned on one public trick
dictionary; they are the app's best guess, not a recognised trick. The pilot's answers to
"which trick is this?" in Review are kept apart from those rules, as a fair test of them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from fpvedit.combo import Trick
from fpvedit.history import Flight
from fpvedit.learned import NOT_A_TRICK


@dataclass(frozen=True)
class Entry:
    name: str
    looks: str  # what it looks like through the camera
    named: bool = True  # whether the app gives this name (others are for labelling only)


ENTRIES = (
    Entry("back flip", "The horizon sweeps up through the picture and round again."),
    Entry("front flip", "The horizon sweeps down through the picture and round again."),
    Entry("roll", "The horizon turns around the middle of the picture."),
    Entry("yaw spin", "The horizon stays level while the world slides sideways."),
    Entry("corkscrew", "Rolls again and again while flying forward."),
    Entry("rodeo flip", "A back flip and a roll in one turn: the horizon sweeps and tilts."),
    Entry("hurricane flip", "A front flip and a roll in one turn."),
    Entry("makita flip", "A roll and a yaw spin in one turn."),
    Entry("inverted yaw spin", "A back flip and a yaw spin in one turn."),
    Entry("power loop", "A slow full loop, two seconds or more, with no fast flip in it."),
    Entry("tic-toc", "Quarter turns rocking back and forth, about one a second."),
    Entry(
        "trippy spin",
        "A slow steady spin about the lens, looking up at sky or trees.",
    ),
    Entry("tornado dive", "The same slow spin about the lens, looking down at the ground."),
    Entry("split-S", "Half roll, then half back flip, coming back the way it went.", False),
    Entry("Matty flip", "A front flip that climbs over an object.", False),
    Entry("juicy flick", "A flick over an object with a roll in it.", False),
    Entry("orbit", "Circles a pole or tree that stays in the middle.", False),
    Entry("dive", "Drops straight down a face.", False),
)
BY_NAME = {entry.name: entry for entry in ENTRIES}
PICKS = (*(entry.name for entry in ENTRIES), NOT_A_TRICK)  # the "which trick?" list

_SIZE = re.compile(r"^(?:double |triple |\d+x |quarter |half |3/4 |\d+ \d/\d )")


def base_name(name: str) -> str:
    """The trick without its size: "double back flip" and "1 1/2 rolls" -> the trick."""
    sized = _SIZE.match(name)
    if sized is None:
        return name
    rest = name[sized.end() :]
    plural = re.match(r"^\d+ \d/\d ", sized.group(0)) is not None
    return rest[:-1] if plural and rest.endswith("s") else rest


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
