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
    Entry("corkscrew", "Several big barrel rolls in a row while flying forward."),
    Entry(
        "rodeo flip", "A flip turning on pitch, roll and yaw at once: the horizon sweeps and tilts."
    ),
    Entry("laser flip", "A flip and a roll at once: a fast rubix cube."),
    Entry("hurricane flip", "Two rolls, the second with a yaw spin at the same time.", False),
    Entry("makita flip", "A yaw spin with the quad on its side: the horizon stands on end."),
    Entry("inverted yaw spin", "A back flip and a yaw spin in one turn."),
    Entry("power loop", "A slow full loop, two seconds or more, with no fast flip in it."),
    Entry("tic-toc", "Quarter turns rocking back and forth, about one a second."),
    Entry(
        "trippy spin",
        "A reverse orbit round a tree or pillar, top facing it, looking up: a steady spin.",
    ),
    Entry("tornado dive", "The same slow spin about the lens, looking clearly down."),
    Entry("split-S", "Half roll, then half back flip, coming back the way it went.", False),
    Entry("Matty flip", "Over an object, then pitching forward to reverse back through it.", False),
    Entry("juicy flick", "A flick over an object, then a half roll and a half yaw.", False),
    Entry("orbit", "Circles a pole or tree that stays in the middle."),
    Entry("figure 8", "An orbit one way, then straight into one the other way."),
    Entry("dive", "Drops straight down a face.", False),
)
BY_NAME = {entry.name: entry for entry in ENTRIES}
PICKS = (*(entry.name for entry in ENTRIES), NOT_A_TRICK)  # the "which trick?" list
# Every trick in the Tricktionary (docs/tricks.md), for labelling: the app names few of
# them, but it learns any name the pilot gives a turn.
TRICKTIONARY = (
    "hover",
    "skating",
    "flat yaw spin",
    "regular shove-it",
    "switch shove-it",
    "dive",
    "reverse dive",
    "regular huck",
    "switch huck",
    "stall",
    "wacky roll",
    "disarm roll regular",
    "disarm roll switch",
    "disarm back flip",
    "disarm front flip",
    "tornado dive",
    "power loop",
    "sideways power loop",
    "split-S",
    "look back",
    "flare stop",
    "perch",
    "disarm perch",
    "gap",
    "rail slide",
    "nose up wall tap",
    "nose down wall tap",
    "regular wall tap",
    "switch wall tap",
    "inverted ceiling tap",
    "flip ceiling tap",
    "roll ceiling tap",
    "bonk",
    "wall ride regular",
    "wall ride switch",
    "regular fakie wall ride",
    "switch fakie wall ride",
    "wall ride rewind",
    "skimming",
    "flippy-floppy",
    "tic-toc",
    "rewind",
    "regular sideways rewind",
    "switch sideways rewind",
    "Cali slide",
    "skidding",
    "prop skid",
    "fakie skid",
    "fakie prop skid",
    "dark slide",
    "knife edge",
    "butter knife",
    "knife edge roll",
    "knife edge front flip",
    "knife edge back flip",
    "regular orbit",
    "switch orbit",
    "Matty flip",
    "Vanny roll",
    "juicy flick",
    "throw back",
    "Immelmann",
    "moonwalk",
    "split-S reverse",
    "reverse power loop",
    "barrel roll",
    "corkscrew",
    "regular rodeo flip",
    "switch rodeo flip",
    "sick flip",
    "Rubix cube",
    "regular hurricane flip",
    "switch hurricane flip",
    "makita flip regular",
    "inward makita flip",
    "laser flip",
    "switch laser flip",
    "double flip Matty",
    "roll Matty flip",
    "regular inverted yaw spin",
    "switch inverted yaw spin",
    "inverted yaw tic-toc",
    "double flip inverted yaw spin",
    "trippy spin",
    "trippy spin direction change",
    "trippy spin front flip",
    "trippy spin back flip",
    "trippy spin regular roll",
    "trippy spin switch roll",
    "trippy spin figure 8",
)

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
