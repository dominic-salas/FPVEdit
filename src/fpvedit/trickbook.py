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
    Entry(
        "yaw spin",
        "The world slides sideways all the way round and the quad is never upside down.",
    ),
    Entry("barrel roll", "One wide roll around a line while flying forward."),
    Entry("corkscrew", "Several barrel rolls in a row."),
    Entry("wacky roll", "Nose up, a full roll, nose back down."),
    Entry("tic-toc", "Rocks from side to side and moves across."),
    Entry("flippy-floppy", "Quick half rolls back and forth."),
    Entry("split-S", "Half a roll, then half a back flip down: it leaves lower, the other way."),
    Entry("split-S reverse", "Half a roll, then pitches forward upright and carries on backwards."),
    Entry("Immelmann", "Half a loop up, then half a roll to level."),
    Entry("power loop", "One slow back flip up and over an object, throttle on."),
    Entry("moonwalk", "A back flip that stays upside down a while, flying backwards."),
    Entry("Matty flip", "Over an object, then pitching forward to reverse back through it."),
    Entry("double flip Matty", "A front flip over an object, then a Matty flip back through it."),
    Entry("roll Matty flip", "A roll over an object, then a Matty flip back through it."),
    Entry("look back", "Half a front flip, a look back upside down, then the other half."),
    Entry("juicy flick", "Half a flip over an object, then half a roll and half a yaw to face on."),
    Entry("Vanny roll", "Half a yaw to face backwards, then a corkscrew in reverse."),
    Entry("Rubix cube", "Half a flip, a full roll upside down, then the other half."),
    Entry("laser flip", "A Rubix cube done fast, so the flip and the roll run together."),
    Entry("sick flip", "Half a flip, then rolls upright and round again before finishing it."),
    Entry("hurricane flip", "Two rolls, the second with a yaw spin at the same time."),
    Entry("rodeo flip", "Half a flip up, a quarter yaw, a full roll, a quarter yaw, half a flip."),
    Entry("makita flip", "A yaw spin with the quad on its side: the horizon stands on end."),
    Entry("inverted yaw spin", "Upside down, then spins on yaw there."),
    Entry("knife edge front flip", "On its side through a gap, then a front flip."),
    Entry("knife edge back flip", "On its side through a gap, then a back flip."),
    Entry("tornado dive", "Rolls steadily while facing the ground and coming down."),
    Entry(
        "trippy spin",
        "A reverse orbit round a tree or pillar, top facing it, looking up: a steady spin.",
    ),
    Entry("orbit", "Circles a pole or tree that stays in the middle."),
    Entry("figure 8", "An orbit one way, then straight into one the other way."),
    Entry("perch", "Lands on top of something and takes off again."),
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
    if sized is None or name in BY_NAME:  # a "double flip Matty" is no "flip Matty" twice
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
