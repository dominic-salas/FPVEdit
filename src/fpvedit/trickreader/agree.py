"""One reading of a flight from several: its goggles, its action camera and both together.

Each camera blurs and loses the picture at other moments, and what it loses it names nothing
from; it seldom names a trick where there was none. So a trick only one of them saw counts
too, and where they name different ones the name most of them give does, then the one that
fits its turns best. A reading counts for as much as its camera could see of the turns, and
what one camera alone read from a blur is left out. So is a slow spin over the ground that
only one saw: a camera that loses the picture down there reads one easily.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import accumulate
from statistics import fmean, median

from fpvedit.trickreader.decode import Read, Reading

# Tricks of two readings that share less than this (s) follow each other.
TOUCH_S = 0.25
# Two readings saw the same trick if they share this much of the longer one.
SAME = 0.4
# What only one of several readings saw is no such trick. (A pilot was asked about three that
# only one saw: none was one.)
TAKES_TWO = ("tornado dive",)
# An orbit is seen by what stays in the middle of the picture. A camera that lost that reads
# its turning only, as one of these; the orbit counts if this share of them is inside it.
ORBIT_LIKE = ("tornado dive", "yaw spin", "split-S")
WITHIN = 0.6
# A trick only one of them saw has to be measured this surely.
BLURRED = 0.3
STILL = 0.8  # what a reading without turns counts for: as much as a good one
# Its best fit counts for this many readings, and the first one (both cameras together) for
# this much more than another.
FIT = 0.6
FIRST = 0.1


@dataclass
class _Seen:
    """One trick as one or more of the readings saw it."""

    name: str
    degrees: float  # how far it turned
    sure: dict[int, float] = field(default_factory=dict)  # how well each reading measured it
    tricks: dict[int, Read] = field(default_factory=dict)

    @property
    def start(self) -> float:
        return median(t.start for t in self.tricks.values())

    @property
    def end(self) -> float:
        return median(t.end for t in self.tricks.values())

    @property
    def worth(self) -> float:
        votes = len(self.tricks) + (FIRST if 0 in self.tricks else 0.0)
        said = votes + FIT * fmean(t.fit for t in self.tricks.values())
        # A long trick stands against all the shorter ones it was cut into.
        return float(said * fmean(self.sure.values()) * self.degrees**0.5)

    @property
    def counts(self) -> bool:
        """Whether it stands if no other reading saw it."""
        return self.name not in TAKES_TWO and max(self.sure.values()) >= BLURRED

    def matches(self, trick: Read) -> bool:
        shared = min(self.end, trick.end) - max(self.start, trick.start)
        longer = max(self.end - self.start, trick.end - trick.start)
        return self.name == trick.name and shared >= SAME * longer


def _sure(reading: Reading, trick: Read) -> float:
    """How well the turns of ``trick`` could be measured; a perch or an orbit has none, and
    stands on what the picture showed."""
    turns = [reading.strokes[k] for k in trick.strokes]
    turned = sum(turn.degrees for turn in turns)
    return sum(turn.sure * turn.degrees for turn in turns) / turned if turned else STILL


def _part_of(one: _Seen, orbit: _Seen) -> bool:
    """Whether ``one`` is only the turning of an ``orbit`` that another reading saw."""
    shared = min(one.end, orbit.end) - max(one.start, orbit.start)
    return one.name in ORBIT_LIKE and shared >= WITHIN * (one.end - one.start)


def agreed(readings: Sequence[Reading]) -> Reading:
    """The best chain of the tricks ``readings`` (of one flight, on one clock) name between
    them. The strokes are those of all of them, one after another."""
    offsets = [0, *accumulate(len(reading.strokes) for reading in readings)]
    seen: list[_Seen] = []
    for who, reading in enumerate(readings):
        for trick in reading.tricks:
            own = replace(trick, strokes=tuple(k + offsets[who] for k in trick.strokes))
            found = next((s for s in seen if who not in s.tricks and s.matches(trick)), None)
            if found is None:
                turned = sum(reading.strokes[k].degrees for k in trick.strokes)
                found = _Seen(trick.name, turned or 360.0)
                seen.append(found)
            found.tricks[who], found.sure[who] = own, _sure(reading, trick)
    if len(readings) > 1:
        seen = [one for one in seen if len(one.tricks) > 1 or one.counts]
    orbits = [one for one in seen if one.name == "orbit"]
    seen = [one for one in seen if not any(_part_of(one, orbit) for orbit in orbits)]
    seen.sort(key=lambda one: one.end)
    ends = [one.end for one in seen]
    best: list[tuple[float, tuple[_Seen, ...]]] = [(0.0, ())]
    for k, one in enumerate(seen):
        before = best[min(k, bisect_right(ends, one.start + TOUCH_S))]
        taken = (before[0] + one.worth, (*before[1], one))
        best.append(taken if taken[0] > best[k][0] else best[k])
    tricks = [one.tricks[min(one.tricks)] for one in best[-1][1]]
    return Reading(
        tuple(sorted(tricks, key=lambda trick: trick.start)),
        tuple(stroke for reading in readings for stroke in reading.strokes),
        readings[0].unexplained,
    )
