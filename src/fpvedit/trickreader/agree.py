"""One reading of a flight from several: its goggles, its action camera and both together.

Each camera blurs and loses the picture at other moments, so where one misnames a trick the
others often don't. What most of them say happened is what happened; where all differ, the
first one (both cameras together) is taken.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import accumulate

from fpvedit.trickreader.decode import Read, Reading

# Tricks of two readings that share less than this (s) follow each other.
TOUCH_S = 0.25


def agreed(readings: Sequence[Reading]) -> Reading:
    """The tricks most of ``readings`` (of one flight, on one clock) name, moment by moment.
    The strokes are those of all of them, one after another."""
    offsets = [0, *accumulate(len(reading.strokes) for reading in readings)]
    said = sorted(
        (
            (who, replace(trick, strokes=tuple(k + offsets[who] for k in trick.strokes)))
            for who, reading in enumerate(readings)
            for trick in reading.tricks
        ),
        key=lambda one: one[1].start,
    )
    moments: list[list[tuple[int, Read]]] = []
    until = 0.0
    for who, trick in said:
        if moments and trick.start < until - TOUCH_S:
            moments[-1].append((who, trick))
            until = max(until, trick.end)
        else:
            moments.append([(who, trick)])
            until = trick.end
    tricks: list[Read] = []
    for moment in moments:
        chains = [[t for who, t in moment if who == k] for k in range(len(readings))]
        names = [tuple(t.name for t in chain) for chain in chains]
        tricks += chains[max(range(len(names)), key=lambda k: (names.count(names[k]), -k))]
    return Reading(
        tuple(tricks),
        tuple(stroke for reading in readings for stroke in reading.strokes),
        readings[0].unexplained,
    )
