"""Reading tricks from how the quad turned: the attitude track (`track`), its strokes
(`strokes`), the trick dictionary (`dictionary`), the whole-flight decoder (`decode`),
perches (`perch`), orbits and figure 8s (`circles`), and what several cameras agree on
(`agree`)."""

import math
from dataclasses import replace

from fpvedit.trickreader.agree import agreed
from fpvedit.trickreader.circles import Circle, circles, flown_round, orbits, reverse_orbits
from fpvedit.trickreader.decode import Read, Reading, decode
from fpvedit.trickreader.perch import perches
from fpvedit.trickreader.strokes import Stroke, strokes
from fpvedit.trickreader.track import Track, from_gyro, from_picture

SPINS = ("tornado dive", "yaw spin")  # what a part of a long orbit looks like
LONGER = 0.75  # ... and it takes at most this share of the orbit's time
# What an orbit seen in the picture (`Track.held`) may turn like, all of it or a part.
ROUND = (*SPINS, "roll", "barrel roll", "corkscrew", "trippy spin", "makita flip")
WITHIN = 0.6  # a trick is a part of the orbit if this share of it is inside


def _carved(reading: Reading, spin: Read, rounds: list[Circle]) -> bool:
    """Whether a yaw spin is only a slow part of one of the circles ``rounds``."""
    turned = sum(reading.strokes[k].spin for k in spin.strokes)
    return any(flown_round(c, spin.start, spin.end, turned) for c in rounds)


def _inside(trick: Read, start: float, end: float) -> bool:
    shared = min(trick.end, end) - max(trick.start, start)
    return shared >= WITHIN * (trick.end - trick.start)


def _with_reverse_orbits(reading: Reading, chain: list[Read], track: Track) -> list[Read]:
    """``chain`` with every trippy spin in one piece. Going round with the camera at the sky
    turns a little about every axis of the quad, so its strokes come out as bits of others."""
    for start, end in reverse_orbits(track):
        parts = [t for t in chain if _inside(t, start, end) or t.name == "trippy spin"]
        parts = [t for t in parts if t.start < end and t.end > start]
        chain = [t for t in chain if t not in parts]
        start = max([start, *(t.end for t in chain if t.start < start < t.end)])
        end = min([end, *(t.start for t in chain if t.start < end < t.end)])
        strokes = tuple(
            k
            for k, stroke in enumerate(reading.strokes)
            if min(stroke.end, end) - max(stroke.start, start) > 0.5 * (stroke.end - stroke.start)
        )
        chain.append(Read("trippy spin", start, end, strokes, 1.0))
    return chain


def read_track(track: Track) -> Reading:
    """Every trick in ``track``: the best chain that explains its turning, and the perches
    and orbits between. With other tracks of the same flight, what most of them say."""
    if track.others:
        return agreed([read_track(one) for one in (replace(track, others=()), *track.others)])
    reading = decode(strokes(track), track)
    perched = [Read("perch", start, end, (), 1.0) for start, end in perches(track)]
    rounds = circles(track)
    chain = [t for t in reading.tricks if t.name != "yaw spin" or not _carved(reading, t, rounds)]
    chain = _with_reverse_orbits(reading, chain, track)
    circled = []
    for name, start, end in orbits(track):
        inside = [t for t in chain if t.start < end and t.end > start]
        # A slow spin that is only a part of a longer steady circle is that circle; any
        # other turning the chain names already is not an orbit as well.
        if math.isfinite(track.held(start, end)):
            inside = [t for t in inside if _inside(t, start, end)]
            # What it swung round grew in the middle of the picture: no split-S does that.
            watched = any(c.watched and c.start == start for c in rounds)
            parts = all(t.name in ROUND or (watched and t.name == "split-S") for t in inside)
        else:
            parts = all(
                t.name in SPINS and t.end - t.start < LONGER * (end - start) for t in inside
            )
        if parts:
            chain = [t for t in chain if t not in inside]
            circled.append(Read(name, start, end, (), 1.0))
    tricks = sorted([*chain, *perched, *circled], key=lambda trick: trick.start)
    return replace(reading, tricks=tuple(tricks))


__all__ = [
    "Read",
    "Reading",
    "Stroke",
    "Track",
    "decode",
    "from_gyro",
    "from_picture",
    "orbits",
    "perches",
    "read_track",
    "strokes",
]
