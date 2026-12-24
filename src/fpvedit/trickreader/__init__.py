"""Reading tricks from how the quad turned: the attitude track (`track`), its strokes
(`strokes`), the trick dictionary (`dictionary`), the whole-flight decoder (`decode`),
perches (`perch`), and orbits and figure 8s (`circles`)."""

from dataclasses import replace

from fpvedit.trickreader.circles import orbits
from fpvedit.trickreader.decode import Read, Reading, decode
from fpvedit.trickreader.perch import perches
from fpvedit.trickreader.strokes import Stroke, strokes
from fpvedit.trickreader.track import Track, from_gyro, from_picture

SPINS = ("tornado dive", "yaw spin")  # what a part of a long orbit looks like
LONGER = 0.75  # ... and it takes at most this share of the orbit's time


def read_track(track: Track) -> Reading:
    """Every trick in ``track``: the best chain that explains its turning, and the perches
    and orbits between."""
    reading = decode(strokes(track), track)
    perched = [Read("perch", start, end, (), 1.0) for start, end in perches(track)]
    chain = list(reading.tricks)
    circled = []
    for name, start, end in orbits(track):
        inside = [t for t in chain if t.start < end and t.end > start]
        # A slow spin that is only a part of a longer steady circle is that circle; any
        # other turning the chain names already is not an orbit as well.
        parts = all(t.name in SPINS and t.end - t.start < LONGER * (end - start) for t in inside)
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
