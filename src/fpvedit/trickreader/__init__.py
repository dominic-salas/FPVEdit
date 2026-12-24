"""Reading tricks from how the quad turned: the attitude track (`track`), its strokes
(`strokes`), the trick dictionary (`dictionary`), the whole-flight decoder (`decode`),
perches (`perch`), and orbits and figure 8s (`circles`)."""

from dataclasses import replace

from fpvedit.trickreader.circles import orbits
from fpvedit.trickreader.decode import Read, Reading, decode
from fpvedit.trickreader.perch import perches
from fpvedit.trickreader.strokes import Stroke, strokes
from fpvedit.trickreader.track import Track, from_gyro, from_picture


def read_track(track: Track) -> Reading:
    """Every trick in ``track``: the best chain that explains its turning, and the perches
    and orbits between."""
    reading = decode(strokes(track), track)
    perched = [Read("perch", start, end, (), 1.0) for start, end in perches(track)]
    # Turning the chain names already is not an orbit as well.
    circled = [
        Read(name, start, end, (), 1.0)
        for name, start, end in orbits(track)
        if not any(t.start < end and t.end > start for t in reading.tricks)
    ]
    tricks = sorted([*reading.tricks, *perched, *circled], key=lambda trick: trick.start)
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
