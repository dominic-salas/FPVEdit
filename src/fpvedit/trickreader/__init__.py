"""Reading tricks from how the quad turned: the attitude track (`track`), its strokes
(`strokes`), the trick dictionary (`dictionary`), the whole-flight decoder (`decode`) and
perches (`perch`)."""

from dataclasses import replace

from fpvedit.trickreader.decode import Read, Reading, decode
from fpvedit.trickreader.perch import perches
from fpvedit.trickreader.strokes import Stroke, strokes
from fpvedit.trickreader.track import Track, from_gyro, from_picture


def read_track(track: Track) -> Reading:
    """Every trick in ``track``: the best chain that explains its turning, and the perches
    between."""
    reading = decode(strokes(track), track)
    perched = [Read("perch", start, end, (), 1.0) for start, end in perches(track)]
    tricks = sorted([*reading.tricks, *perched], key=lambda trick: trick.start)
    return replace(reading, tricks=tuple(tricks))


__all__ = [
    "Read",
    "Reading",
    "Stroke",
    "Track",
    "decode",
    "from_gyro",
    "from_picture",
    "perches",
    "read_track",
    "strokes",
]
