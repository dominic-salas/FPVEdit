"""Reading tricks from how the quad turned: the attitude track (`track`), its strokes
(`strokes`), the trick dictionary (`dictionary`) and the whole-flight decoder (`decode`)."""

from fpvedit.trickreader.decode import Read, Reading, decode
from fpvedit.trickreader.strokes import Stroke, strokes
from fpvedit.trickreader.track import Track, from_gyro, from_picture


def read_track(track: Track) -> Reading:
    """Every trick in ``track``, as the best chain that explains its turning."""
    return decode(strokes(track), track)


__all__ = [
    "Read",
    "Reading",
    "Stroke",
    "Track",
    "decode",
    "from_gyro",
    "from_picture",
    "read_track",
    "strokes",
]
