"""One flight, several readings of it: what most of them name counts."""

from __future__ import annotations

from fpvedit.trickreader.agree import agreed
from fpvedit.trickreader.decode import Read, Reading
from fpvedit.trickreader.strokes import Stroke


def _stroke(at: float) -> Stroke:
    level = (1.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0)
    return Stroke(at, at + 0.5, (0.0, 0.0, 1.0), 360.0, 720.0, 900.0, 1.0, *level, 1.0)


def _reading(*tricks: tuple[str, float, float]) -> Reading:
    return Reading(
        tuple(Read(name, a, b, (k,), 0.9) for k, (name, a, b) in enumerate(tricks)),
        tuple(_stroke(a) for _, a, _ in tricks),
    )


def _names(reading: Reading) -> list[str]:
    return [trick.name for trick in reading.tricks]


def test_two_of_three_outvote_the_first() -> None:
    both = _reading(("roll", 1.0, 1.6), ("split-S", 5.0, 6.0))
    goggles = _reading(("split-S", 1.0, 2.0), ("split-S", 5.1, 6.0))
    camera = _reading(("split-S", 1.1, 2.0), ("tornado dive", 5.0, 6.1))
    assert _names(agreed([both, goggles, camera])) == ["split-S", "split-S"]


def test_where_all_differ_the_first_counts() -> None:
    readings = [_reading((name, 1.0, 1.6)) for name in ("roll", "yaw spin", "tornado dive")]
    assert _names(agreed(readings)) == ["roll"]


def test_a_trick_only_one_sees_counts() -> None:
    # The others blurred there: it takes a trick to name one.
    assert _names(agreed([_reading(), _reading(), _reading(("moonwalk", 1.0, 2.6))])) == [
        "moonwalk"
    ]


def test_a_long_trick_stands_against_its_parts() -> None:
    parts = _reading(("back flip", 1.0, 1.5), ("roll", 1.6, 2.0))
    whole = _reading(("rodeo flip", 1.0, 3.0))
    assert _names(agreed([parts, whole, whole])) == ["rodeo flip"]


def test_tricks_right_after_each_other_stay_apart() -> None:
    first = _reading(("roll", 1.0, 1.6), ("back flip", 1.6, 2.2))
    second = _reading(("roll", 1.0, 1.7), ("front flip", 1.6, 2.2))
    third = _reading(("yaw spin", 1.0, 1.6), ("front flip", 1.65, 2.2))
    assert _names(agreed([first, second, third])) == ["roll", "front flip"]


def test_strokes_still_belong_to_their_trick() -> None:
    readings = [
        _reading(("roll", 1.0, 1.6)),
        _reading(("power loop", 0.0, 0.5), ("split-S", 1.0, 1.6)),
        _reading(("split-S", 1.0, 1.6)),
    ]
    result = agreed(readings)
    assert _names(result) == ["power loop", "split-S"]
    assert [[result.strokes[k].start for k in t.strokes] for t in result.tricks] == [[0.0], [1.0]]
