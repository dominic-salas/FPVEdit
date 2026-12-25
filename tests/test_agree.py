"""One flight, several readings of it: what most of them name counts."""

from __future__ import annotations

from fpvedit.trickreader.agree import agreed
from fpvedit.trickreader.decode import Read, Reading
from fpvedit.trickreader.strokes import Stroke


def _stroke(start: float, end: float, rate: float = 600.0, sure: float = 1.0) -> Stroke:
    level = (1.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0)
    turned = rate * (end - start)
    return Stroke(start, end, (0.0, 0.0, 1.0), turned, rate, 1.2 * rate, 1.0, *level, sure)


def _reading(*tricks: tuple[str, float, float]) -> Reading:
    return Reading(
        tuple(Read(name, a, b, (k,), 0.9) for k, (name, a, b) in enumerate(tricks)),
        tuple(_stroke(a, b) for _, a, b in tricks),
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


def test_what_one_camera_read_from_a_blur_does_not_count() -> None:
    # As on 2026-11-30 at 1:04: the goggles blurred, and read a roll and a laser flip where
    # both cameras together showed a split-S reverse.
    clear = Reading(
        (Read("split-S reverse", 1.0, 2.8, (0, 1), 0.56),),
        (_stroke(1.0, 2.26, 165.0, 0.78), _stroke(2.26, 2.8, 280.0, 0.33)),
    )
    blurred = Reading(
        (Read("roll", 1.46, 2.2, (0,), 0.75), Read("laser flip", 2.24, 3.3, (1,), 0.97)),
        (_stroke(1.46, 2.2, 500.0, 0.4), _stroke(2.24, 3.3, 325.0, 0.26)),
    )
    assert _names(agreed([clear, blurred, _reading()])) == ["split-S reverse"]
    assert _names(agreed([_reading(), blurred, _reading()])) == ["roll"]


def test_a_spin_over_the_ground_takes_two() -> None:
    dive = _reading(("tornado dive", 1.0, 2.5))
    assert _names(agreed([_reading(), dive, _reading()])) == []
    assert _names(agreed([_reading(), dive, dive])) == ["tornado dive"]
    assert _names(agreed([dive])) == ["tornado dive"]


def test_the_camera_that_kept_the_middle_in_sight_knows_the_orbit() -> None:
    turning, orbit = _reading(("split-S", 1.0, 3.2)), _reading(("orbit", 1.1, 3.1))
    assert _names(agreed([turning, turning, orbit])) == ["orbit"]
    before = _reading(("split-S", 0.0, 2.0))
    assert _names(agreed([before, before, orbit])) == ["split-S"]


def test_a_long_trick_stands_against_its_parts() -> None:
    parts = _reading(("back flip", 1.0, 1.5), ("roll", 1.6, 2.0))
    whole = _reading(("rodeo flip", 1.0, 3.0))
    assert _names(agreed([parts, whole, whole])) == ["rodeo flip"]


def test_a_snapped_flip_stands_against_a_slow_turn_one_sees() -> None:
    flip = Reading((Read("back flip", 1.4, 1.75, (0,), 0.9),), (_stroke(1.4, 1.75, 1000.0),))
    turn = Reading((Read("yaw spin", 1.0, 2.6, (0,), 0.9),), (_stroke(1.0, 2.6, 200.0),))
    assert _names(agreed([flip, turn, flip])) == ["back flip"]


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
