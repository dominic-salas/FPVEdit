"""Trick names go on screen only once the pilot's answers show they are right."""

from __future__ import annotations

from pathlib import Path

import pytest

from fpvedit.combo import COMBO_VERSION, Combo, ComboRun, Trick
from fpvedit.history import FlightHistory
from fpvedit.scoring import SCORER_VERSION, FlightScore, Status
from fpvedit.trickbook import (
    BY_NAME,
    MIN_CHECKS,
    NOT_A_TRICK,
    PICKS,
    Check,
    base_name,
    checks,
    family,
    renamed,
    renamer,
    sightings,
)
from fpvedit.tricks import COMBOS


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("double back flip", "back flip"),
        ("3x roll", "roll"),
        ("half yaw spin", "yaw spin"),
        ("1 1/2 rolls", "roll"),
        ("rodeo flip", "rodeo flip"),
        ("tic-toc", "tic-toc"),
    ],
)
def test_the_size_is_not_part_of_the_trick(name: str, base: str) -> None:
    assert base_name(name) == base


def test_every_name_the_app_gives_is_in_the_book() -> None:
    given = {"back flip", "front flip", "roll", "yaw spin", "corkscrew", *COMBOS.values()}
    given |= {"power loop", "tic-toc", "trippy spin", "tornado dive", "close pass"}
    assert given <= set(BY_NAME)
    assert NOT_A_TRICK in PICKS and len(set(PICKS)) == len(PICKS)


def test_an_unconfirmed_name_shows_its_family_with_its_size() -> None:
    assert family("double back flip") == "double flip"
    assert family("rodeo flip") == "flip"
    assert family("roll") == "roll"
    assert family("close pass") == "close pass"
    assert family("a name nobody knows") == "a name nobody knows"


def test_a_name_is_confirmed_by_enough_right_answers() -> None:
    answers = [("back flip", "yes")] * (MIN_CHECKS - 1)
    assert not checks(answers)["back flip"].confirmed
    found = checks([*answers, ("double back flip", "yes")])
    assert found["back flip"] == Check(MIN_CHECKS, MIN_CHECKS)
    assert found["back flip"].confirmed
    shown = renamer(found)
    assert shown("double back flip") == "double back flip"
    assert shown("rodeo flip") == "flip"


def test_wrong_answers_hold_a_name_back_and_a_pick_checks_only_the_shown_name() -> None:
    found = checks([("flip", "split-S"), ("roll", "no"), ("roll", "yes"), ("roll", NOT_A_TRICK)])
    assert found["flip"] == Check(0, 1)
    assert "split-S" not in found
    assert found["roll"] == Check(1, 3)
    assert NOT_A_TRICK not in found
    assert found["roll"].to_go > 0
    check = found["roll"]
    after = Check(check.right + check.to_go, check.asked + check.to_go)
    assert after.confirmed


def test_renaming_keeps_the_points() -> None:
    run = ComboRun(
        COMBO_VERSION, (Combo((Trick(1, 2, "rodeo flip", 1, True, 400),), 400, "OK!", "x"),)
    )
    shown = renamed(run, renamer({}))
    assert shown.combos[0].tricks[0].name == "flip"
    assert shown.combos[0].points == 400


def test_sightings_count_each_trick_and_keep_the_best(tmp_path: Path) -> None:
    history = FlightHistory(":memory:")
    good = FlightScore(Status.SCORED, SCORER_VERSION, 60.0, "daylight", freestyle=40.0, flow=50.0)
    paths = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for number, path in enumerate(paths):
        path.write_bytes(str(number).encode())
    history.record([(p, good) for p in paths])
    low = Trick(1, 2, "roll", 1, True, 250)
    high = Trick(5, 6, "double roll", 2, True, 600)
    history.set_combos(paths[0], ComboRun(COMBO_VERSION, (Combo((low,), 250, "OK!", "x"),)))
    history.set_combos(paths[1], ComboRun(COMBO_VERSION, (Combo((high, low), 1700, "NICE!", "x"),)))
    seen = sightings(history.flights())
    assert seen["roll"].count == 3
    assert seen["roll"].trick == high
    assert seen["roll"].flight.name == "b.mp4"
