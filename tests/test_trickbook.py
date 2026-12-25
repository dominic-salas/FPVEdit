"""The trick book: the names the app gives, and the pilot's examples of each."""

from __future__ import annotations

from pathlib import Path

import pytest

from fpvedit.combo import COMBO_VERSION, ComboRun, Trick, combo_of, trick_points
from fpvedit.history import FlightHistory
from fpvedit.learned import NOT_A_TRICK
from fpvedit.scoring import SCORER_VERSION, FlightScore, Status
from fpvedit.trickbook import BY_NAME, ENTRIES, PICKS, base_name, sightings
from fpvedit.trickreader.dictionary import TRICKS
from fpvedit.tricks import COMBOS


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("double back flip", "back flip"),
        ("3x roll", "roll"),
        ("half yaw spin", "yaw spin"),
        ("1 1/2 rolls", "roll"),
        ("rodeo flip", "rodeo flip"),
        ("double flip Matty", "double flip Matty"),
        ("tic-toc", "tic-toc"),
    ],
)
def test_the_size_is_not_part_of_the_trick(name: str, base: str) -> None:
    assert base_name(name) == base


def test_every_name_the_app_gives_is_in_the_book() -> None:
    given = {"back flip", "front flip", "roll", "yaw spin", "corkscrew", *COMBOS.values()}
    given |= {"power loop", "tic-toc", "trippy spin", "tornado dive"}
    given |= {base_name(trick.name) for trick in TRICKS}  # the whole-flight reader's
    given |= {"orbit", "figure 8", "perch"}
    assert given <= {entry.name for entry in ENTRIES if entry.named}
    assert "close pass" not in BY_NAME
    assert NOT_A_TRICK in PICKS and len(set(PICKS)) == len(PICKS)


def test_sightings_count_each_trick_and_keep_the_best(tmp_path: Path) -> None:
    history = FlightHistory(":memory:")
    good = FlightScore(Status.SCORED, SCORER_VERSION, 60.0, "daylight", freestyle=40.0, flow=50.0)
    paths = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for number, path in enumerate(paths):
        path.write_bytes(str(number).encode())
    history.record([(p, good) for p in paths])
    low = Trick(1, 2, "roll", 1, True, trick_points("roll"))
    high = Trick(5, 6, "double roll", 2, True, trick_points("double roll"))
    history.set_combos(paths[0], ComboRun(COMBO_VERSION, (combo_of((low,)),)))
    history.set_combos(paths[1], ComboRun(COMBO_VERSION, (combo_of((high, low)),)))
    seen = sightings(history.flights())
    assert seen["roll"].count == 3
    assert seen["roll"].trick == high
    assert seen["roll"].flight.name == "b.mp4"
