"""Badges, the weekly challenge and the import recap come from the saved flights."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from fpvedit.badges import CHALLENGES, challenge_done, earned, recap, weekly_challenge
from fpvedit.combo import COMBO_VERSION, Combo, ComboRun, Trick
from fpvedit.history import FlightHistory
from fpvedit.scoring import SCORER_VERSION, FlightScore, Status

GOOD = FlightScore(Status.SCORED, SCORER_VERSION, 60.0, "daylight", freestyle=40.0, flow=50.0)
ROLL = Trick(1.0, 1.5, "roll", 1.0, True, 250)
DOUBLE = Trick(2.0, 3.0, "double back flip", 2.0, True, 750)


def combo(*tricks: Trick, points: int = 500, bailed: bool = False) -> ComboRun:
    return ComboRun(COMBO_VERSION, (Combo(tricks, points, "NICE!", "57FF6B", bailed),))


def saved(
    tmp_path: Path, runs: list[ComboRun], *, today: date = date(2026, 12, 2), batches: int = 1
) -> FlightHistory:
    history = FlightHistory(":memory:")
    paths = []
    for number in range(len(runs)):
        path = tmp_path / f"{number:02d}.mp4"
        path.write_bytes(str(number).encode())
        paths.append(path)
    per = max(1, len(paths) // batches)
    for start in range(0, len(paths), per):
        history.record([(p, GOOD) for p in paths[start : start + per]], today=today)
    for path, run in zip(paths, runs, strict=True):
        history.set_combos(path, run)
    return history


def test_badges_are_earned_by_the_first_flight_that_meets_them(tmp_path: Path) -> None:
    history = saved(
        tmp_path,
        [combo(ROLL), combo(ROLL, DOUBLE), combo(*[ROLL] * 5, points=6000)],
    )
    got = {e.badge.key: e.flight.name for e in earned(history.flights())}
    assert got["double"] == "01.mp4"
    assert got["five"] == "02.mp4"
    assert got["awesome"] == "02.mp4"
    assert "insane" not in got
    assert "ten" not in got


def test_a_bailed_combo_earns_nothing(tmp_path: Path) -> None:
    history = saved(tmp_path, [combo(*[DOUBLE] * 5, points=0, bailed=True)])
    assert earned(history.flights()) == []


def test_ten_scored_flights_earn_a_badge(tmp_path: Path) -> None:
    history = saved(tmp_path, [ComboRun(COMBO_VERSION)] * 10)
    assert [e.badge.key for e in earned(history.flights())] == ["ten"]


def test_the_challenge_changes_each_week_and_holds_all_week() -> None:
    monday, sunday, next_monday = date(2026, 11, 30), date(2026, 12, 6), date(2026, 12, 7)
    assert weekly_challenge(monday) == weekly_challenge(sunday)
    assert weekly_challenge(monday) != weekly_challenge(next_monday)
    weeks = {
        weekly_challenge(date(2026, 1, 5) + timedelta(weeks=i)).text for i in range(len(CHALLENGES))
    }
    assert len(weeks) == len(CHALLENGES)


def test_only_a_flight_from_this_week_meets_the_challenge(tmp_path: Path) -> None:
    today = date(2026, 12, 2)
    challenge = weekly_challenge(today)
    # Find a flight that meets this week's challenge, whatever it is.
    candidates = [
        combo(ROLL, ROLL, ROLL, ROLL, ROLL, points=2000),
        ComboRun(
            COMBO_VERSION,
            (Combo((Trick(1, 2, "power loop", 0, True, 300), ROLL), 600, "NICE!", "x"),),
        ),
        combo(Trick(1, 1.5, "back flip", 1, True, 250), ROLL, ROLL, ROLL, points=2000),
    ]
    history = saved(tmp_path, candidates, today=today)
    flights = history.flights()
    for flight in flights:
        history.set_longest_line(Path(str(flight.source)), 75.0)
    flights = history.flights()
    assert any(challenge.test(f) for f in flights)
    assert challenge_done(flights, today) is not None
    assert challenge_done(flights, date(2026, 12, 14)) is None  # another week


def test_recap_names_the_latest_import_its_best_and_what_is_new(tmp_path: Path) -> None:
    history = saved(tmp_path, [combo(ROLL), combo(ROLL, DOUBLE, points=2000)], batches=2)
    text = recap(history.flights())
    assert text.startswith("Last import: 1 flight")
    assert "2,000 NICE!" in text
    assert "01.mp4" in text
    assert "a new personal best" in text
    assert "Double up" in text and "Great!" in text


def test_recap_of_no_flights_is_empty() -> None:
    assert recap([]) == ""
