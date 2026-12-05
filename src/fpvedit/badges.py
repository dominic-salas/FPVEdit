"""Badges, the weekly challenge and the recap of an import, from the saved flights.

Everything here reads the flight history (`history.py`) and the combos kept with it
(`combo.py`); nothing is uploaded or compared with other pilots. A badge is earned by the
first flight that meets it and stays earned.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from fpvedit.combo import Combo
from fpvedit.history import Flight, best_combo
from fpvedit.tricks import PATTERNS

LONG_LINE_S = 60.0


def _combos(flight: Flight) -> tuple[Combo, ...]:
    run = flight.combo_run
    return tuple(c for c in run.combos if not c.bailed) if run is not None else ()


def _double(flight: Flight) -> bool:
    return any(t.turns >= 2.0 and t.name not in PATTERNS for c in _combos(flight) for t in c.tricks)


def _combo_of(count: int) -> Callable[[Flight], bool]:
    return lambda flight: any(len(c.tricks) >= count for c in _combos(flight))


def _points_of(points: int) -> Callable[[Flight], bool]:
    return lambda flight: any(c.points >= points for c in _combos(flight))


def _clean_three(flight: Flight) -> bool:
    return any(
        len(c.tricks) >= 3 and all(t.clean for t in c.tricks if t.turns) for c in _combos(flight)
    )


def _long_line(flight: Flight) -> bool:
    return flight.longest_line_s is not None and flight.longest_line_s >= LONG_LINE_S


@dataclass(frozen=True)
class Badge:
    key: str
    name: str
    how: str  # what earns it, shown on the page
    test: Callable[[Flight], bool]


BADGES = (
    Badge("double", "Double up", "A double flip or roll", _double),
    Badge("five", "Five in a row", "A combo of five tricks", _combo_of(5)),
    Badge("clean", "Clean three", "Three tricks in one combo, every turn clean", _clean_three),
    # Named after the streak word a combo of those points reaches (`combo.TIERS`).
    Badge("great", "Awesome!", "A combo worth 1,500 points", _points_of(1_500)),
    Badge("awesome", "Perfect!", "A combo worth 4,000 points", _points_of(4_000)),
    Badge("insane", "Insane!!", "A combo worth 10,000 points", _points_of(10_000)),
    Badge("line", "No resets", "A line of a minute without landing or crashing", _long_line),
)
TEN_FLIGHTS = Badge("ten", "Ten flights", "Ten flights scored", lambda flight: False)


@dataclass(frozen=True)
class Earned:
    badge: Badge
    flight: Flight  # the first flight that earned it


def earned(flights: Sequence[Flight]) -> list[Earned]:
    """The badges the flights that count have earned, in the order they were earned."""
    counted = [f for f in flights if f.counts]
    found: list[tuple[int, Earned]] = []
    for badge in BADGES:
        first = next((f for f in counted if badge.test(f)), None)
        if first is not None:
            found.append((counted.index(first), Earned(badge, first)))
    if len(counted) >= 10:
        found.append((9, Earned(TEN_FLIGHTS, counted[9])))
    return [item for _, item in sorted(found, key=lambda pair: pair[0])]


@dataclass(frozen=True)
class Challenge:
    text: str
    test: Callable[[Flight], bool]


def _trick_in_combo(name: str, count: int) -> Callable[[Flight], bool]:
    return lambda flight: any(
        len(c.tricks) >= count and any(t.name == name for t in c.tricks) for c in _combos(flight)
    )


CHALLENGES = (
    Challenge("Land a combo of three tricks with a roll in it", _trick_in_combo("roll", 3)),
    Challenge("Land a combo worth 1,500 points", _points_of(1_500)),
    Challenge("Fit a back flip into a combo of four", _trick_in_combo("back flip", 4)),
    Challenge("Fly three tricks in one combo, every turn clean", _clean_three),
    Challenge("Land a combo with a power loop in it", _trick_in_combo("power loop", 2)),
    Challenge("Land a combo of five tricks", _combo_of(5)),
    Challenge("Fly a minute without landing or crashing", _long_line),
)


def weekly_challenge(today: date) -> Challenge:
    """This week's challenge: the same all week, a new one each Monday."""
    year, week, _ = today.isocalendar()
    return CHALLENGES[(year * 53 + week) % len(CHALLENGES)]


def challenge_done(flights: Sequence[Flight], today: date) -> Flight | None:
    """The first flight scored this week that meets this week's challenge."""
    challenge = weekly_challenge(today)
    year, week, _ = today.isocalendar()
    for flight in flights:
        if not flight.counts or not flight.scored_on:
            continue
        try:
            day = date.fromisoformat(flight.scored_on)
        except ValueError:
            continue
        if day.isocalendar()[:2] == (year, week) and challenge.test(flight):
            return flight
    return None


def recap(flights: Sequence[Flight]) -> str:
    """What the latest import added: its flights, its best combo, and anything new."""
    if not flights:
        return ""
    batch = flights[-1].batch
    latest = [f for f in flights if f.batch == batch]
    before = [f for f in flights if f.batch != batch]
    counted = [f for f in latest if f.counts]
    parts = [f"Last import: {len(latest)} flight{'' if len(latest) == 1 else 's'}"]
    if len(counted) != len(latest):
        parts[0] += f", {len(counted)} counted"
    best = best_combo(latest)
    if best is not None:
        flight, combo = best
        parts.append(f"best combo {combo.points:,} {combo.word} in {flight.name}")
        record = best_combo(before)
        if before and (record is None or combo.points > record[1].points):
            parts.append("a new personal best")
    old = {e.badge.key for e in earned(before)}
    new = [e.badge.name for e in earned(flights) if e.badge.key not in old]
    if new:
        parts.append("new badge" + ("s" if len(new) > 1 else "") + ": " + ", ".join(new))
    return ", ".join(parts) + "."
