import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from fpvedit.combo import (
    COMBO_VERSION,
    Combo,
    ComboRun,
    Trick,
    relabel,
    run_from_json,
    run_to_json,
    trick_points,
)
from fpvedit.history import FlightHistory
from fpvedit.learned import Example, LearnedNames, distance, from_answers, load

ROLL = (20.0, 60.0, 350.0)  # a roll as the camera sees it: mostly roll, some yaw and tilt


def taught(*examples: tuple[tuple[float, float, float], str]) -> LearnedNames:
    return LearnedNames(tuple(Example(turn, name) for turn, name in examples))


def test_one_answer_changes_nothing() -> None:
    names = taught((ROLL, "barrel roll"))
    assert names.name("roll", ROLL) == "roll"


def test_two_agreeing_answers_rename_close_turns() -> None:
    names = taught((ROLL, "barrel roll"), ((10.0, 40.0, 330.0), "barrel roll"))
    assert names.name("roll", (15.0, 55.0, 340.0)) == "barrel roll"


def test_answers_teach_only_turns_measured_the_same_way() -> None:
    # A back flip read 240 degrees by the picture's axes, and 360 by the whole-flight reader.
    old = [
        {"key": f"a|{i}", "turn": [250, 10, 20], "shown": "back flip", "answer": "split-S"}
        for i in range(2)
    ]
    new = [{**entry, "key": f"b|{i}", "quad_axes": True} for i, entry in enumerate(old)]
    flip = (355.0, 5.0, 10.0)
    assert from_answers(old).name("back flip", flip) == "split-S"
    assert from_answers(old).name("back flip", flip, quad_axes=True) == "back flip"
    assert from_answers(new).name("back flip", flip, quad_axes=True) == "split-S"
    run = _run()
    whole = replace(run.combos[0].tricks[0], quad_axes=True)
    run = replace(run, combos=(replace(run.combos[0], tricks=(whole,)),))
    names = taught((ROLL, "double roll"), (ROLL, "double roll"))
    assert relabel(run, names).combos[0].tricks[0].name == "roll"
    back = run_from_json(run_to_json(run))
    assert back is not None and back.combos[0].tricks == (whole,)


def test_a_turn_far_from_every_answer_keeps_the_rules_name() -> None:
    names = taught((ROLL, "barrel roll"), ((10.0, 40.0, 330.0), "barrel roll"))
    assert names.name("back flip", (360.0, 0.0, 0.0)) == "back flip"


def test_answers_that_disagree_change_nothing() -> None:
    names = taught((ROLL, "barrel roll"), (ROLL, "roll"), (ROLL, "aileron roll"))
    assert names.name("roll", ROLL) == "roll"


def test_a_left_roll_learns_from_a_right_roll() -> None:
    names = taught((ROLL, "barrel roll"), (ROLL, "barrel roll"))
    left = (20.0, -60.0, -350.0)
    assert distance(ROLL, left) == 0.0
    assert names.name("roll", left) == "barrel roll"


def test_a_front_flip_does_not_learn_from_a_back_flip() -> None:
    names = taught(((360.0, 0.0, 0.0), "loop"), ((350.0, 0.0, 0.0), "loop"))
    assert names.name("front flip", (-360.0, 0.0, 0.0)) == "front flip"


def test_answers_become_examples() -> None:
    entries: list[dict[str, Any]] = [
        {"key": "a|1", "shown": "roll", "answer": "yes", "turn": [1, 2, 300]},
        {"key": "b|2", "shown": "flip", "answer": "split-S", "turn": [200, 0, 180]},
        {"key": "c|3", "shown": "flip", "answer": "no", "turn": [200, 0, 180]},
        {"key": "d|4", "shown": "flip", "answer": "split-S"},  # from before turns were kept
        {"key": "b|2", "shown": "flip", "answer": "power loop", "turn": [200, 0, 180]},
    ]
    examples = from_answers(entries).examples
    assert sorted(e.name for e in examples) == ["power loop", "roll"]


def test_load_skips_damaged_lines_and_missing_files(tmp_path: Path) -> None:
    file = tmp_path / "my-names.jsonl"
    assert load(file).examples == ()
    good = {"key": "a|1", "shown": "roll", "answer": "yes", "turn": [1, 2, 300]}
    file.write_text("{oops\n" + json.dumps(good) + "\n", encoding="utf-8")
    assert len(load(file).examples) == 1


def _run() -> ComboRun:
    tricks = (
        Trick(1.0, 1.5, "roll", 1.0, True, trick_points("roll"), ROLL),
        Trick(1.8, 2.0, "power loop", 0.0, True, trick_points("power loop")),
    )
    total = sum(t.points for t in tricks) * 2
    return ComboRun(COMBO_VERSION, (Combo(tricks, total, "NICE", "FFFFFF"),))


def test_relabel_renames_turns_and_adds_the_points_up_again() -> None:
    names = taught((ROLL, "double roll"), (ROLL, "double roll"))
    combo = relabel(_run(), names).combos[0]
    assert [t.name for t in combo.tricks] == ["double roll", "power loop"]
    assert combo.tricks[0].points == trick_points("double roll")
    assert combo.points == (trick_points("double roll") + trick_points("power loop")) * 2


def test_the_turn_is_kept_with_saved_combos() -> None:
    back = run_from_json(run_to_json(_run()))
    assert back is not None
    assert back.combos[0].tricks[0].turn == ROLL
    assert back.combos[0].tricks[1].turn is None


def test_saved_flights_show_the_names_taught_since(tmp_path: Path) -> None:
    names_file = tmp_path / "my-names.jsonl"
    history = FlightHistory(tmp_path / "flights.sqlite", names_file=names_file)
    history._db.execute(  # a saved flight, as an import leaves it
        "INSERT INTO flights (key, name, batch, version, status, conditions, flying_s,"
        " freestyle, flow, difficulty, variety, linking, continuity, smoothness, crashes,"
        " turns, disqualified, combos) VALUES ('k', 'f', 1, 1, 'scored', 'ok', 60, 50, 50,"
        " 50, 50, 50, 50, 50, 0, 3, '', ?)",
        (run_to_json(_run()),),
    )
    run = history.flights()[0].combo_run
    assert run is not None and run.combos[0].tricks[0].name == "roll"
    answers = [
        {"key": f"r|{i}", "shown": "roll", "answer": "double roll", "turn": list(ROLL)}
        for i in range(2)
    ]
    names_file.write_text("\n".join(json.dumps(a) for a in answers), encoding="utf-8")
    run = history.flights()[0].combo_run
    assert run is not None and run.combos[0].tricks[0].name == "double roll"
    history.close()


def test_the_check_names_each_answer_from_the_others() -> None:
    roll, flip = (20.0, 60.0, 350.0), (360.0, 10.0, 5.0)
    answers = [
        {"key": "a", "turn": list(roll), "shown": "roll", "answer": "double roll"},
        {"key": "b", "turn": list(roll), "shown": "roll", "answer": "double roll"},
        {"key": "c", "turn": list(roll), "shown": "roll", "answer": "double roll"},
        {"key": "d", "turn": list(flip), "shown": "back flip", "answer": "yes"},
    ]
    # each roll is learned from the two others; the lone flip keeps the rules' name
    assert from_answers(answers).check() == (4, 1, 4)


def test_a_plain_flip_gets_the_closest_turn_name_never_a_position_trick() -> None:
    from fpvedit.learned import GENERAL, TURN_NAMES, closest_trick
    from fpvedit.tricktionary import TEMPLATES

    names = LearnedNames()
    for shown in GENERAL:
        guess = names.name(shown, (250.0, 30.0, 240.0))
        assert guess == closest_trick((250.0, 30.0, 240.0))
        assert guess in TURN_NAMES
    # Every dictionary turn, however it was flown, gives a turn's name.
    assert {closest_trick(turn) for _, turn in TEMPLATES} <= TURN_NAMES
    assert names.name("roll", (0.0, 40.0, 300.0)) == "roll"  # a roll is a roll, not a huck
    assert names.name("back flip", (360.0, 0.0, 0.0)) == "back flip"  # already specific
    assert names.name("flip", None) == "flip"  # nothing measured to guess from


def test_a_yes_to_a_name_whose_meaning_changed_teaches_nothing() -> None:
    turn = [250.0, 20.0, 240.0]
    answers = [
        {"key": "a", "turn": turn, "shown": "rodeo flip", "answer": "yes"},  # old rodeo
        {"key": "b", "turn": turn, "shown": "hurricane flip", "answer": "yes"},
        {"key": "c", "turn": turn, "shown": "flip", "answer": "laser flip"},  # picked
    ]
    assert [e.name for e in from_answers(answers).examples] == ["laser flip"]
