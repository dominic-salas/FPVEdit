import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from fpvedit.app.labelpage import LabelPage, teaching_order, turns_of
from fpvedit.app.myratings import MyRatings
from fpvedit.combo import COMBO_VERSION, Combo, ComboRun, Trick, relabel
from fpvedit.learned import NOT_A_TRICK, Example, LearnedNames, load
from fpvedit.media import MediaInfo, Tools, VideoStream

ROLL = (20.0, 60.0, 350.0)
FLIP = (360.0, 10.0, 5.0)
MIXED = (250.0, 30.0, 240.0)


def _trick(start: float, name: str, turn: tuple[float, float, float] | None) -> Trick:
    return Trick(start, start + 0.5, name, 1.0, True, 250, turn)


def _info(path: Path) -> MediaInfo:
    video = VideoStream(0, "h264", 1920, 1080, Fraction(1), 60.0)
    return MediaInfo(path, "mov", 60.0, 0.0, video, None)


def test_only_measured_turns_are_labelled() -> None:
    tricks = (_trick(1, "roll", ROLL), _trick(3, "power loop", None))
    run = ComboRun(COMBO_VERSION, (Combo(tricks, 1000, "NICE", "x"),))
    assert [t.name for t in turns_of(run)] == ["roll"]


def test_guessed_names_come_first_then_one_of_each_name(tmp_path: Path) -> None:
    info = _info(tmp_path / "a.mp4")
    items = [
        (info, _trick(1, "roll", ROLL)),
        (info, _trick(2, "roll", ROLL)),
        (info, _trick(3, "back flip", FLIP)),
        (info, _trick(4, "flip", MIXED)),
    ]
    order = teaching_order(items, LearnedNames())
    # "flip" is a guess from the Tricktionary, so it comes first; then one of each name
    # (the roll, the back flip), then the second roll
    assert [t.start for _, t in order] == [4, 1, 3, 2]


def test_turns_like_answered_ones_wait(tmp_path: Path) -> None:
    info = _info(tmp_path / "a.mp4")
    covered = _trick(1, "back flip", FLIP)
    fresh = _trick(2, "back flip", (200.0, -40.0, 0.0))
    learned = LearnedNames((Example(FLIP, "back flip"),))
    order = teaching_order([(info, covered), (info, fresh)], learned)
    assert [t.start for _, t in order] == [2, 1]


def test_not_a_trick_leaves_the_score() -> None:
    tricks = (_trick(1, "roll", ROLL), _trick(1.8, "back flip", FLIP))
    run = ComboRun(COMBO_VERSION, (Combo(tricks, 1000, "NICE", "x"),))
    learned = LearnedNames((Example(ROLL, NOT_A_TRICK), Example(ROLL, NOT_A_TRICK)))
    combo = relabel(run, learned).combos[0]
    assert [t.name for t in combo.tricks] == ["back flip"]
    assert combo.points == combo.tricks[0].points


def test_the_label_screen_teaches_the_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = QApplication.instance() or QApplication([])
    monkeypatch.setattr("fpvedit.app.labelpage.MIN_WATCH_S", 0.0)
    mine = MyRatings(tmp_path / "my-ratings.jsonl")
    page = LabelPage(Tools("ffmpeg", "ffprobe", 7), mine)
    played: list[Any] = []
    monkeypatch.setattr(page._video, "play", lambda *a, **k: played.append(a))
    info = _info(tmp_path / "a.mp4")
    page.add_tricks(info, [_trick(1, "roll", ROLL), _trick(5, "roll", ROLL)])
    assert page._current is not None and played
    assert page._guess.text() == "The app says: Roll"
    page.answer("double roll")
    page.answer("double roll")
    names = tmp_path / "my-names.jsonl"
    lines = [json.loads(line) for line in names.read_text(encoding="utf-8").splitlines()]
    assert [(e["answer"], e["turn"]) for e in lines] == [("double roll", list(ROLL))] * 2
    assert load(names).name("roll", ROLL) == "double roll"
    assert page._current is None and "No tricks left" in page._progress.text()
    page.undo()
    assert page._current is not None and page._current[1].start == 5
    assert load(names).name("roll", ROLL) == "roll"  # one answer left: not enough to learn
    page.confirm()  # the app now shows "roll" for it again, and the pilot says it's right
    assert MyRatings(tmp_path / "my-ratings.jsonl").answer(info.path, 5) == "yes"
    again = LabelPage(Tools("ffmpeg", "ffprobe", 7), MyRatings(tmp_path / "my-ratings.jsonl"))
    again.add_tricks(info, [_trick(1, "roll", ROLL), _trick(5, "roll", ROLL)])
    assert again._current is None  # both answered already


def test_the_label_screen_shows_analysis_moving(tmp_path: Path) -> None:
    _ = QApplication.instance() or QApplication([])
    page = LabelPage(Tools("ffmpeg", "ffprobe", 7), MyRatings(tmp_path / "my-ratings.jsonl"))
    page.show()
    page.set_waiting(True)
    assert page._busy.isVisible() and page._busy.bar.maximum() == 0  # a moving busy bar
    page.set_waiting(True, 0.4, "Analysed 3 of 12 clips   40%")
    assert page._busy.bar.value() == 400
    assert page._busy.line.text() == "Analysed 3 of 12 clips   40%"
    assert "Finding the tricks" in page._progress.text()
    page.set_waiting(False)
    assert not page._busy.isVisible()


def test_a_video_that_is_slow_to_start_says_it_is_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QImage

    from fpvedit.app.preview import PreviewView, Segment, _Playback

    _ = QApplication.instance() or QApplication([])
    monkeypatch.setattr(_Playback, "start", lambda self: None)  # no frames come
    view = PreviewView(Tools("ffmpeg", "ffprobe", 7))
    view.play([Segment(_info(tmp_path / "a.mp4"), 0.0, 2.0)])
    view._start_loading(view._generation)
    assert view.text().startswith("Loading the video")
    view._show(view._generation, QImage(16, 9, QImage.Format.Format_RGB32), 0, 0.0)
    assert not view._loading.isActive()
    view.stop()
    view.deleteLater()
    QApplication.processEvents()


def test_a_flight_with_goggle_footage_is_labelled_from_the_goggles(tmp_path: Path) -> None:
    from fpvedit.app.window import without_camera_twins

    names = [
        "2026-12-03 flight 2 sunny 2m27 cam",
        "2026-12-03 flight 1 sunny 2m26 cam",
        "2026-12-03 flight 2 sunny 4m33 goggles",
        "2026-12-03 flight 12 sunny 1m00 cam",
        "random clip",
    ]
    paths = [tmp_path / f"{n}.mp4" for n in names]
    kept = [p.stem for p in without_camera_twins(paths)]
    assert kept == [names[1], names[2], names[3], names[4]]


def test_any_tricktionary_name_can_be_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fpvedit.app.labelpage import ALL_NAMES

    _ = QApplication.instance() or QApplication([])
    monkeypatch.setattr("fpvedit.app.labelpage.MIN_WATCH_S", 0.0)
    page = LabelPage(Tools("ffmpeg", "ffprobe", 7), MyRatings(tmp_path / "my-ratings.jsonl"))
    monkeypatch.setattr(page._video, "play", lambda *a, **k: None)
    info = _info(tmp_path / "a.mp4")
    page.add_tricks(info, [_trick(1, "flip", MIXED), _trick(5, "flip", MIXED)])
    assert "tic-toc" in ALL_NAMES and "Immelmann" in ALL_NAMES
    page._search.setText("immelmann")
    page._searched(page._search.text())
    assert page._search.text() == ""
    lines = (tmp_path / "my-names.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[-1])["answer"] == "Immelmann"
    assert page._current is not None and page._current[1].start == 5


def test_a_trick_plays_without_the_tricks_next_to_it() -> None:
    from fpvedit.app.labelpage import play_window

    before, trick, after = (
        _trick(10.0, "back flip", FLIP),
        _trick(10.7, "roll", ROLL),
        _trick(11.5, "roll", ROLL),
    )
    assert play_window(trick, [before, trick, after]) == (10.5, 11.5)
    alone = play_window(trick, [trick])
    assert alone[0] < 10.5 and alone[1] > 11.2


def test_a_too_quick_answer_says_so_and_skipped_tricks_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = QApplication.instance() or QApplication([])
    page = LabelPage(Tools("ffmpeg", "ffprobe", 7), MyRatings(tmp_path / "my-ratings.jsonl"))
    monkeypatch.setattr(page._video, "play", lambda *a, **k: None)
    info = _info(tmp_path / "a.mp4")
    page.add_tricks(info, [_trick(1, "roll", ROLL), _trick(5, "roll", FLIP)])
    first = page._current
    page.answer("double roll")  # straight away: before the trick could be watched
    assert page._current is first
    assert "too quick" in page._note.text().lower()
    assert not (tmp_path / "my-names.jsonl").exists()
    # Skipping the last trick in the queue brings the skipped ones back, not "none left".
    page.skip()
    page.skip()
    assert page._current is not None
    assert "No tricks left" not in page._progress.text()
