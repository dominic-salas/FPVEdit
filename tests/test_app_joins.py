"""Where the app's parts meet: pages that fit the screen, edits that are not lost, and
what each module does with the clips, the player and the work of the others."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from fpvedit.media import find_tools, probe
from fpvedit.pipeline import MontagePlan, PipelineConfig, plan_montage
from media_fixtures import ffmpeg_available, make_line_clips

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg/ffprobe not on PATH"),
]

LONG = "2026-12-03 flight {} sunny over the old quarry with the new motors 4m33 goggles{}"


@pytest.fixture(scope="module")
def plan(tmp_path_factory: pytest.TempPathFactory) -> MontagePlan:
    """A montage and its lines from two made-up flights with long names; the first
    recording has sound, the second has none."""
    folder = tmp_path_factory.mktemp("flights")
    named = [
        clip.rename(folder / LONG.format(number, clip.suffix))
        for number, clip in enumerate(make_line_clips(folder), start=1)
    ]
    tools = find_tools()
    made = plan_montage(tools, [probe(tools, clip) for clip in named], config=PipelineConfig())
    assert len(made.shots) >= 2 and all(clip.lines for clip in made.clips)
    return made


@pytest.fixture
def make_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., Any]]:
    """``make_window(combined=True)``: a window with settings and data of its own."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from fpvedit.app import theme
    from fpvedit.app.settings import AppSettings
    from fpvedit.app.window import FPVEDIT, OKFPV, MainWindow

    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    theme.apply(app, theme.DARK, theme.load_fonts())
    made: list[Any] = []

    def make(combined: bool = True) -> Any:
        settings = AppSettings(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
        window = MainWindow(
            find_tools(), tmp_path / "cache", settings, None, OKFPV if combined else FPVEDIT
        )
        # results are handed in by the tests, so no worker starts
        monkeypatch.setattr(window._analysis, "_submit_more", lambda: None)
        made.append(window)
        return window

    yield make
    for window in made:
        window._task = window._finding = None
        window._shots = window._montage_shots = window._line_shots = None  # nothing to ask
        window.close()
    app.processEvents()


def wait(done: Callable[[], object], seconds: float = 20) -> None:
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert done(), "timed out"


def reviewing(window: Any, plan: MontagePlan) -> Any:
    """``window`` with the plan's clips added and its montage open in Review."""
    window.add_paths([info.path for info in plan.infos])
    wait(lambda: len(window._infos) == len(plan.infos))
    window._plan_ready(plan)
    assert window._pages.currentIndex() == window.REVIEW
    return window


def save_flights(window: Any, count: int) -> None:
    """``count`` scored flights in the window's history, one of them disqualified."""
    from fpvedit.combo import COMBO_VERSION, Combo, ComboRun, Trick
    from fpvedit.scoring import SCORER_VERSION, FlightScore, Status

    base = window._history._db.execute("PRAGMA database_list").fetchone()[2]
    folder = Path(base).parent
    roll = Trick(1.0, 1.5, "roll", 1.0, True, 250)
    for number in range(count):
        flight = folder / LONG.format(number + 1, ".mp4")
        flight.write_bytes(str(number).encode())
        score = FlightScore(
            Status.SCORED, SCORER_VERSION, 60.0, "daylight", freestyle=40.0 + number, flow=50.0
        )
        window._history.record([(flight, score)])
        combo = Combo((roll, roll), 1000, "NICE!", "57FF6B")
        window._history.set_combos(flight, ComboRun(COMBO_VERSION, (combo,)))
        window._history.set_longest_line(flight, 83.0)
    with window._history._db as db:
        db.execute(
            "UPDATE flights SET disqualified = 'the footage may be sped up, or the frame "
            "rate in the file is wrong' WHERE id = ?",
            (count,),
        )


# ----- step 1: the window fits the screen -----


def test_every_page_fits_a_1080p_screen_at_150_percent(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    from PySide6.QtWidgets import QApplication

    window = make_window()
    save_flights(window, 7)
    reviewing(window, plan)
    window._review._playing_at(0, plan.shots[0].start)  # the caption names the shot
    window._open_pilot()
    info, shots = plan.infos[0], plan.shots
    window._rate.add_shots(info, list(shots))
    from fpvedit.combo import Trick

    roll = Trick(1.0, 1.5, "roll", 1.0, True, 250, (360.0, 0.0, 0.0))
    window._label.add_tricks(info, [roll])
    window._label._progress.setText("What the app learned\nand how it was tested")
    window._label._busy.set(True, 0.5, "Analysing 2 clips at a time")
    window._rate._busy.set(True, 0.5, "Analysing 2 clips at a time")
    from fpvedit.media import AudioFile

    window._review._music[:] = [AudioFile(tmp, 95.0) for tmp in [Path("Night drive.mp3")] * 6]
    window._review._refresh_music()
    names = ["clips", "work", "review", "done", "rate", "pilot", "anahd", "home", "label"]
    need = {name: window._pages.widget(i).minimumSizeHint() for i, name in enumerate(names)}
    too_big = {
        name: (size.width(), size.height())
        for name, size in need.items()
        if size.width() > 1280 or size.height() > 628
    }
    assert not too_big
    window.resize(1280, 672)
    window.show()
    for i, name in enumerate(names):
        window._pages.setCurrentIndex(i)
        QApplication.processEvents()
        assert (name, window.width(), window.height()) == (name, 1280, 672)
    # The FlowFlight page scrolls down only: nothing is cut off at its right edge.
    page = window._pilot
    assert page._scroll.widget().minimumSizeHint().width() <= page._scroll.viewport().width()


def test_the_review_caption_is_shortened_and_its_tooltip_is_whole(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    window.resize(1280, 672)
    window.show()
    review = window._review
    review._playing_at(0, plan.shots[0].start)
    wait(lambda: "…" in review._now.text(), 3)
    name = plan.infos[plan.shots[0].clip].path.name
    assert name in review._now.toolTip() and name not in review._now.text()
    assert review._now.text().startswith("Now 1 of")
    assert review._now.sizeHint().width() > review._now.width()


def test_a_file_name_is_shown_as_it_is_not_as_markup() -> None:
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.widgets import Caption

    _ = QApplication.instance() or QApplication([])
    caption = Caption()
    caption.resize(600, 20)
    caption.show_words("Now", "<b>rock & roll</b>.ts", "#ffffff")
    assert "&lt;b&gt;rock &amp; roll" in caption.text()


def test_a_window_bigger_than_the_screen_opens_at_the_screens_size() -> None:
    from PySide6.QtCore import QRect

    from fpvedit.app.window import fitted

    screen = QRect(0, 0, 1280, 672)
    assert fitted(QRect(100, 60, 1280, 820), screen) == screen
    assert fitted(QRect(200, 100, 1000, 600), screen) == QRect(200, 72, 1000, 600)
    assert fitted(QRect(20, 10, 900, 500), screen) == QRect(20, 10, 900, 500)
    second = QRect(1280, 0, 1920, 1040)
    assert fitted(QRect(1300, 20, 1280, 820), second) == QRect(1300, 20, 1280, 820)


def test_the_first_and_the_saved_size_are_fitted(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from fpvedit.app import window as module

    asked: list[tuple[int, int]] = []
    real = module.fitted

    def note(wanted: Any, screen: Any) -> Any:
        asked.append((wanted.width(), wanted.height()))
        return real(wanted, screen)

    monkeypatch.setattr(module, "fitted", note)
    first = make_window()
    assert asked == [(1280, 820)]
    first.resize(1400, 900)
    first._settings.geometry = first.saveGeometry()
    again = make_window()
    assert len(asked) == 2
    assert again.height() <= again.screen().availableGeometry().height()


# ----- step 2: edits are not lost without asking -----


class Asked:
    """Stands in for the "Keep my montage" / "Start again" box."""

    def __init__(self, keep: bool) -> None:
        self.keep = keep
        self.times = 0

    def __call__(self, _parent: object) -> bool:
        self.times += 1
        return self.keep


def _drag_first_clip_down(window: Any, _extra: Path) -> None:
    from PySide6.QtCore import QModelIndex

    model = window._clips.model()
    assert model.moveRow(QModelIndex(), 0, QModelIndex(), 2)


def _remove_first_clip(window: Any, _extra: Path) -> None:
    window._clips.item(0).setSelected(True)
    window._remove_clips()


def _drop(window: Any, extra: Path) -> None:
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(extra))])
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    window.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, data, left, none))


ACTIONS: dict[str, Callable[[Any, Path], None]] = {
    "add": lambda window, extra: window.add_paths([extra]),
    "drop": _drop,
    "reorder": _drag_first_clip_down,
    "remove": _remove_first_clip,
    "recording type": lambda window, _: window._set_clip_source(
        str(window.clip_paths()[0]), "analog"
    ),
    "find shots again": lambda window, _: window._find_shots(),
    "remove all": lambda window, _: window._clear_clips(),
    "new montage": lambda window, _: window._new_montage(),
}


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> Asked:
    answer = Asked(keep=True)
    monkeypatch.setattr("fpvedit.app.window.keep_montage", answer)
    return answer


def _kinds(window: Any, plan: MontagePlan) -> None:
    """Give every clip a finished analysis, as after Find shots."""
    from fpvedit.pipeline import ClipResult

    for index, info in enumerate(plan.infos):
        state = window._analysis.state(info.path)
        state.result = ClipResult(0, plan.clips[index], (), ())


@pytest.mark.parametrize("action", list(ACTIONS))
def test_an_edited_montage_survives_keep_my_montage(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path, asked: Asked, action: str
) -> None:
    from PySide6.QtWidgets import QApplication

    window = reviewing(make_window(), plan)
    _kinds(window, plan)
    window._shots.remove(0)
    edited, order = window._current_shots(), window.clip_paths()
    extra = tmp_path / "extra.mp4"
    extra.write_bytes(b"x")
    ACTIONS[action](window, extra)
    QApplication.processEvents()
    assert asked.times == 1
    assert window._current_shots() == edited
    assert window.clip_paths() == order
    assert not window._busy()

    asked.keep = False
    ACTIONS[action](window, extra)
    QApplication.processEvents()
    assert asked.times == 2
    assert window._current_shots() == ()


@pytest.mark.parametrize("action", list(ACTIONS))
def test_an_unedited_montage_is_never_asked_about(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path, asked: Asked, action: str
) -> None:
    from PySide6.QtWidgets import QApplication

    window = reviewing(make_window(), plan)
    _kinds(window, plan)
    window._shots.remove(0)
    window._review.undo()  # back to how it was made
    extra = tmp_path / "extra.mp4"
    extra.write_bytes(b"x")
    ACTIONS[action](window, extra)
    QApplication.processEvents()
    assert asked.times == 0


def test_what_counts_as_an_edit(
    make_window: Callable[..., Any], plan: MontagePlan, asked: Asked
) -> None:
    from fpvedit.media import AudioFile

    window = reviewing(make_window(), plan)
    assert not window._edited()
    window._review._music.append(AudioFile(Path("a.mp3"), 30.0))
    assert window._edited()  # added music
    window._rendered((Path("out.mp4"), 10.0, 1.0, "the CPU"))
    assert not window._edited()  # exported as it is
    window._show_page(window.REVIEW)
    window._choose_mode(True)
    window._shots.remove(0)
    window._choose_mode(False)
    assert window._edited()  # an edit in the tab that is not on screen
    window._rendered((Path("out.mp4"), 10.0, 1.0, "the CPU"))
    assert window._edited()  # the lines were not in that export


def test_the_last_shot_removed_comes_back_with_undo(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    count = len(plan.shots)
    for _ in range(count):
        window._review._selected = 0
        window._review.remove_selected()
    assert window._current_shots() == ()
    assert window._pages.currentIndex() == window.REVIEW
    window._go_to_step(0)
    window._go_to_step(2)  # the Review step still leads back
    assert window._pages.currentIndex() == window.REVIEW
    window._undo()
    assert len(window._current_shots()) == 1


class RunningAnaHD:
    """Stands in for the AnaHD page while AnaHD is open."""

    def __init__(self, page: Any) -> None:
        self.running = True
        self.asked_to_close = 0
        page._session.deleteLater()
        page._session = self

    def request_close(self) -> None:
        self.asked_to_close += 1


def _closes(window: Any) -> bool:
    from PySide6.QtGui import QCloseEvent

    event = QCloseEvent()
    window.closeEvent(event)
    return event.isAccepted()


def test_closing_while_shots_are_found_asks(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    questions: list[str] = []

    def no(_parent: object, _title: str, text: str, *_: object) -> QMessageBox.StandardButton:
        questions.append(text)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", no)
    window = make_window()
    window._finding = (0.0, 0.0)
    assert not _closes(window)
    assert questions == ["okFPV is still working. Stop and quit?"]


def test_a_cancelled_close_is_forgotten(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    window = make_window()
    anahd = RunningAnaHD(window._anahd)
    closed: list[bool] = []
    monkeypatch.setattr(window, "close", lambda: closed.append(True))
    assert not _closes(window) and anahd.asked_to_close == 1
    # The pilot cancels in AnaHD and goes on working in okFPV.
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    press = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(5, 5), left, left, none)
    QApplication.sendEvent(window, press)
    window._anahd_stopped()
    assert closed == []
    # Without a cancel, okFPV closes once AnaHD has.
    assert not _closes(window)
    anahd.running = False
    window._anahd_stopped()
    assert closed == [True]
    monkeypatch.undo()


# ----- step 3: what the montage will sound like -----


def _exported_fit(window: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """The line about music in the export window, which is cancelled."""
    fits: list[str] = []

    class Cancelled:
        choice = None

        def __init__(self, _path: Path, _settings: object, fit: str, *_: object, **__: object):
            fits.append(fit)

        def exec(self) -> int:
            return 0

    monkeypatch.setattr("fpvedit.app.window.ExportDialog", Cancelled)
    window._start_render()
    return fits[0]


def test_without_music_the_recordings_are_heard_or_nothing(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dataclasses

    from fpvedit.media import AudioFile, AudioStream

    window = make_window()
    window._settings.output_folder = tmp_path / "out"
    heard = (
        "No music. The exported video keeps the recordings' own sound; "
        "the preview in Review has none."
    )
    silent = "No music. The montage is silent."
    track = AudioStream(1, "aac", 48000, 2)
    for audio, said in ((track, heard), (None, silent)):
        infos = tuple(dataclasses.replace(info, audio=audio) for info in plan.infos)
        clips = tuple(dataclasses.replace(c, info=infos[c.index]) for c in plan.clips)
        window._plan_ready(dataclasses.replace(plan, infos=infos, clips=clips))
        assert window._review._music_fit.text() == said
        assert _exported_fit(window, monkeypatch) == said
    window._review._music.append(AudioFile(Path("a.mp3"), 1.0))
    window._review.refresh()
    assert window._review._music_fit.text().startswith("Music ends at 0:01.0; the last ")
    assert _exported_fit(window, monkeypatch) == window._review._music_fit.text().split(" (")[0]


# ----- step 4: the player and the messages follow the page -----


def _matches_player(review: Any) -> bool:
    playing = review._video.playing
    return bool(playing == ("Pause" in review._play.text()) and (playing or not review._now.text()))


def test_changing_the_tab_plays_the_other_montage(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    review = window._review
    wait(lambda: review._now.text())
    for lines in (True, False):
        window._choose_mode(lines)
        assert review._video.playing and _matches_player(review)
        wait(
            lambda: review._now.text().startswith("Now&nbsp;1") or "Now 1 of" in review._now.text()
        )
        assert review._selected is None and "Now 1 of" in review._now.toolTip()


def test_a_tab_with_nothing_in_it_says_play(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    import dataclasses

    window = make_window()
    without = dataclasses.replace(
        plan, clips=tuple(dataclasses.replace(clip, lines=()) for clip in plan.clips)
    )
    window._plan_ready(without)
    window._choose_mode(True)
    assert window._current_shots() == ()
    assert not window._review._video.playing and "Play" in window._review._play.text()
    assert window._review._now.text() == ""
    window._choose_mode(False)
    assert window._review._video.playing
    assert window._review._message.text() == ""  # it was about the other tab


def test_a_message_is_seen_with_a_shot_open(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    window.show()
    review = window._review
    review._picked(0, 0.1)
    review._say("Could not save your rating: the disk is full")
    assert review._side.currentIndex() == 1
    assert review._message.isVisible()
    review._say("")
    assert not review._message.isVisible()


def test_removing_the_last_shot_stops_the_player(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    for _ in plan.shots:
        window._review._selected = 0
        window._review.remove_selected()
    assert not window._review._video.playing and _matches_player(window._review)


# ----- step 5: flights added on the FlowFlight page -----


def _analysed(window: Any, plan: MontagePlan, *numbers: int) -> None:
    """The background analysis of these clips ends now."""
    from fpvedit.pipeline import ClipResult

    for number in numbers:
        state = window._analysis.state(plan.infos[number].path)
        state.result = ClipResult(0, plan.clips[number], (), ())
        window._analysis.changed.emit()


def _picks(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
    from PySide6.QtWidgets import QFileDialog

    names = [str(path) for path in paths]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: (names, ""))


def test_flights_added_in_flowflight_are_scored_there(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = make_window()
    window._open_pilot()
    pilot = window._pilot
    assert pilot._add.property("primary")
    _picks(monkeypatch, *(info.path for info in plan.infos))
    pilot._add.click()
    assert window._pages.currentIndex() == window.PILOT
    assert window.clip_paths() == [info.path for info in plan.infos]  # FPVEdit has them too
    assert pilot._status.text() == "Reading 1 of 2"
    wait(lambda: len(window._infos) == 2)

    _analysed(window, plan, 1)
    assert pilot._status.text() == "Reading 2 of 2"
    assert [f.name for f in window._history.flights()] == [plan.infos[1].path.name]
    _analysed(window, plan, 0)
    flights = window._history.flights()
    assert [f.name for f in flights] == [info.path.name for info in plan.infos]  # by name
    assert len({f.batch for f in flights}) == 1 and all(f.combos for f in flights)
    assert pilot._list.count() == 2 and pilot._status.text() == ""
    assert not pilot._add.property("primary")

    window._plan_ready(plan)  # Find shots afterwards
    assert len(window._history.flights()) == 2
    window._open_pilot()
    _picks(monkeypatch, plan.infos[0].path)
    pilot._add.click()
    assert pilot._status.text() == "Already scored."


def test_flights_dropped_on_flowflight_stay_there(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = make_window()
    window._open_pilot()
    _drop(window, plan.infos[0].path)
    assert window._pages.currentIndex() == window.PILOT
    assert window._pilot._status.text() == "Reading 1 of 1"


def test_flowflight_names_a_file_it_could_not_read(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path
) -> None:
    window = make_window()
    window._open_pilot()
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"x")
    window._add_flights([broken, plan.infos[0].path])
    wait(lambda: window._unreadable and window._infos)
    _analysed(window, plan, 0)
    assert window._pilot._status.text() == "Could not read broken.mp4."
    window._add_flights([tmp_path / "missing"])
    assert window._pilot._status.text() == "No recordings (.ts or .mp4) there."


def test_adding_flights_keeps_an_edited_montage(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path, asked: Asked
) -> None:
    window = reviewing(make_window(), plan)
    window._shots.remove(0)
    edited = window._current_shots()
    window._open_pilot()
    extra = tmp_path / "extra.mp4"
    extra.write_bytes(b"x")
    window._add_flights([extra])
    assert asked.times == 1 and window._current_shots() == edited
    assert window._pages.currentIndex() == window.PILOT
    assert window._pilot._status.text() == ""


def test_with_scoring_off_flowflight_offers_to_turn_it_on(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = make_window()
    window._settings.score_flights = False
    window._open_pilot()
    pilot = window._pilot
    assert "turned off" in pilot._status.text() and not pilot._turn_on.isHidden()
    window._add_flights([plan.infos[0].path])
    wait(lambda: window._infos)
    _analysed(window, plan, 0)
    assert window._history.flights() == []
    pilot._turn_on.click()
    assert window._settings.score_flights and pilot._turn_on.isHidden()
    assert len(window._history.flights()) == 1


def test_the_tricks_follow_the_filter_and_new_flights(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = make_window()
    save_flights(window, 2)
    window._open_pilot()
    pilot = window._pilot
    shown: list[int] = []
    monkeypatch.setattr(pilot._tricks, "show_flights", lambda flights: shown.append(len(flights)))
    pilot._toggle_tricks()
    pilot._filter.setCurrentIndex(2)  # both were flown in daylight
    pilot._filter.setCurrentIndex(0)
    window._add_flights([plan.infos[0].path])
    wait(lambda: window._infos)
    _analysed(window, plan, 0)
    assert shown == [2, 0, 2, 3]


def test_a_new_flight_leaves_the_open_card_alone(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = make_window()
    save_flights(window, 3)
    window._open_pilot()
    pilot = window._pilot
    pilot._list.setCurrentRow(2)
    looking_at = pilot._current.name
    window._add_flights([plan.infos[0].path])
    wait(lambda: window._infos)
    _analysed(window, plan, 0)
    assert pilot._list.count() == 4 and pilot._current.name == looking_at


# ----- step 6: the videos FlowFlight makes -----


def _tallest_gap(picture: Any) -> int:
    """The most rows in a row that are all background, with something above and below."""
    image = picture.toImage()
    blank = [
        all(image.pixel(x, y) == image.pixel(0, y) for x in range(0, image.width(), 3))
        for y in range(image.height())
    ]
    rows = "".join("." if row else "#" for row in blank).strip(".")
    return max(len(run) for run in rows.split("#"))


def test_the_flight_card_has_its_buttons_above_the_breakdown(
    make_window: Callable[..., Any], tmp_path: Path
) -> None:
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication

    window = make_window()
    save_flights(window, 1)  # disqualified
    window._open_pilot()
    window._pilot._toggle_anyway()  # counted all the same: every button is there
    window.show()
    QApplication.processEvents()
    pilot = window._pilot
    buttons = (pilot._replay, pilot._clip, pilot._share, pilot._anyway)
    assert all(button.isVisible() for button in buttons)
    first_bar = pilot._bars["difficulty"]
    assert all(pilot._reason.y() < button.y() < first_bar.y() for button in buttons)

    card = tmp_path / "card.png"
    assert pilot.save_card(card)
    assert _tallest_gap(QPixmap(str(card))) < 25  # no hole where the buttons were
    assert all(button.isVisible() for button in buttons)


@pytest.mark.parametrize("clip", [False, True])
def test_a_finished_replay_lands_on_done(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clip: bool,
) -> None:
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QFileDialog

    window = reviewing(make_window(), plan)
    window._rendered((Path("montage.mp4"), 10.0, 1.0, "the CPU"))
    montage = window._done_text.text()
    save_flights(window, 1)
    window._open_pilot()
    final = tmp_path / "video.mp4"
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(final), ""))
    monkeypatch.setattr("fpvedit.app.window.encoders", lambda *_: ("x",))
    monkeypatch.setattr("fpvedit.app.window.with_fallback", lambda choices, make: make(choices[0]))
    for name in ("render_replay", "render_score_clip"):
        monkeypatch.setattr(f"fpvedit.app.window.{name}", lambda *_, **__: None)
    (window._pilot._clip if clip else window._pilot._replay).click()
    wait(lambda: window._pages.currentIndex() == window.DONE)
    assert opened == []  # nothing opens by itself
    assert ("score clip" if clip else "replay") in window._done_text.text()
    assert str(final) in window._done_path.text()
    window._open_output()
    assert [Path(name) for name in opened] == [final]
    assert window._done_back.text().endswith("Back to FlowFlight")
    assert window._new_montage_button.isHidden()
    assert window._modes[window.PILOT].property("state") == "on"
    window._go_back()
    assert window._pages.currentIndex() == window.PILOT
    window._go_forward()
    assert window._pages.currentIndex() == window.DONE
    window._done_back.click()
    assert window._pages.currentIndex() == window.PILOT

    window._open_edit()  # the montage's own Done page is still there
    window._go_to_step(3)
    assert window._done_text.text() == montage and not window._new_montage_button.isHidden()
    window._done_back.click()
    assert window._pages.currentIndex() == window.REVIEW


# ----- step 7: what cannot be used while the app works says why -----


def _unavailable(window: Any) -> dict[str, tuple[bool, str]]:
    """Every control that cannot run while the app works: enabled, and its tooltip."""
    controls = {"home": window._home_button, "menu pilot": window._pilot_button}
    controls |= {f"tab {page}": tab for page, tab in window._modes.items()}
    controls |= {action.text(): action for action in window._idle_actions}
    return {name: (item.isEnabled(), item.toolTip()) for name, item in controls.items()}


def _start_finding(window: Any) -> None:
    window._find_shots()


def _start_export(window: Any) -> None:
    from threading import Event

    stop = Event()
    window._test_stop = stop

    def work(_progress: object) -> object:
        stop.wait(20)
        if window._test_error:
            raise window._test_error
        return Path("out.mp4"), 10.0, 1.0, "the CPU"

    window._run(work, window._rendered, window.REVIEW, "Exporting")


@pytest.mark.parametrize("ending", ["finish", "cancel", "failure"])
@pytest.mark.parametrize("job", ["finding", "exporting"])
def test_controls_are_off_with_a_reason_while_working(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    monkeypatch: pytest.MonkeyPatch,
    job: str,
    ending: str,
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from fpvedit.errors import CancelledError, FPVEditError

    monkeypatch.setattr(QMessageBox, "warning", lambda *_: None)
    window = reviewing(make_window(), plan)
    before = _unavailable(window)
    assert all(enabled for enabled, _ in before.values())
    names = {"Add clips…", "Add a folder of clips…", "Remove all clips", "Rate shots…"}
    assert names | {"Label tricks…"} <= before.keys()

    window._test_error = {
        "finish": None,
        "cancel": CancelledError("Cancelled."),
        "failure": FPVEditError("the disk is full"),
    }[ending]
    (_start_finding if job == "finding" else _start_export)(window)
    what = "finding shots" if job == "finding" else "the export"
    assert set(_unavailable(window).values()) == {(False, f"Finish or cancel {what} first")}

    if job == "exporting":
        window._test_stop.set()
        wait(lambda: not window._busy())
    elif ending == "cancel":
        window._cancel_task()
    else:
        for number, info in enumerate(plan.infos):
            state = window._analysis.state(info.path)
            if ending == "failure":
                state.error = "it broke"
            else:
                from fpvedit.pipeline import ClipResult

                state.result = ClipResult(number, plan.clips[number], (), ())
        window._analysis_changed()
    assert not window._busy()
    assert _unavailable(window) == before


def test_a_drop_or_shortcut_while_working_says_why(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path
) -> None:
    from PySide6.QtCore import QMimeData, QPoint, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    window = reviewing(make_window(), plan)
    window._find_shots()
    window.show()
    window.activateWindow()
    QApplication.processEvents()
    assert window._work_hint.text() == ""
    QTest.keyClick(window, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
    assert window._work_hint.text() == "Finish or cancel finding shots first"
    window._cancel_task()
    window._find_shots()
    assert window._work_hint.text() == ""
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(tmp_path))])
    copy, left = Qt.DropAction.CopyAction, Qt.MouseButton.LeftButton
    event = QDragEnterEvent(QPoint(5, 5), copy, data, left, Qt.KeyboardModifier.NoModifier)
    window.dragEnterEvent(event)
    assert window._work_hint.text() == "Finish or cancel finding shots first"


# ----- step 8: Back and Forward, and one way into Rate shots and Label tricks -----


class Folder:
    """Stands in for the folder picker."""

    def __init__(self, name: Path | str) -> None:
        self.name = str(name)
        self.times = 0

    def __call__(self, *_: object) -> str:
        self.times += 1
        return self.name


@pytest.fixture
def pick_folder(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path | str], Folder]:
    from PySide6.QtWidgets import QFileDialog

    def pick(name: Path | str) -> Folder:
        folder = Folder(name)
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", folder)
        return folder

    return pick


def test_back_and_forward_reach_label_tricks(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = make_window()
    window.add_paths([info.path for info in plan.infos])
    window.open_labeling()
    window._go_back()
    assert window._pages.currentIndex() == window.CLIPS
    window._go_forward()
    assert window._pages.currentIndex() == window.LABEL


@pytest.mark.parametrize("way", ["menu", "shortcut"])
def test_rate_shots_without_clips_asks_for_a_folder(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    pick_folder: Callable[[Path | str], Folder],
    way: str,
) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    asked_for = pick_folder(plan.infos[0].path.parent)
    window = make_window()
    window._show_page(window.CLIPS)
    if way == "menu":
        window._rate_action.trigger()
    else:
        window.show()
        window.activateWindow()
        QApplication.processEvents()
        QTest.keyClick(window, Qt.Key.Key_R, Qt.KeyboardModifier.ControlModifier)
    assert asked_for.times == 1
    assert window._pages.currentIndex() == window.RATE
    assert len(window.clip_paths()) == len(plan.infos)


def test_label_tricks_says_what_it_added(
    make_window: Callable[..., Any], plan: MontagePlan, pick_folder: Callable[[Path | str], Folder]
) -> None:
    folder = plan.infos[0].path.parent
    window = make_window()
    window._settings.clip_folder = folder
    window.open_labeling()
    said = f"Added the 2 newest recordings in {folder.name}."
    assert window._label._added.text() == said
    window._show_page(window.CLIPS)
    window.open_labeling()  # nothing added this time
    assert window._label._added.text() == ""

    other = make_window()
    other._settings.clip_folder = folder / "gone"
    pick_folder(folder)
    other.open_labeling()
    assert other._label._added.text() == f"Added 2 recordings from {folder.name}."


@pytest.mark.parametrize("action", ["rate", "label", "add"])
def test_a_folder_without_recordings_says_so_and_asks_once(
    make_window: Callable[..., Any],
    tmp_path: Path,
    pick_folder: Callable[[Path | str], Folder],
    action: str,
) -> None:
    empty = tmp_path / "holiday"
    empty.mkdir()
    asked_for = pick_folder(empty)
    window = make_window()
    window.show()
    window._show_page(window.CLIPS)
    slots = {"rate": window._open_rating, "label": window.open_labeling}
    slots.get(action, window._choose_folder)()
    assert asked_for.times == 1
    assert window._pages.currentIndex() == window.CLIPS
    assert window._empty_message.isVisible()
    assert window._empty_message.text() == "No recordings (.ts or .mp4) in holiday."


# ----- step 9: names and the menu -----


def _texts(widget: Any) -> str:
    from PySide6.QtWidgets import QAbstractButton, QLabel

    found = [widget.windowTitle()]
    found += [label.text() for label in widget.findChildren(QLabel)]
    found += [button.text() for button in widget.findChildren(QAbstractButton)]
    return "\n".join(found)


def _menu(menu: Any) -> list[str]:
    names = []
    for action in menu.actions():
        names.append(action.text())
        if action.menu() is not None:
            names += _menu(action.menu())
    return [name for name in names if name]


@pytest.mark.parametrize("combined", [True, False])
def test_each_app_uses_its_own_name(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, combined: bool
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from fpvedit.app.dialogs import SettingsDialog, ask_for_ffmpeg

    name, other = ("okFPV", "FPVEdit") if combined else ("FPVEdit", "okFPV")
    window = make_window(combined)
    about: list[str] = []
    monkeypatch.setattr(QMessageBox, "about", lambda _, title, text: about.extend((title, text)))
    window._about()
    assert about[0] == f"About {name}" and f"<h3>{name} " in about[1]
    assert other not in "\n".join(about)

    menu = _menu(window._menu_button.menu())
    assert f"About {name}" in menu and other not in "\n".join(menu)
    assert {"Open the data folder", "Open the log folder", "Teach the app"} <= set(menu)
    assert menu.index("Teach the app") + 1 == menu.index("Rate shots…")
    assert "Label tricks…" in menu
    assert ("FlowFlight: my scores" in menu) != combined  # okFPV has a tab for it

    settings = _texts(SettingsDialog(window._settings, None, window))
    assert "FlowFlight" in settings
    assert "Pilot" not in "\n".join([settings, *menu, window._pilot_button.text()])

    said: list[str] = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: said.append(box.text()))
    assert ask_for_ffmpeg(None, name) is None
    assert said == [f"{name} needs FFmpeg to read and write video, and could not find it."]
    assert window._review.app_name == name


def test_home_says_which_score_is_which(make_window: Callable[..., Any]) -> None:
    window = make_window()
    save_flights(window, 1)
    window._history.count_anyway(1, True)
    window._open_home()
    assert "Freestyle 40, Flow 50" in _texts(window._home)


@pytest.mark.parametrize("width", [1280, 1100, 1900])
def test_the_tabs_have_names_when_there_is_room(
    make_window: Callable[..., Any], width: int
) -> None:
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication

    window = make_window()
    window._show_page(window.CLIPS)
    window.resize(width, 700)
    window.show()
    QApplication.processEvents()
    tabs = list(window._modes.values())
    assert [tab.shows_name for tab in tabs] == [width >= 1280] * 3
    ends = [tab.mapTo(window, QPoint(tab.width(), 0)).x() for tab in tabs]
    first_step = window._steps.mapTo(window, QPoint(0, 0)).x()
    assert ends == sorted(ends) and first_step - ends[-1] >= 16
    if width >= 1280:
        for tab in tabs:
            text = tab.fontMetrics().horizontalAdvance(tab.module.label)
            assert tab.width() >= text + 22 + 8 + 2 * 12


def test_the_shot_panel_is_no_wider_than_its_place(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    from PySide6.QtWidgets import QApplication, QScrollArea

    window = reviewing(make_window(), plan)
    window._show_page(window.REVIEW)
    window.show()
    review = window._review
    review._picked(0, 0.1)
    review._name_row.show()
    review._name_question.setText("Teach the app: right name? (inverted yaw spin)")
    QApplication.processEvents()
    area = review._side.currentWidget().findChild(QScrollArea)
    assert area is not None
    inside = area.widget()
    assert inside is not None
    assert inside.minimumSizeHint().width() <= area.viewport().width()


def test_the_shot_panels_buttons_are_in_sight_on_a_small_screen(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    from PySide6.QtWidgets import QApplication

    window = reviewing(make_window(), plan)
    window._show_page(window.REVIEW)
    window.resize(1280, 672)  # a 1080p screen at 150%
    window.show()
    review = window._review
    review._picked(0, 0.1)
    review._name_row.show()
    QApplication.processEvents()
    for step in (review._previous, review._next, review._swap_button):
        assert step.visibleRegion().boundingRect() == step.rect()


# ----- step 10: plain messages -----


@pytest.mark.parametrize(
    ("note", "said"),
    [
        (
            "a b.mp4: a b.mp4 is not a readable video file. ffprobe a b.mp4 failed "
            "(exit code 1):\n[mov] moov atom not found\nD:\\clips\\a b.mp4: Invalid data",
            "a b.mp4: it cannot be read as a video.",
        ),
        ("a.ts: could not be analysed (ffmpeg a.ts failed (exit code 8):\nx)", "a.ts: "),
        ("a.ts has a variable frame rate and was left out; convert it first", "a.ts: "),
        ("a.ts: nothing usable (no frames to analyse)", "a.ts: "),
        ("the gravity model is not installed (uv sync --extra ml), so trick names come", ""),
        ("the image model is not installed (uv sync --extra ml), so the ratings do", ""),
        ("the image model could not run: C:\\Users\\me\\x.pt is missing", ""),
        ("the tricks' turns could not be measured: ffmpeg a failed (exit code 1):\nx", ""),
        ("rendering failed (exit code 1):\nC:\\x\\y.mp4: No space left on device", ""),
        (
            "a.ts: decoder reported problems (damaged or truncated recording?): [h264 @ 0x1] "
            "error while decoding MB 3 4",
            "a.ts: parts of it are damaged",
        ),
        ("a.ts: C:\\x\\y.bin failed (exit code 3)", "a.ts: something did not work"),
        ("ffmpeg C:\\x\\a.mp4 failed (exit code 3)", "Something did not work"),
    ],
)
def test_a_reason_is_one_plain_sentence(note: str, said: str) -> None:
    from fpvedit.app.plain import plain

    text = plain(note)
    assert text.startswith(said) and text.endswith(".")
    assert "\n" not in text and ". " not in text.removeprefix(said)
    for technical in ("exit code", "uv sync", "ffmpeg", "ffprobe", ":\\", "model"):
        assert technical not in text


def test_a_plain_note_stays_as_it_is() -> None:
    from fpvedit.app.plain import plain

    note = "a.ts is shown from b.mp4, filmed on the same flight (+0.40 s)"
    assert plain(note) == note


def test_an_unreadable_recording_is_explained_plainly_and_logged(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from fpvedit.app.cliplist import REASON
    from fpvedit.pipeline import ClipResult

    caplog.set_level("INFO", logger="fpvedit")
    monkeypatch.setattr("fpvedit.scenery.available", lambda: False)
    monkeypatch.setattr("fpvedit.attitude.available", lambda: False)
    bad = tmp_path / "Copy of 0021.mp4"
    bad.write_bytes(b"not a video")
    window = make_window()
    window.add_paths([*(info.path for info in plan.infos), bad])
    wait(lambda: window._unreadable and len(window._infos) == len(plan.infos))
    _analysed(window, plan, *range(len(plan.infos)))
    state = window._analysis.state(plan.infos[0].path)
    found = tuple(shot for shot in plan.candidates if shot.clip == 0)
    state.result = ClipResult(0, plan.clips[0], found, ())
    window._find_shots()
    wait(lambda: window._plan is not None and not window._busy())

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: shown.append(args[2]))
    window._show_notes()
    assert "Copy of 0021.mp4: it cannot be read as a video." in shown[0]
    card = window._clip_items(bad)[0]
    assert card.data(REASON) == "It cannot be read as a video"
    for text in (shown[0], card.data(REASON), card.toolTip().replace(str(bad), "")):
        for technical in ("exit code", "uv sync", "ffprobe", str(tmp_path)):
            assert technical not in text
    assert "exit code" in caplog.text and "uv sync" in caplog.text


def test_a_clip_with_nothing_usable_says_why_on_its_card(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    from fpvedit.app.cliplist import REASON
    from fpvedit.pipeline import ClipResult

    window = make_window()
    info = plan.infos[0]
    window.add_paths([info.path])
    wait(lambda: window._infos)
    _analysed(window, plan, 0)
    state = window._analysis.state(info.path)
    state.result = ClipResult(0, None, (), (f"{info.path.name}: nothing usable (x y)",))
    window._analysis_changed()
    assert window._clip_items(info.path)[0].data(REASON) == "No flying worth keeping was found"


def test_a_failed_export_is_explained_plainly(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    make_window()._failed("rendering failed (exit code 1):\nC:\\x\\y.mp4: No space left")
    assert "exit code" not in shown[0] and "Open the log folder" in shown[0]


def test_the_recording_type_on_a_card_can_be_clicked(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QListWidgetItem

    from fpvedit.app.cliplist import DETAILS, FOUND, PATH, SOURCE, ClipList

    make_window()  # the app and its theme
    opened: list[str] = []
    monkeypatch.setattr(
        ClipList, "_choose_source", lambda _self, item, _at: opened.append(item.data(PATH))
    )
    clips = ClipList()
    clips.resize(900, 300)
    item = QListWidgetItem()
    for role, value in ((PATH, "a.mp4"), (DETAILS, "2:46   60 fps"), (SOURCE, "Analog")):
        item.setData(role, value)
    clips.addItem(item)
    clips.show()
    place = clips.source_rect(item)
    assert place.isNull()  # not analysed yet: nothing to choose
    item.setData(FOUND, "Analog")
    place = clips.source_rect(item)
    left = Qt.MouseButton.LeftButton
    QTest.mouseClick(clips.viewport(), left, pos=place.center())
    assert opened == ["a.mp4"]
    QTest.mouseClick(clips.viewport(), left, pos=place.topLeft() - QPoint(40, 0))
    assert opened == ["a.mp4"]


def test_clear_my_ratings_is_off_when_there_are_none(
    make_window: Callable[..., Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from fpvedit.app.dialogs import SettingsDialog

    window = make_window()
    ratings = window._review.ratings
    ratings.clear()
    assert not SettingsDialog(window._settings, None, window, ratings)._forget.isEnabled()

    class Some:
        count, edit_count = 3, 0

        def clear(self) -> None:
            self.count = 0

    dialog = SettingsDialog(window._settings, None, window, Some())  # type: ignore[arg-type]
    assert dialog._forget.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *_, **__: QMessageBox.StandardButton.Yes)
    dialog._forget.click()
    assert not dialog._forget.isEnabled()


# ----- found when the whole change was reviewed -----


def test_adding_flights_does_not_leave_an_empty_review_behind(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path
) -> None:
    window = reviewing(make_window(), plan)
    extra = tmp_path / "extra.mp4"
    extra.write_bytes(b"x")
    window._open_pilot()
    window._add_flights([extra])
    assert window._pages.currentIndex() == window.PILOT
    window._open_edit()
    assert window._pages.currentIndex() == window.CLIPS


def test_done_leads_back_to_the_clips_when_the_montage_is_gone(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path
) -> None:
    window = reviewing(make_window(), plan)
    window._rendered((tmp_path / "out.mp4", 10.0, 1.0, "the CPU"))
    assert "Back to review" in window._done_back.text()
    extra = tmp_path / "extra.mp4"
    extra.write_bytes(b"x")
    window.add_paths([extra])
    window._go_to_step(3)
    assert window._pages.currentIndex() == window.DONE
    assert "Back to clips" in window._done_back.text()
    window._done_back.click()
    assert window._pages.currentIndex() == window.CLIPS


@pytest.mark.parametrize("error", [OSError("gone"), "sqlite"])
def test_flowflight_names_a_flight_whose_score_was_not_saved(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    monkeypatch: pytest.MonkeyPatch,
    error: OSError | str,
) -> None:
    import sqlite3

    window = make_window()
    window._open_pilot()
    window._add_flights([info.path for info in plan.infos])
    wait(lambda: len(window._infos) == 2)
    _analysed(window, plan, 0)
    raised = sqlite3.OperationalError("locked") if isinstance(error, str) else error

    def fail(*_: object, **__: object) -> int:
        raise raised

    monkeypatch.setattr(window._history, "record", fail)
    _analysed(window, plan, 1)
    text = window._pilot._status.text()
    assert text.startswith(f"Could not save the score of {plan.infos[1].path.name}.")
    assert "Already scored" not in text


def test_a_trick_example_plays_only_while_it_is_seen(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QApplication

    from fpvedit.media import MediaInfo

    window = make_window()
    save_flights(window, 2)
    info: MediaInfo = plan.infos[0]
    tricks = window._pilot._tricks
    monkeypatch.setattr(tricks, "_info", lambda _flight: info)
    played: list[bool] = []
    monkeypatch.setattr(tricks._player, "play", lambda *_, **__: played.append(True))
    window.show()
    window._open_pilot()
    window._pilot._toggle_tricks()
    row = next(i for i, (_, seen) in enumerate(tricks._rows) if seen is not None)
    tricks._list.setCurrentRow(row)
    QApplication.processEvents()
    assert played
    window._show_page(window.CLIPS)
    played.clear()
    window._pilot.refresh()  # a flight was scored meanwhile
    assert not played
    window._show_page(window.PILOT)
    assert played


def test_dragging_two_clips_asks_once(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path, asked: Asked
) -> None:
    from PySide6.QtCore import QModelIndex
    from PySide6.QtWidgets import QApplication

    window = make_window()
    extra = tmp_path / "extra.mp4"
    extra.write_bytes(b"x")
    window.add_paths([extra])
    reviewing(window, plan)
    window._shots.remove(0)
    order = window.clip_paths()

    def drag_two() -> None:  # Qt moves the rows one by one
        model = window._clips.model()
        assert model.moveRow(QModelIndex(), 0, QModelIndex(), 3)
        assert model.moveRow(QModelIndex(), 0, QModelIndex(), 3)
        for _ in range(3):
            QApplication.processEvents()

    drag_two()
    assert asked.times == 1 and window.clip_paths() == order
    asked.keep = False
    drag_two()
    assert asked.times == 2 and window._current_shots() == ()


@pytest.mark.parametrize(
    ("words", "said"),
    [
        ("No space left on device", "disk is full"),
        ("Permission denied", "Access to a file was refused"),
    ],
)
def test_a_failed_export_says_what_the_pilot_can_fix(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch, words: str, said: str
) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[2]))
    make_window()._failed(f"rendering failed (exit code 1):\nC:\\x\\y.mp4: {words}")
    assert said in shown[0] and "exit code" not in shown[0] and ":\\" not in shown[0]


def test_a_flight_added_again_from_its_new_place_updates_its_card(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = make_window()
    window._open_pilot()
    window._add_flights([plan.infos[0].path])
    wait(lambda: window._infos)
    _analysed(window, plan, 0)
    refreshed: list[bool] = []
    monkeypatch.setattr(window._pilot, "refresh", lambda: refreshed.append(True))
    window._add_flights([plan.infos[0].path])
    assert window._pilot._status.text() == "Already scored." and refreshed


def test_a_flight_read_the_second_time_is_no_longer_called_unreadable() -> None:
    from fpvedit.app.model import FlightImport

    a, b = Path("a.ts"), Path("b.ts")
    flights = FlightImport(1)
    flights.add([a, b])
    flights.waiting.remove(a)
    flights.unreadable.append(a.name)
    flights.add([a])
    assert "Could not read" not in flights.text()


def test_label_tricks_names_the_folder_it_searched(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path
) -> None:
    import shutil

    flights = tmp_path / "All flights"
    for number, day in enumerate(("2026-11-29", "2026-12-03")):
        folder = flights / f"{day} imported"
        folder.mkdir(parents=True)
        shutil.copy(plan.infos[number].path, folder)
    window = make_window()
    window._settings.clip_folder = folder
    window.open_labeling()
    assert window._label._added.text() == "Added the 2 newest recordings in All flights."


def test_the_last_line_removed_says_how_to_bring_it_back(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    window._choose_mode(True)
    review = window._review
    for _ in range(len(window._current_shots())):
        review._selected = 0
        review.remove_selected()
    assert review._message.text() == "Line removed. Ctrl+Z brings it back."


def test_a_wrong_drop_on_review_stays_there_and_says_so(
    make_window: Callable[..., Any], plan: MontagePlan, tmp_path: Path
) -> None:
    window = reviewing(make_window(), plan)
    song = tmp_path / "song.mp3"
    song.write_bytes(b"x")
    _drop(window, song)
    assert window._pages.currentIndex() == window.REVIEW
    assert "No recordings" in window._review._message.text()


def test_an_empty_montage_is_not_called_silent() -> None:
    from fpvedit.app.review import describe_music

    assert describe_music([], 0.0, False) == "No music."


def test_a_varying_frame_rate_says_what_to_do() -> None:
    from fpvedit.app.plain import plain

    note = "a.ts has a variable frame rate and was left out; convert it first"
    assert "convert it to a constant frame rate" in plain(note)


def test_closing_as_the_work_ends_still_closes_everything(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    class Ending:
        """Work that has ended by the time the window has handled its events."""

        waited = False

        def cancel(self) -> None:
            QTimer.singleShot(0, window._task_finished)

        def wait(self) -> None:
            self.waited = True

        def deleteLater(self) -> None:
            pass

    yes = QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", lambda *_: yes)
    window = make_window()
    window._task = task = Ending()
    assert _closes(window)
    assert task.waited


@pytest.mark.parametrize("chooser", ["add", "finder"])
def test_cancel_closes_the_chooser_of_an_empty_montage(
    make_window: Callable[..., Any], plan: MontagePlan, chooser: str
) -> None:
    window = reviewing(make_window(), plan)
    review = window._review
    for _ in range(len(plan.shots)):
        review._selected = 0
        review.remove_selected()
    before = review._side.currentIndex()
    if chooser == "add":
        review._open_chooser("add")
    else:
        review._open_finder()
    assert review._side.currentIndex() != before
    review._close_chooser()
    assert review._side.currentIndex() == before
    assert not review._video.playing


def test_forward_is_forgotten_once_the_clips_change(
    make_window: Callable[..., Any],
    plan: MontagePlan,
    pick_folder: Callable[[Path | str], Folder],
) -> None:
    window = make_window()
    window.add_paths([info.path for info in plan.infos])
    folder = pick_folder("")
    window._open_rating()
    window._go_back()
    assert window._pages.currentIndex() == window.CLIPS
    window._clips.selectAll()
    window._remove_clips()
    window._go_forward()
    assert folder.times == 0 and window._pages.currentIndex() == window.CLIPS


def test_a_tooltip_shows_the_name_as_it_is() -> None:
    from PySide6.QtGui import QTextDocument
    from PySide6.QtWidgets import QApplication

    from fpvedit.app.widgets import Caption

    _ = QApplication.instance() or QApplication([])
    caption = Caption()
    caption.show_words("Now", "Tom's & <b>Al</b>.mp4")

    tip = caption.toolTip()
    assert tip.startswith("<")  # so Qt reads it as rich text
    shown = QTextDocument()
    shown.setHtml(tip)
    assert "Tom's & <b>Al</b>.mp4" in shown.toPlainText()


def test_a_flight_added_twice_is_counted_once() -> None:
    from fpvedit.app.model import FlightImport

    a, b = Path("a.ts"), Path("b.ts")
    flights = FlightImport(1)
    flights.add([a, b])
    flights.waiting.remove(b)
    flights.add([a, b])
    assert flights.text() == "Reading 1 of 2"


# ----- the review of every control -----


def _finding(window: Any) -> Any:
    """The review page with the search for a missed shot open and nothing playing."""
    review = window._review
    review._open_finder()
    review._pause_all()
    return review


def test_a_click_on_the_search_slider_moves_the_video(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    window = reviewing(make_window(), plan)
    window.show()
    review = _finding(window)
    QApplication.processEvents()
    played: list[float] = []
    monkeypatch.setattr(review, "_play_clip", played.append)
    slider = review._find_slider
    there = QPoint(round(slider.width() * 0.7), slider.height() // 2)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=there)
    length = slider.maximum() / 10
    assert review._find_at == pytest.approx(0.7 * length, abs=0.05 * length)
    assert played == [review._find_at]


def test_the_arrow_keys_move_through_the_searched_recording(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    review = _finding(window)
    review._find_moved(0.0)
    review._step_shot(1)
    assert review._find_at == 5.0
    review._step_shot(-1)
    review._step_shot(-1)
    assert review._find_at == 0.0
    for _ in range(100):
        review._step_shot(1)
    assert review._find_at == pytest.approx(review._find_slider.maximum() / 10)


def test_a_flight_can_be_removed_from_the_history(
    make_window: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    window = make_window()
    save_flights(window, 3)
    window._open_pilot()
    pilot = window._pilot
    gone = pilot._current
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    asked: list[str] = []

    def answer(_parent: object, _title: str, text: str, *_: object) -> object:
        asked.append(text)
        return answers.pop(0)

    monkeypatch.setattr(QMessageBox, "question", answer)
    pilot._remove.click()
    assert len(window._history.flights()) == 3
    pilot._remove.click()
    assert gone.id not in [flight.id for flight in window._history.flights()]
    assert len(window._history.flights()) == 2
    assert gone.name in asked[0] and "recording itself is not deleted" in asked[0]


def test_the_score_card_picture_leaves_out_the_remove_button(
    make_window: Callable[..., Any], tmp_path: Path
) -> None:
    window = make_window()
    save_flights(window, 1)
    with window._history._db as db:
        db.execute("UPDATE flights SET disqualified = ''")
    window._open_pilot()
    pilot = window._pilot
    seen: list[bool] = []
    grab = pilot._card.grab

    def watched(area: Any) -> Any:
        seen.append(pilot._remove.isHidden())
        return grab(area)

    pilot._card.grab = watched
    window.show()
    assert pilot.save_card(tmp_path / "card.png")
    assert seen == [True] and not pilot._remove.isHidden()


def test_settings_keep_only_what_is_not_asked_elsewhere(make_window: Callable[..., Any]) -> None:
    from fpvedit.app.dialogs import ExportDialog, SettingsDialog

    window = make_window()
    settings = _texts(SettingsDialog(window._settings, None, window))
    for heading in ("Export", "FlowFlight", "My ratings", "Storage"):
        assert heading in settings.split("\n")
    assert "Video encoding" in settings
    assert "folder" not in settings and "timeline" not in settings
    export = _texts(ExportDialog(Path("m.mp4"), window._settings, "", window))
    assert "Save in" in export and "Encoding" not in export


def test_the_pilots_own_sounds_come_before_the_apps(
    make_window: Callable[..., Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = make_window()
    monkeypatch.setattr("fpvedit.app.window.data_folder", lambda _: tmp_path / "data")
    built_in = window._streak_sounds()
    assert len(built_in) == 8 and "built-in sounds" in str(built_in[0])
    window._open_pilot()
    assert "To use your own" in window._pilot._sounds.text()
    own = tmp_path / "data" / "streak sounds" / "1.wav"
    own.parent.mkdir()
    own.write_bytes(b"mine")
    assert window._streak_sounds() == (own,) and own.read_bytes() == b"mine"
    window._settings.combo_sounds = False
    assert window._streak_sounds() == ()
    window._open_pilot()
    assert "off" in window._pilot._sounds.text()


def test_timeline_colours_are_chosen_beside_their_legend(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    review = window._review
    assert review._colours.currentText() == "By rating" and "★" in review._legend.text()
    review._colours.setCurrentIndex(1)
    review._colours.activated.emit(1)
    assert not window._settings.colour_by_rating
    assert plan.infos[0].path.name in review._legend.text()


def test_the_first_page_only_asks_for_clips(make_window: Callable[..., Any]) -> None:
    from PySide6.QtWidgets import QPushButton

    window = make_window()
    names = [b.text() for b in window._drop_zone.findChildren(QPushButton)]
    assert names == ["Add clips", "Add a folder"]


def test_flowflight_dropdowns_say_what_they_choose(make_window: Callable[..., Any]) -> None:
    pilot = make_window()._pilot
    light = [pilot._filter.itemText(i) for i in range(pilot._filter.count())]
    order = [pilot._view.itemText(i) for i in range(pilot._view.count())]
    assert light == ["Any light", "Daylight", "Low light"]
    assert order == ["Newest first", "Best freestyle first", "Best flow first"]
    assert all(bar.toolTip() for bar in pilot._bars.values())


def test_trim_buttons_say_longer_or_shorter(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = reviewing(make_window(), plan)
    review = window._review
    review._picked(0, 0.0)
    before = review._current()[0].duration
    review._trims[False, "Shorter"].click()
    assert review._current()[0].duration == pytest.approx(before - 0.5)
    review._trims[False, "Longer"].click()
    assert review._current()[0].duration == pytest.approx(before)
    review._trims[True, "Shorter"].click()
    assert review._current()[0].duration == pytest.approx(before - 0.5)


def test_the_stars_limit_stops_at_four(make_window: Callable[..., Any]) -> None:
    from fpvedit.app.dialogs import SettingsDialog

    window = make_window()
    window._settings.min_stars = 5  # as an older version could save it
    limits = SettingsDialog(window._settings, None, window)._min_stars
    assert [limits.itemData(i) for i in range(limits.count())] == [2, 3, 4]
    assert limits.currentData() == window._settings.min_stars == 4


def test_the_menu_turns_off_what_would_do_nothing(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = make_window()
    menu = window._menu_button.menu()
    items = {action.text(): action for action in menu.actions()}
    undo, remove = items["Undo"], items["Remove all clips"]
    menu.aboutToShow.emit()
    assert not undo.isEnabled() and not remove.isEnabled()
    menu.aboutToHide.emit()
    assert undo.isEnabled()  # or Ctrl+Z would stay off
    reviewing(window, plan)
    menu.aboutToShow.emit()
    assert remove.isEnabled() and not undo.isEnabled()
    window._review._picked(0, 0.0)
    window._review.remove_selected()
    menu.aboutToShow.emit()
    assert undo.isEnabled()
    window._open_pilot()
    menu.aboutToShow.emit()
    assert not undo.isEnabled()


def test_clearing_measurements_asks_first(
    make_window: Callable[..., Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    from fpvedit.app.dialogs import SettingsDialog

    window = make_window()
    cache = tmp_path / "measured"
    cache.mkdir()
    assert not SettingsDialog(window._settings, cache, window)._clear.isEnabled()
    kept = cache / "a.measurements.npz"
    kept.write_bytes(b"x" * 100)
    dialog = SettingsDialog(window._settings, cache, window)
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QMessageBox, "question", lambda *_: answers.pop(0))
    dialog._clear.click()
    assert kept.exists()
    dialog._clear.click()
    assert not kept.exists() and not dialog._clear.isEnabled()


def test_adding_listed_clips_again_says_so(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = make_window()
    paths = [info.path for info in plan.infos]
    monkeypatch.setattr(window, "_pick_clips", lambda: paths)
    window._choose_clips()
    assert not window._clips_message.text()
    window._choose_clips()
    assert "already on the list" in window._clips_message.text()
    reviewing(window, plan)
    window._choose_clips()
    assert window._pages.currentIndex() == window.REVIEW
    assert "already on the list" in window._review._message.text()


def test_clips_dropped_on_the_list_again_say_so(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    window = make_window()
    paths = [info.path for info in plan.infos]
    window._clips.dropped.emit(paths)
    window._clips.dropped.emit(paths)
    assert "already on the list" in window._clips_message.text()


def test_the_search_slider_is_let_go_when_it_is_hidden(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    window = reviewing(make_window(), plan)
    window.show()
    review = _finding(window)
    slider = review._find_slider
    assert slider.focusPolicy() == Qt.FocusPolicy.NoFocus  # the page's own keys move the video
    # Pressed in the first seconds, before any shot: a moment already shown can't be marked.
    first = min(shot.start for shot in plan.shots if shot.clip == review._searched())
    assert first > 4
    early = round(slider.width() * (first / 3) / (slider.maximum() / 10))
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(early, slider.height() // 2))
    assert slider.isSliderDown()
    review.mark_here()
    assert not slider.isVisible() and not slider.isSliderDown()


def test_closing_waits_for_the_frame_being_read(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[float] = []

    def slow(tools: Any, info: Any, seconds: float, height: int) -> None:
        asked.append(seconds)
        time.sleep(0.5)

    monkeypatch.setattr("fpvedit.app.preview.grab_frame", slow)
    window = reviewing(make_window(), plan)
    review = _finding(window)
    stills = review._video._stills
    review._find_scrub(10)
    wait(lambda: asked == [1.0])
    review._find_scrub(20)  # waits for the first one, and is not worth waiting for
    assert stills.isRunning()
    window.close()
    assert not stills.isRunning() and asked == [1.0]


def test_closing_stops_a_video_playing_on_any_page(
    make_window: Callable[..., Any], plan: MontagePlan
) -> None:
    from fpvedit.app.preview import PreviewView, Segment

    window = reviewing(make_window(), plan)
    views = window.findChildren(PreviewView)
    assert len(views) >= 3  # Review, Rate shots and Label tricks
    for view in views:
        view.play([Segment(plan.infos[0], 0.0, 10.0)], loop=True)
    players = [view._playback for view in views]
    wait(lambda: all(player.isRunning() for player in players))
    window.close()
    assert not any(view.playing for view in views)


def test_clearing_ratings_in_settings_updates_the_open_shot(
    make_window: Callable[..., Any], plan: MontagePlan, monkeypatch: pytest.MonkeyPatch
) -> None:
    window = reviewing(make_window(), plan)
    drawn: list[bool] = []
    monkeypatch.setattr("fpvedit.app.window.SettingsDialog.exec", lambda _: 0)
    monkeypatch.setattr(window._review, "refresh", lambda: drawn.append(True))
    window._open_settings()
    assert drawn
