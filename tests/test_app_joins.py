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
