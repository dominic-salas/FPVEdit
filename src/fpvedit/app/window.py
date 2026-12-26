"""The app window (Qt). Slow work runs in background threads: analysis, thumbnails, render.

Nothing leaves this computer: clips are read in place, measurements are cached in the
user's local app-data folder, and the montage is written where the user chooses.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QObject,
    QRect,
    QSettings,
    QStandardPaths,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeyEvent,
    QKeySequence,
    QMouseEvent,
    QResizeEvent,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fpvedit import OKFPV_VERSION, __version__, scenery
from fpvedit.app import brand, storeapp, theme, windowchrome
from fpvedit.app.anahdpage import AnaHDPage
from fpvedit.app.analyser import BackgroundAnalysis
from fpvedit.app.brand import Brand, Mark, app_icon
from fpvedit.app.carryover import bring_data, bring_settings
from fpvedit.app.cliplist import (
    BASE_TIP,
    CHOICE,
    DETAILS,
    FOUND,
    PATH,
    PROBLEM,
    REASON,
    SHARE,
    SOURCE,
    STATUS,
    THUMB,
    ClipList,
    ClipReader,
    thumbnail_pixmap,
)
from fpvedit.app.clips import clip_key, default_output_folder, describe_clip, is_removable
from fpvedit.app.clips import clock as clock_short
from fpvedit.app.dialogs import (
    ABOUT_ALL,
    ABOUT_MONTAGE,
    ExportDialog,
    SettingsDialog,
    about_text,
    ask_for_ffmpeg,
    keep_montage,
)
from fpvedit.app.feedback import bug_url, request_url
from fpvedit.app.homepage import FLOWFLIGHT, MODULES, HomePage, ModuleTab, SandwichButton
from fpvedit.app.labelpage import LabelPage, turns_of
from fpvedit.app.logs import start_logging
from fpvedit.app.look import DotTitle, StatusDot
from fpvedit.app.model import FlightImport, ShotList, lines_montage
from fpvedit.app.myratings import RATINGS_FILE
from fpvedit.app.pilotpage import PilotPage
from fpvedit.app.plain import failure, plain, reason
from fpvedit.app.ratepage import RatePage
from fpvedit.app.review import ReviewPage, describe_music
from fpvedit.app.settings import AppSettings
from fpvedit.app.taskbar import set_window_identity
from fpvedit.app.widgets import button, plural, restyle, timecode
from fpvedit.chiptune import built_in_sounds
from fpvedit.combo import score_combos
from fpvedit.errors import CancelledError, FPVEditError
from fpvedit.history import HISTORY_FILE, Flight, FlightHistory, summarise
from fpvedit.learned import NAMES_FILE
from fpvedit.lines import Line, no_lines_message
from fpvedit.media import AudioFile, MediaInfo, Tools, find_tools, run_tool
from fpvedit.montage import Shot, pick_shots
from fpvedit.pipeline import (
    LINES_SUFFIX,
    MONTAGE_SUFFIX,
    Clip,
    MontagePlan,
    PipelineConfig,
    Progress,
    combine_clips,
    keep_rated,
    render_montage,
    render_replay,
    render_score_clip,
    shown_from_camera,
)
from fpvedit.render import (
    NVENC,
    EncodeConfig,
    default_output_path,
    encoders,
    resolve_output_path,
    with_fallback,
)
from fpvedit.scoring import score_flight
from fpvedit.streak import BUILT_IN_FOLDER, STREAK_FOLDER, streak_sounds

VIDEO_SUFFIXES = (".ts", ".mp4")
OUTPUT_MARKERS = (
    MONTAGE_SUFFIX,
    LINES_SUFFIX,
    "_highlight",
)  # our own renders, skipped in dropped folders
# "2026-12-03 flight 2 sunny 2m27 cam": one flight's camera or goggle recording
_FLIGHT_FILE = re.compile(r"^(?P<flight>.*flight \d+)\b.* (?P<kind>cam|goggles)$", re.IGNORECASE)


def without_camera_twins(paths: list[Path]) -> list[Path]:
    """``paths`` less each camera file whose flight also has a goggle file next to it
    ("... flight 2 ... cam" and "... flight 2 ... goggles"): the goggle file turns with
    the quad, so it measures the tricks better, and labelling both would ask each trick
    twice."""
    goggles = set()
    for path in paths:
        match = _FLIGHT_FILE.match(path.stem)
        if match and match["kind"].lower() == "goggles":
            goggles.add((path.parent, match["flight"].lower()))
    kept = []
    for path in paths:
        match = _FLIGHT_FILE.match(path.stem)
        twin = match is not None and match["kind"].lower() == "cam"
        if twin and match is not None and (path.parent, match["flight"].lower()) in goggles:
            continue
        kept.append(path)
    return kept


_DATED = re.compile(r"^\d{4}-\d{2}-\d{2}")  # a folder named for the day it was made
LABEL_ARG = "--label-tricks"  # a launch option: start on the label screen
LABEL_RECORDINGS = 12  # what the label screen starts from when no clips are added
log = logging.getLogger("fpvedit.app")


def video_files(paths: Sequence[Path]) -> list[Path]:
    """Recordings among dropped files and folders (a folder's top level only, by name)."""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(p for p in path.iterdir() if p.is_file() and _is_recording(p)))
        elif path.is_file() and _is_recording(path):
            found.append(path)
    return found


def _is_recording(path: Path) -> bool:
    stem = path.stem.lower()
    ours = any(marker in stem for marker in OUTPUT_MARKERS)
    return path.suffix.lower() in VIDEO_SUFFIXES and not ours


def time_left(elapsed: float, share: float) -> str:
    """'about 2 min left' from the time so far and the share done ('' while too early)."""
    if share < 0.03 or elapsed < 3:
        return ""
    seconds = elapsed * (1 - share) / share
    if seconds < 60:
        return "less than a minute left"
    return f"about {round(seconds / 60)} min left"


class Task(QThread):
    """Runs ``work(progress)`` in the background; ``cancel()`` stops it at the next report."""

    progressed = Signal(str, float)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, work: Callable[[Progress], object], parent: QObject) -> None:
        super().__init__(parent)
        self._work = work
        self._cancel = threading.Event()
        self.started_at = time.monotonic()

    def cancel(self) -> None:
        self._cancel.set()

    def _report(self, text: str, share: float) -> None:
        if self._cancel.is_set():
            raise CancelledError("cancelled")
        self.progressed.emit(text, share)

    def run(self) -> None:
        try:
            result = self._work(self._report)
        except CancelledError:
            log.info("cancelled")
            self.failed.emit("Cancelled.")
        except FPVEditError as exc:
            log.warning("failed: %s", exc)
            self.failed.emit(str(exc))
        except Exception:  # a defect: show it in full rather than lose it in a thread
            log.exception("unexpected error")
            self.failed.emit(f"Unexpected error:\n{traceback.format_exc()}")
        else:
            self.succeeded.emit(result)


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "heading")
    return label


def eyebrow(text: str = "", role: str = "eyebrow") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", role)
    return label


@dataclass(frozen=True)
class Product:
    """What the window calls itself and whether it has the tabs of the combined app. Its
    name is also that of its own data folder, settings and folder of finished videos."""

    brand: Brand
    version: str
    app_id: str
    modes: bool

    @property
    def name(self) -> str:
        return self.brand.label


FPVEDIT = Product(brand.FPVEDIT, __version__, "FPVEdit.App", modes=False)
OKFPV = Product(brand.OKFPV, OKFPV_VERSION, "okFPV.App", modes=True)


class Steps(QWidget):
    """The four steps in the header; the current one is lit, reachable ones are clickable."""

    chosen = Signal(int)
    NAMES = ("Add clips", "Find shots", "Review", "Export")

    def __init__(self) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._buttons: list[QPushButton] = []
        for index, name in enumerate(self.NAMES):
            if index:
                row.addSpacing(8)
            step = QPushButton(f"{index + 1}  {name}")
            step.setProperty("role", "step")
            step.clicked.connect(lambda _=False, i=index: self.chosen.emit(i))
            row.addWidget(step)
            self._buttons.append(step)

    def show_state(self, current: int, reachable: set[int]) -> None:
        for index, step in enumerate(self._buttons):
            state = "on" if index == current else ("done" if index < current else "off")
            restyle(step, "state", state)
            step.setEnabled(index in reachable and index != current)


def fitted(wanted: QRect, screen: QRect) -> QRect:
    """``wanted`` moved, and made smaller if it must be, so all of it is on ``screen``."""
    width, height = min(wanted.width(), screen.width()), min(wanted.height(), screen.height())
    left = min(max(wanted.left(), screen.left()), screen.left() + screen.width() - width)
    top = min(max(wanted.top(), screen.top()), screen.top() + screen.height() - height)
    return QRect(left, top, width, height)


CLOSE_WAIT_MS = 60_000
NAMED_TABS_WIDTH = 1280  # the tabs' names and the steps both fit from here


@dataclass(frozen=True)
class Finished:
    """A video that was made, for the Done page."""

    path: Path
    text: str
    page: int  # where it was made: Review or FlowFlight


class MainWindow(QMainWindow):
    """Four screens, one step each: add clips, find shots, review, export."""

    CLIPS, WORK, REVIEW, DONE, RATE, PILOT, ANAHD, HOME, LABEL = range(9)

    def __init__(
        self,
        tools: Tools,
        cache_dir: Path | None,
        settings: AppSettings | None = None,
        log_file: Path | None = None,
        product: Product | None = None,
    ) -> None:
        super().__init__()
        self._product = product or FPVEDIT
        self._edit_page = self.CLIPS  # where the Edit tab returns to
        self._forward_pages: list[int] = []  # pages left by Back, newest last
        self._navigating = False  # a Back or Forward is moving between pages
        self._side_press = 0.0  # when a mouse side button last acted
        self._closing_anahd = False  # this window closes once AnaHD has
        self._forget_close = QTimer(self)  # AnaHD never closed: the pilot cancelled there
        self._forget_close.setSingleShot(True)
        self._forget_close.setInterval(CLOSE_WAIT_MS)
        self._forget_close.timeout.connect(self._close_cancelled)
        self._clip_order: list[Path] = []  # of the clips the montage was made from
        self._order_moved = QTimer(self)
        self._order_moved.setSingleShot(True)
        self._order_moved.setInterval(0)
        self._order_moved.timeout.connect(self._ask_about_order)
        self._saved_music: tuple[AudioFile, ...] = ()  # as the montage was made or exported
        self.setWindowTitle(f"{self._product.name} {self._product.version}")
        self.setWindowIcon(app_icon(self._product.brand))
        self.resize(1280, 820)
        self.setAcceptDrops(True)
        self._tools = tools
        self._cache_dir = cache_dir
        self._settings = settings or AppSettings()
        self._log_file = log_file
        self._notes: tuple[str, ...] = ()
        self._plan: MontagePlan | None = None
        self._shots: ShotList | None = None  # what the review shows: the montage or the lines
        self._montage_shots: ShotList | None = None
        self._line_shots: ShotList | None = None
        self._lines: tuple[Line, ...] = ()
        self._lines_mode = False
        self._task: Task | None = None
        self._task_page = self.CLIPS  # where to return if the work fails or is cancelled
        self._output: Path | None = None  # chosen by the user; None = automatic name
        self._force = False  # the user confirmed replacing ``_output``
        self._open_after = False  # open the folder once the export is done
        self._montage_done: Finished | None = None
        self._finished: Finished | None = None  # what the Done page shows
        self._making: Finished | None = None  # the replay or score clip on its way
        self._last_summary = ""
        self._fonts = theme.load_fonts()
        self._infos: dict[Path, MediaInfo] = {}  # probed clips, by resolved path
        self._unreadable: dict[Path, str] = {}  # clips that could not be probed, and why
        self._clip_notes: dict[Path, str] = {}  # what each clip gave the last plan
        self._finding: tuple[float, float] | None = None  # (started, share then) while waiting
        self._tips: dict[QPushButton | QAction, str] = {}  # each control's own tooltip

        self._analysis = BackgroundAnalysis(tools, cache_dir, self)
        self._analysis.changed.connect(self._analysis_changed)
        self._reader = ClipReader(tools, self)
        self._reader.probed.connect(self._clip_probed)
        self._reader.failed.connect(self._clip_unreadable)
        self._reader.thumbnail.connect(self._clip_thumbnail)
        self._reader.start()

        self._build()
        self._build_menus()
        self._apply_theme(self._settings.theme)
        geometry = self._settings.geometry
        if geometry is not None:
            self.restoreGeometry(geometry)
        if not self.isMaximized() and not self.isFullScreen():
            place = fitted(self.geometry(), self.screen().availableGeometry())
            if place != self.geometry():
                self.setGeometry(place)
        self._refresh()
        if self._product.modes:
            self._open_home()

    # ----- layout -----

    def _build(self) -> None:
        cell = 3 if self._product.modes else 4
        logo = DotTitle(self._product.name, cell=cell, accent_from=self._product.brand.accent_from)
        self._logo = logo
        self._steps = Steps()
        self._steps.chosen.connect(self._go_to_step)
        self._theme_button = QPushButton()
        self._theme_button.setProperty("flat", True)
        self._theme_button.clicked.connect(self._toggle_theme)
        self._menu_button: QPushButton = (
            SandwichButton() if self._product.modes else QPushButton("Menu")
        )
        self._menu_button.setProperty("flat", True)
        self._theme_action = QAction(self)
        self._theme_action.triggered.connect(self._toggle_theme)
        header = QFrame()
        header.setProperty("role", "header")
        header.setFixedHeight(44 if self._product.modes else 56)
        row = QHBoxLayout(header)
        row.setContentsMargins(24, 0, 16, 0)
        mark = Mark(self._product.brand, cell=3)
        self._mark = mark
        if self._product.modes:
            self._home_button = self._home_link(mark, logo)
            row.addWidget(self._home_button)
        else:
            row.addWidget(mark)
            row.addSpacing(10)
            row.addWidget(logo)
        self._modes = self._build_modes()
        if self._modes:
            row.addSpacing(28)
            for mode in self._modes.values():
                row.addWidget(mode)
        row.addStretch(1)
        row.addWidget(self._steps)
        row.addStretch(1)
        self._pilot_button = QPushButton(FLOWFLIGHT.label)
        self._pilot_button.setProperty("flat", True)
        self._pilot_button.clicked.connect(self._open_pilot)
        self._pilot_button.setVisible(not self._product.modes)
        row.addWidget(self._pilot_button)
        self._theme_button.setVisible(not self._product.modes)
        if not self._product.modes:
            row.addWidget(self._theme_button)
        row.addWidget(self._menu_button)
        windowchrome.attach(self, header)

        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_clips_page())
        self._pages.addWidget(self._build_work_page())
        self._pages.addWidget(self._build_review_page())
        self._pages.addWidget(self._build_done_page())
        self._rate = RatePage(self._tools, self._review.ratings)
        self._rate.back.connect(lambda: self._show_page(self.CLIPS))
        self._pages.addWidget(self._rate)
        self._rated_clips: set[Path] = set()  # clips whose shots went to the rating screen
        self._history = open_history(self._product.name)
        self._import: FlightImport | None = None  # flights added on the FlowFlight page
        self._pilot = (
            PilotPage(self._history, not self._product.modes, tools=self._tools)
            if self._history
            else None
        )
        if self._pilot is not None:
            self._pilot.back.connect(lambda: self._show_page(self.CLIPS))
            self._pilot.add_flights.connect(lambda: self._add_flights(self._pick_clips()))
            self._pilot.add_folder.connect(lambda: self._add_flights(self._pick_folder()))
            self._pilot.turn_on.connect(self._turn_scoring_on)
            self._pilot.replay.connect(lambda flight: self._make_replay(flight, clip=False))
            self._pilot.score_clip.connect(lambda flight: self._make_replay(flight, clip=True))
            self._pages.addWidget(self._pilot)
        else:
            self._pages.addWidget(QWidget())  # keeps the page numbers
        self._pages.addWidget(self._build_anahd_page())
        self._pages.addWidget(self._build_home_page())
        self._label = LabelPage(self._tools, self._review.ratings)
        self._label.back.connect(lambda: self._show_page(self.CLIPS))
        self._pages.addWidget(self._label)
        self._labelled_clips: set[Path] = set()  # clips whose tricks went to the label screen
        self._labeling_since = 0.0  # when the label screen was opened (time.monotonic)
        self._rating_since = 0.0  # when the rating screen was opened

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addWidget(self._pages, 1)
        self.setCentralWidget(central)
        QApplication.instance().installEventFilter(self)  # type: ignore[union-attr]

    def _build_clips_page(self) -> QWidget:
        # Empty: one big drop target that says what to do.
        self._drop_zone = QWidget()
        self._title = DotTitle("fpvedit", cell=10)
        intro = QLabel(
            "Drop your FPV recordings (.ts or .mp4) or a whole folder anywhere on this "
            "window. FPVEdit finds the best flips, spins and close passes and cuts them "
            "into one montage. You check it before anything is saved."
        )
        intro.setProperty("role", "hero")
        intro.setWordWrap(True)
        intro.setMaximumWidth(560)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(button("Add clips", self._choose_clips, primary=True))
        buttons.addWidget(button("Add a folder", self._choose_folder))
        buttons.addStretch(1)
        zone = QVBoxLayout(self._drop_zone)
        zone.setContentsMargins(72, 48, 72, 48)
        zone.addStretch(2)
        zone.addWidget(eyebrow("Runs on this PC. Nothing is uploaded."))
        zone.addSpacing(18)
        zone.addWidget(self._title)
        zone.addSpacing(24)
        zone.addWidget(intro)
        zone.addSpacing(24)
        zone.addLayout(buttons)
        self._empty_message = QLabel()  # what `_say_on_clips` says when there are no clips
        self._empty_message.setProperty("role", "muted")
        self._empty_message.setVisible(False)
        zone.addSpacing(16)
        zone.addWidget(self._empty_message)
        zone.addStretch(3)

        # With clips: the list in playing order, and one next step.
        self._clips = ClipList()
        self._clips.dropped.connect(self._add_chosen)
        self._clips.source_chosen.connect(self._set_clip_source)
        self._clips.model().rowsMoved.connect(lambda *_: self._clips_moved())
        self._clips_summary = eyebrow()
        tools = QHBoxLayout()
        tools.setSpacing(8)
        tools.addWidget(button("Add more", self._choose_clips))
        tools.addWidget(button("Add a folder", self._choose_folder))
        self._remove_clips_button = button("Remove selected", self._remove_clips)
        tools.addWidget(self._remove_clips_button)
        tools.addStretch(1)
        tools.addWidget(self._clips_summary)
        self._find = button("Find shots  →", self._find_shots, primary=True)
        self._rate_button = button("Rate shots", self._open_rating)
        self._label_button = button("Label tricks", lambda: self.open_labeling())
        list_page = QWidget()
        self._list_page = list_page
        column = QVBoxLayout(list_page)
        column.setContentsMargins(72, 40, 72, 0)
        column.setSpacing(10)
        column.addWidget(heading("Your clips"))
        hint = QLabel(
            "Shots from these clips play in this order. Drag to reorder; drop more "
            "anywhere on the window. Each clip is analysed as soon as it is added."
        )
        hint.setProperty("role", "muted")
        column.addWidget(hint)
        # Why the last Find shots found nothing (not a dialog: that would stop everything).
        self._clips_message = QLabel()
        self._clips_message.setWordWrap(True)
        self._clips_message.setVisible(False)
        column.addWidget(self._clips_message)
        column.addSpacing(8)
        column.addWidget(self._clips, 1)
        column.addLayout(tools)
        column.addSpacing(16)

        self._clip_stack = QStackedWidget()
        self._clip_stack.addWidget(self._drop_zone)
        self._clip_stack.addWidget(list_page)
        self._clips_bar = self._action_bar(
            [
                eyebrow(
                    "Every flip, spin and close pass from every clip. Remove any you don't want."
                )
            ],
            [self._label_button, self._rate_button, self._find],
        )
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._clip_stack, 1)
        layout.addWidget(self._clips_bar)
        return page

    def _build_work_page(self) -> QWidget:
        self._work_title = heading("")
        self._percent = QLabel()
        self._percent.setProperty("role", "big-number")
        self._work_status = QLabel()
        self._work_status.setProperty("role", "muted")
        self._work_left = eyebrow()
        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.setTextVisible(False)
        self._progress.setFixedWidth(520)
        self._dot = StatusDot()
        self._cancel = button("Cancel", self._cancel_task)
        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        status_row.addWidget(self._dot)
        status_row.addWidget(self._work_status, 1)
        page = QWidget()
        self._work_page = page
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self._work_title)
        column.addSpacing(8)
        column.addWidget(self._percent)
        column.addWidget(self._progress)
        column.addSpacing(12)
        column.addLayout(status_row)
        column.addWidget(self._work_left)
        column.addSpacing(20)
        cancel_row = QHBoxLayout()
        cancel_row.setSpacing(16)
        cancel_row.addWidget(self._cancel)
        self._work_hint = QLabel()  # why a drop or a shortcut did nothing
        self._work_hint.setProperty("role", "muted")
        cancel_row.addWidget(self._work_hint)
        cancel_row.addStretch(1)
        column.addLayout(cancel_row)
        # While finding shots: every clip with its own progress, on the right.
        self._work_clips = ClipList(compact=True)
        self._work_clips.setFixedWidth(520)
        self._work_clips_box = QWidget()
        clips_column = QVBoxLayout(self._work_clips_box)
        clips_column.setContentsMargins(0, 0, 0, 0)
        clips_column.addWidget(eyebrow("Clips", "section"))
        clips_column.addWidget(self._work_clips)
        row = QHBoxLayout(page)
        row.setContentsMargins(72, 48, 72, 48)
        row.setSpacing(48)
        row.addWidget(left, 1, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._work_clips_box, 0, Qt.AlignmentFlag.AlignVCenter)
        return page

    def _build_review_page(self) -> QWidget:
        base = data_folder(self._product.name)
        mine = base / RATINGS_FILE if base is not None else None
        self._review = ReviewPage(self._tools, self._settings, ratings_file=mine)
        self._review.changed.connect(self._review_changed)
        self._review.modeChosen.connect(self._choose_mode)
        self._review.has_sound = self._has_sound
        self._review.app_name = self._product.name

        self._notes_button = button("", self._show_notes)
        self._notes_button.setProperty("flat", True)
        self._output_label = eyebrow(role="data")
        self._export = button("Export montage  →", self._start_render, primary=True)
        back = button("←  Clips", lambda: self._show_page(self.CLIPS))
        bar = self._action_bar(
            [back, self._notes_button],
            [self._output_label, self._export],
        )
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._review, 1)
        layout.addWidget(bar)
        return page

    def _build_done_page(self) -> QWidget:
        self._done_title = QLabel("Done")
        self._done_title.setProperty("role", "big-number")
        self._done_text = QLabel()
        self._done_text.setProperty("role", "hero")
        self._done_text.setWordWrap(True)
        self._done_path = eyebrow(role="data")
        self._done_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(button("Open video", self._open_output, primary=True))
        buttons.addWidget(button("Show in folder", self._show_output))
        self._done_back = button("", self._leave_done)
        buttons.addWidget(self._done_back)
        self._new_montage_button = button("New montage", self._new_montage)
        buttons.addWidget(self._new_montage_button)
        buttons.addStretch(1)
        page = QWidget()
        self._done_page = page
        column = QVBoxLayout(page)
        column.setContentsMargins(72, 48, 72, 48)
        column.addStretch(2)
        column.addWidget(self._done_title)
        column.addSpacing(24)
        column.addWidget(self._done_text)
        column.addWidget(self._done_path)
        column.addSpacing(24)
        column.addLayout(buttons)
        column.addStretch(3)
        return page

    def _show_done(self, finished: Finished) -> None:
        self._finished = finished
        of_montage = finished.page == self.REVIEW
        self._done_text.setText(finished.text)
        self._done_path.setText(f"Saved to  {finished.path}")
        back = "review" if self._reviewable() else "clips"
        self._done_back.setText(f"←  Back to {back if of_montage else FLOWFLIGHT.label}")
        self._new_montage_button.setVisible(of_montage)
        self._show_page(self.DONE)

    def _leave_done(self) -> None:
        if self._finished is not None and self._finished.page == self.PILOT:
            self._open_pilot()
        else:
            self._show_page(self.REVIEW if self._reviewable() else self.CLIPS)

    def _flight_video_done(self) -> bool:
        """The Done page shows a video made on the FlowFlight page."""
        return (
            self._pages.currentIndex() == self.DONE
            and self._finished is not None
            and self._finished.page == self.PILOT
        )

    def _action_bar(self, left: Sequence[QWidget], right: Sequence[QWidget]) -> QFrame:
        """The bottom bar of a step: going back on the left, the next step on the right."""
        bar = QFrame()
        bar.setProperty("role", "footer")
        bar.setFixedHeight(68)
        row = QHBoxLayout(bar)
        row.setContentsMargins(40, 0, 40, 0)
        row.setSpacing(10)
        for widget in left:
            row.addWidget(widget)
        row.addStretch(1)
        for widget in right:
            row.addWidget(widget)
        return bar

    def _build_menus(self) -> None:
        self._idle_actions: list[QAction] = []  # these cannot run while the app works
        self._busy_keys: list[QShortcut] = []  # their shortcuts then say why

        def action(
            text: str, slot: Callable[[], object], key: object = None, *, idle: bool = False
        ) -> QAction:
            item = QAction(text, self)
            if key is not None:
                item.setShortcut(key)  # type: ignore[call-overload]
            if idle:
                self._idle_actions.append(item)
                if key is not None:
                    why = QShortcut(item.shortcut(), self)
                    why.activated.connect(self._say_busy)
                    why.setEnabled(False)
                    self._busy_keys.append(why)
            item.triggered.connect(slot)
            self.addAction(item)  # shortcuts work with the menu closed
            return item

        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self._menu_button.setMenu(menu)
        menu.aboutToShow.connect(self._refresh_menu)
        menu.aboutToHide.connect(self._refresh_controls)  # the shortcuts work again
        if self._product.modes:
            menu.addAction(self._theme_action)
            menu.addSeparator()
        open_key, undo_key = QKeySequence.StandardKey.Open, QKeySequence.StandardKey.Undo
        menu.addAction(action("Add clips…", self._choose_clips, open_key, idle=True))
        menu.addAction(action("Add a folder of clips…", self._choose_folder, idle=True))
        self._remove_all_action = action("Remove all clips", self._clear_clips, idle=True)
        menu.addAction(self._remove_all_action)
        menu.addSeparator()
        self._undo_action = action("Undo", self._undo, undo_key, idle=True)
        menu.addAction(self._undo_action)
        menu.addSeparator()
        menu.addAction(action("Settings…", self._open_settings, "Ctrl+,"))
        self._rate_action = action("Rate shots…", self._open_rating, "Ctrl+R", idle=True)
        teach = menu.addMenu("Teach the app")
        teach.setToolTipsVisible(True)
        teach.addAction(self._rate_action)
        teach.addAction(action("Label tricks…", lambda: self.open_labeling(), "Ctrl+L", idle=True))
        if not self._product.modes:
            scores = f"{FLOWFLIGHT.label}: my scores"
            menu.addAction(action(scores, self._open_pilot, idle=True))
        menu.addSeparator()
        menu.addAction(action("Open the data folder", self._open_data))
        menu.addAction(action("Open the log folder", self._open_log))
        menu.addSeparator()
        menu.addAction(action("Report a bug…", self._report_bug))
        menu.addAction(action("Request a feature…", self._request_feature))
        menu.addAction(action(f"About {self._product.name}", self._about))
        menu.addSeparator()
        menu.addAction(action("Quit", self.close, QKeySequence.StandardKey.Quit))

    def _refresh_menu(self) -> None:
        """Turn off what would do nothing, while the menu is open."""
        if self._busy():
            return  # these are off already, and say why
        self._remove_all_action.setEnabled(self._clips.count() > 0)
        undoable = self._shots is not None and self._shots.can_undo
        self._undo_action.setEnabled(self._on_review() and undoable)

    def _busy_reason(self) -> str:
        """Why something cannot be done now, or nothing when it can."""
        if not self._busy():
            return ""
        doing = {self.REVIEW: "the export", self.PILOT: "the video"}
        return f"Finish or cancel {doing.get(self._task_page, 'finding shots')} first"

    def _say_busy(self) -> None:
        self._work_hint.setText(self._busy_reason())

    def _refresh_controls(self) -> None:
        """Home, the tabs and the menu are off while the app works, and say why."""
        why = self._busy_reason()
        controls: list[QPushButton | QAction] = [self._pilot_button, *self._modes.values()]
        controls += self._idle_actions
        if self._product.modes:
            controls.append(self._home_button)
        for control in controls:
            if control not in self._tips:
                self._tips[control] = control.toolTip()
            control.setEnabled(not why)
            control.setToolTip(why or self._tips[control])
        for key in self._busy_keys:
            key.setEnabled(bool(why))

    # ----- steps -----

    def _show_page(self, page: int) -> None:
        if not self._navigating:
            self._forward_pages.clear()
        if page == self.CLIPS:
            self._refresh_clips()  # catch up on progress made while another page was shown
        if page != self.REVIEW:
            self._review.deactivate()
        if page != self.RATE:
            self._rate.stop()
        if page != self.LABEL:
            self._label.stop()
        self._pages.setCurrentIndex(page)
        if page == self.REVIEW:
            self._review.activate()
        elif page == self.RATE:
            self._rate.start()
        elif page == self.LABEL:
            self._label.start()
        if page not in (self.HOME, self.PILOT, self.ANAHD) and not self._flight_video_done():
            self._edit_page = page
        self._refresh_modes()
        self._refresh_steps()

    # ----- mouse side buttons -----

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """The mouse's Back and Forward buttons (and the Back/Forward keys) move between pages."""
        kind = event.type()
        if (
            self._closing_anahd
            and kind in (QEvent.Type.MouseButtonPress, QEvent.Type.KeyPress)
            and isinstance(watched, QWidget)
            and watched.window() is self
        ):
            self._close_cancelled()  # still working here, so AnaHD was not closed after all
        if isinstance(event, QMouseEvent) and kind in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonRelease,
            QEvent.Type.MouseButtonDblClick,
        ):
            side = event.button()
            if side not in (Qt.MouseButton.BackButton, Qt.MouseButton.ForwardButton):
                return False
            if not isinstance(watched, QWidget) or watched.window() is not self:
                return False
            if kind != QEvent.Type.MouseButtonRelease:
                self._side_press = time.monotonic()
                self._navigate(side == Qt.MouseButton.BackButton)
            return True
        if isinstance(event, QKeyEvent) and kind == QEvent.Type.KeyPress:
            if event.key() not in (Qt.Key.Key_Back, Qt.Key.Key_Forward):
                return False
            if not isinstance(watched, QWidget) or watched.window() is not self:
                return False
            # Windows can report one click as both a button and a key
            if time.monotonic() - self._side_press > 0.05:
                self._navigate(event.key() == Qt.Key.Key_Back)
            return True
        return False

    def _navigate(self, back: bool) -> None:
        if self._busy() or self._pages.currentIndex() == self.WORK:
            return
        if QApplication.activeModalWidget() is not None:
            return
        if back:
            self._go_back()
        else:
            self._go_forward()

    def _back_page(self) -> int | None:
        """Where the on-screen back control of the current page leads."""
        page = self._pages.currentIndex()
        if self._flight_video_done():
            return self.PILOT
        if self._product.modes and page in (self.CLIPS, self.PILOT, self.ANAHD):
            return self.HOME
        return {
            self.REVIEW: self.CLIPS,
            self.DONE: self.REVIEW,
            self.RATE: self.CLIPS,
            self.LABEL: self.CLIPS,
            self.PILOT: self.CLIPS,
        }.get(page)

    def _go_back(self) -> None:
        page = self._pages.currentIndex()
        if page == self.REVIEW and self._review.close_side_panel():
            return
        target = self._back_page()
        if target is not None and self._move_to(target):
            self._forward_pages.append(page)

    def _go_forward(self) -> None:
        left = self._forward_pages[:-1]
        if self._forward_pages and self._move_to(self._forward_pages[-1]):
            self._forward_pages = left

    def _move_to(self, page: int) -> bool:
        """Go to a page the way its own button does, so the state is the same."""
        before = self._pages.currentIndex()
        self._navigating = True
        try:
            if page == self.HOME:
                self._open_home()
            elif page == self.PILOT:
                self._open_pilot()
            elif page == self.ANAHD:
                self._open_anahd()
            elif page == self.REVIEW:
                self._go_to_step(2)
            elif page == self.DONE and self._finished is not None:
                self._show_done(self._finished)
            elif page == self.RATE:
                self._open_rating()
            elif page == self.LABEL:
                self.open_labeling()
            elif self._product.modes and before == self.HOME:
                self._open_edit()
            else:
                self._show_page(self.CLIPS)
        finally:
            self._navigating = False
        return self._pages.currentIndex() != before

    def _home_link(self, mark: Mark, logo: DotTitle) -> QPushButton:
        """The logo and name, which lead back to Home."""
        link = QPushButton()
        link.setProperty("flat", True)
        link.setCursor(Qt.CursorShape.PointingHandCursor)
        link.setToolTip("Home")
        link.setAccessibleName("okFPV home")
        link.clicked.connect(self._open_home)
        inner = QHBoxLayout(link)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(10)
        inner.addWidget(mark)
        inner.addWidget(logo)
        for child in (mark, logo):
            child.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        link.setFixedSize(mark.width() + 10 + logo.width(), 34)  # leaves room for its focus outline
        return link

    def _build_modes(self) -> dict[int, ModuleTab]:
        """FlowFlight, FPVEdit and AnaHD shrunk into the top strip; none in FPVEdit alone."""
        if not self._product.modes:
            return {}
        modes: dict[int, ModuleTab] = {}
        pages = (
            (self.PILOT, self._open_pilot),
            (self.CLIPS, self._open_edit),
            (self.ANAHD, self._open_anahd),
        )
        for (page, slot), module in zip(pages, MODULES, strict=True):
            mode = ModuleTab(module)
            mode.clicked.connect(slot)
            modes[page] = mode
        return modes

    def _build_anahd_page(self) -> QWidget:
        self._anahd = AnaHDPage(self.clip_paths, lambda: self._settings.theme)
        self._anahd.on_stopped(self._anahd_stopped)
        return self._anahd

    def _build_home_page(self) -> QWidget:
        self._home = HomePage()
        self._home.chosen.connect(self._open_module)
        return self._home

    def _open_module(self, name: str) -> None:
        openers = {
            "flowflight": self._open_pilot,
            "fpvedit": self._open_edit,
            "anahd": self._open_anahd,
        }
        openers[name]()

    def _open_home(self) -> None:
        if self._busy():
            return
        self._home.set_status("flowflight", self._flight_status())
        count = len(self.clip_paths())
        self._home.set_status("fpvedit", plural(count, "clip") if count else "Add clips to start")
        self._home.set_status("anahd", self._anahd.status_text())
        self._show_page(self.HOME)

    def _flight_status(self) -> str:
        summary = summarise(self._history.flights()) if self._history else None
        if summary is None:
            return "No flights yet"
        return f"Freestyle {summary.freestyle[-1]:.0f}, Flow {summary.flow[-1]:.0f}"

    def _open_edit(self) -> None:
        if self._busy():
            return
        if self._edit_page == self.DONE and self._montage_done is not None:
            self._show_done(self._montage_done)
        else:
            self._show_page(self._edit_page)

    def _open_anahd(self) -> None:
        if not self._busy():
            self._anahd.refresh()
            self._show_page(self.ANAHD)

    def _refresh_modes(self) -> None:
        if not self._modes:
            return
        page = self._pages.currentIndex()
        current = page if page in (self.HOME, self.PILOT, self.ANAHD) else self.CLIPS
        if self._flight_video_done():
            current = self.PILOT
        self._steps.setVisible(current == self.CLIPS)
        for key, mode in self._modes.items():
            mode.setProperty("state", "on" if key == current else "off")
            mode.setVisible(page != self.HOME)
            mode.update()

    def _open_pilot(self) -> None:
        if self._pilot is not None and not self._busy():
            self._pilot.refresh()
            self._show_sounds()
            self._show_page(self.PILOT)
            if self._import is not None:
                self._analyse(self._import.waiting)  # again after a cancel
            self._score_import()

    def _add_flights(self, paths: list[Path]) -> None:
        """Recordings chosen or dropped on the FlowFlight page: they join the clips and get
        their score as soon as they are analysed, without leaving the page."""
        if self._busy() or self._history is None or self._pilot is None or not paths:
            return
        files = {clip_key(path): path for path in video_files(paths)}
        if not files:
            self._show_import("No recordings (.ts or .mp4) there.")
            return
        if not self.add_paths(list(files.values()), stay=True):
            return
        for key in self._unreadable.keys() & files.keys():
            del self._unreadable[key]  # it may have been copying still
            self._reader.request(files[key])
        if self._import is None or not self._import.waiting:
            self._import = FlightImport(self._history.next_batch())
        self._import.add(list(files))
        self._analyse(list(files))
        self._score_import()

    def _analyse(self, paths: Sequence[Path]) -> None:
        """Analyse these clips unless they are done or under way."""
        for path in paths:
            info = self._infos.get(clip_key(path))
            if info is not None:
                self._analysis.add(info)

    def _score_import(self) -> None:
        """Score the flights added on the FlowFlight page that are analysed by now."""
        flights = self._import
        if flights is None or not self._settings.score_flights:
            self._show_import()
            return
        listed = {clip_key(path) for path in self.clip_paths()}
        read = False
        for key in list(flights.waiting):
            state = self._analysis.state(key)
            if key not in listed:
                flights.drop(key)
                continue
            if key in self._unreadable or (state is not None and state.error is not None):
                flights.unreadable.append(key.name)
            elif state is None or state.result is None:
                continue
            elif state.result.clip is None or state.result.clip.cuts is None:
                flights.unusable.append(key.name)
            else:
                new = self._save_scores([state.result.clip], flights.batch)
                if new is None:
                    flights.unsaved.append(key.name)
                else:
                    flights.scored += new
            flights.waiting.remove(key)
            read = True
        if read and self._pilot is not None:
            self._pilot.refresh()
        self._show_import()

    def _show_import(self, text: str | None = None) -> None:
        if self._pilot is not None:
            if text is None:
                text = self._import.text() if self._import is not None else ""
            self._pilot.show_status(text, scoring=self._settings.score_flights)

    def _turn_scoring_on(self) -> None:
        self._settings.score_flights = True
        self._score_import()

    def _save_scores(self, clips: Sequence[Clip], batch: int | None = None) -> int | None:
        """Score analysed recordings and add them to the pilot's history; returns how many
        were new there, or None when they could not all be saved. With ``batch`` the pilot
        added them on the FlowFlight page, which brings back a flight they had removed."""
        if self._history is None or not self._settings.score_flights:
            return 0
        scored = [
            (clip.info.path, score_flight(clip.cuts.signals, clip.cuts.usable))
            for clip in clips
            if clip.cuts is not None
        ]
        try:
            new = self._history.record(scored, batch=batch, again=batch is not None)
            for clip in clips:
                if clip.cuts is not None and clip.lines:
                    longest = max(line.duration for line in clip.lines)
                    self._history.set_longest_line(clip.info.path, longest)
                if clip.cuts is not None:
                    combos = score_combos(clip.cuts.signals, clip.cuts.usable)
                    self._history.set_combos(clip.info.path, combos)
        except (OSError, sqlite3.Error) as error:
            logging.getLogger("fpvedit.app").warning("could not save flight scores: %s", error)
            return None
        return new

    def _streak_folder(self) -> Path | None:
        base = data_folder(self._product.name)
        return base / STREAK_FOLDER if base else None

    def _streak_sounds(self) -> tuple[Path, ...]:
        """The combo sounds, lowest step first: the pilot's own in the data folder's "streak
        sounds" folder (`streak.py`), or else the app's. None when Settings turned them off."""
        folder = self._streak_folder()
        if folder is None or not self._settings.combo_sounds:
            return ()
        try:
            return streak_sounds(folder) or built_in_sounds(folder.with_name(BUILT_IN_FOLDER))
        except OSError as error:
            logging.getLogger("fpvedit.app").warning("no combo sounds: %s", error)
            return ()

    def _show_sounds(self) -> None:
        if self._pilot is not None:
            own = len(streak_sounds(self._streak_folder()))
            self._pilot.show_sounds(self._settings.combo_sounds, own, self._streak_folder())

    def _make_replay(self, flight: Flight, *, clip: bool) -> None:
        """Save the flight's replay (the whole recording with its combo score over it), or
        with ``clip`` its score clip (the best combo, vertical)."""
        run = flight.combo_run
        if self._busy() or run is None or not flight.source or (clip and run.best is None):
            return
        sounds = self._streak_sounds()
        source = Path(flight.source)
        if not source.is_file():
            QMessageBox.warning(
                self, "Recording not found", f"The recording is no longer at {source}."
            )
            return
        folder = self._settings.output_folder or source.parent
        what = "score clip" if clip else "replay"
        name, _ = QFileDialog.getSaveFileName(
            self, f"Save {what}", str(folder / f"{source.stem} {what}.mp4"), "MP4 video (*.mp4)"
        )
        if not name:
            return
        final = Path(name).with_suffix(".mp4")
        if final.resolve() == source.resolve():
            QMessageBox.warning(self, f"Save {what}", f"The {what} cannot replace the recording.")
            return
        tools, device = self._tools, self._settings.encoder
        force = final.exists()  # the save dialog already asked before replacing it

        make = render_score_clip if clip else render_replay

        def work(progress: Progress) -> object:
            choices = encoders(tools, device, EncodeConfig())
            with_fallback(
                choices,
                lambda encode: make(
                    tools,
                    source,
                    run,
                    final,
                    force=force,
                    encode=encode,
                    progress=progress,
                    sounds=sounds,
                ),
            )
            return final

        self._making = Finished(final, f"Your {what} of {flight.name} is ready.", self.PILOT)
        self._run(work, self._replay_saved, self.PILOT, f"Making the {what}")

    def _replay_saved(self, _: object) -> None:
        if self._making is not None:
            self._show_done(self._making)

    def _go_to_step(self, step: int) -> None:
        """A click on a step in the header."""
        if self._busy():
            return
        if step == 0:
            self._show_page(self.CLIPS)
        elif step == 1:
            self._find_shots()
        elif step == 2 and self._reviewable():
            self._show_page(self.REVIEW)
        elif step == 3 and self._montage_done is not None:
            self._show_done(self._montage_done)

    def _refresh_steps(self) -> None:
        page = self._pages.currentIndex()
        if page == self.WORK:
            current = 3 if self._task_page == self.REVIEW else 1
        else:
            current = {self.CLIPS: 0, self.REVIEW: 2, self.DONE: 3}.get(page, -1)
        if self._flight_video_done():
            current = -1
        reachable = {0}
        if self._clips.count():
            reachable.add(1)
        if self._reviewable():
            reachable.add(2)
        if self._montage_done is not None:
            reachable.add(3)
        self._steps.show_state(current, set() if self._busy() else reachable)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        for mode in self._modes.values():
            mode.show_name(self.width() >= NAMED_TABS_WIDTH)

    # ----- clips -----

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if not event.mimeData().hasUrls():
            return
        if self._busy():
            self._say_busy()
        else:
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls()]
        if self._pages.currentIndex() == self.PILOT:
            self._add_flights(paths)
        else:
            self._add_chosen(paths)

    def clip_paths(self) -> list[Path]:
        return [Path(self._clips.item(i).data(PATH)) for i in range(self._clips.count())]

    def _clip_items(self, path: Path) -> list[QListWidgetItem]:
        key = clip_key(path)
        items = (self._clips.item(i) for i in range(self._clips.count()))
        return [item for item in items if clip_key(Path(item.data(PATH))) == key]

    def _clip_probed(self, info: object) -> None:
        if not isinstance(info, MediaInfo):
            raise TypeError(f"expected MediaInfo, got {type(info).__name__}")
        self._infos[clip_key(info.path)] = info
        for item in self._clip_items(info.path):
            item.setData(DETAILS, describe_clip(info))
        self._analysis.add(info)  # start measuring now; Find shots then waits less
        self._refresh_clips()

    def _clip_unreadable(self, path: object, why: str) -> None:
        if isinstance(path, Path):
            log.warning("could not read %s: %s", path, why)
            self._unreadable[clip_key(path)] = why
        self._analysis_changed()

    def _clip_thumbnail(self, path: object, png: bytes) -> None:
        pixmap = thumbnail_pixmap(png)
        if isinstance(path, Path) and pixmap is not None:
            for item in self._clip_items(path):
                item.setData(THUMB, pixmap)

    def _clip_status(self, path: Path) -> tuple[str, float | None, bool]:
        """What a clip's card says on the right: (text, progress share or None, problem)."""
        key = clip_key(path)
        if key in self._unreadable:
            return "Can't read", None, True
        if key not in self._infos:
            return "Reading", None, False
        state = self._analysis.state(key)
        if state is None:
            return "Not analysed yet", None, False
        if state.error is not None:
            return "Analysis failed", None, True
        if state.result is not None:
            if key in self._clip_notes:
                return self._clip_notes[key], None, False
            clip = state.result.clip
            if clip is None:
                return "Nothing usable", None, True
            return f"Ready   {clock_short(clip.analysed_duration)} flying", None, False
        if not state.started:
            return "Queued", None, False
        return f"Analysing {state.share:.0%}", state.share, False

    def _clip_problem(self, path: Path) -> str | None:
        """Why a clip gives nothing, for the second line of its card."""
        key = clip_key(path)
        state = self._analysis.state(key)
        if key in self._unreadable:
            why = reason(self._unreadable[key]) or "it cannot be read"
        elif state is not None and state.error is not None:
            why = "it could not be analysed"
        elif state is not None and state.result is not None and state.result.clip is None:
            found = (reason(note) for note in state.result.warnings)
            why = next((said for said in found if said), "no flying worth keeping was found")
        else:
            return None
        return why[0].upper() + why[1:]

    def _refresh_clips(self) -> None:
        """Update every clip card and the summary under the list."""
        ready = 0
        footage = 0.0
        for i in range(self._clips.count()):
            item = self._clips.item(i)
            path = Path(item.data(PATH))
            text, share, problem = self._clip_status(path)
            item.setData(STATUS, text)
            item.setData(SHARE, share)
            item.setData(PROBLEM, problem)
            item.setData(REASON, self._clip_problem(path))
            state = self._analysis.state(path)
            self._show_source(item, path)
            ready += state is not None and state.finished
            info = self._infos.get(clip_key(path))
            footage += (info.duration or 0.0) if info is not None else 0.0
        self._mirror_clips()
        count = self._clips.count()
        parts = [plural(count, "clip"), f"{clock_short(footage)} of footage"]
        if count:
            parts.append("all analysed" if ready == count else f"{ready} of {count} analysed")
        self._clips_summary.setText("   ".join(parts))

    def add_paths(self, paths: list[Path], *, stay: bool = False) -> bool:
        """Add the recordings in ``paths`` that are not on the list yet, and show the list
        unless ``stay``; False when there are none or the pilot kept their montage."""
        if self._busy():
            return False
        files = video_files(paths)
        if paths and not files and not stay:
            where = paths[0].name if len(paths) == 1 and paths[0].is_dir() else "what you added"
            self._say_here(f"No recordings (.ts or .mp4) in {where}.")
        if not files:
            return False
        known = {clip_key(p) for p in self.clip_paths()}
        new = []
        for path in files:
            if clip_key(path) not in known:
                known.add(clip_key(path))
                new.append(path)
        if new and self._keeps_montage():
            return False
        for path in new:
            item = QListWidgetItem(path.name)
            item.setData(PATH, str(path))
            item.setData(BASE_TIP, str(path))
            item.setToolTip(str(path))
            self._clips.addItem(item)
            self._reader.request(path)
        if new:
            self._clips_changed()
            if not stay:
                self._show_page(self.CLIPS)
        return True

    def _add_chosen(self, paths: list[Path]) -> None:
        """`add_paths` for what the pilot picked or dropped; says so when nothing is new."""
        listed = {clip_key(path) for path in self.clip_paths()}
        files = video_files(paths)
        if files and not self._busy() and all(clip_key(path) in listed for path in files):
            said = "That recording is" if len(files) == 1 else "Those recordings are"
            self._say_here(f"{said} already on the list.")
        else:
            self.add_paths(paths)

    def _say_here(self, text: str) -> None:
        """Show ``text`` in Review when it is open, else on the clips page."""
        if self._on_review():
            self._review.say(text)
        else:
            self._show_page(self.CLIPS)
            self._say_on_clips(text)

    def _pick_clips(self) -> list[Path]:
        start = str(self._settings.clip_folder or "")
        names, _ = QFileDialog.getOpenFileNames(
            self, "Add clips", start, "Recordings (*.ts *.mp4 *.TS *.MP4)"
        )
        if names:
            self._settings.clip_folder = Path(names[0]).parent
        return [Path(n) for n in names]

    def _choose_clips(self) -> None:
        self._add_chosen(self._pick_clips())

    def _rate_folder(self) -> None:
        """Straight to rating: the clips of a folder (the last one used is offered first)."""
        start = str(self._settings.clip_folder or "")
        name = QFileDialog.getExistingDirectory(self, "Rate the shots of the clips in", start)
        if not name:
            return
        self._settings.clip_folder = Path(name)
        if self.add_paths([Path(name)]):
            self._open_rating()

    def _label_folder(self) -> None:
        """Straight to labeling: the clips of a folder (the last one used is offered first)."""
        start = str(self._settings.clip_folder or "")
        name = QFileDialog.getExistingDirectory(self, "Label the tricks in the clips in", start)
        if not name:
            return
        self._settings.clip_folder = Path(name)
        before = self._clips.count()
        if self.add_paths([Path(name)]):
            added = plural(self._clips.count() - before, "recording")
            self._show_labeling(f"Added {added} from {Path(name).name}.")

    def open_labeling(self, newest: bool = False) -> None:
        """The label screen: tricks of the clips on step 1, one at a time (with ``newest``,
        or when step 1 is empty, the latest recordings are added first)."""
        if self._busy():
            return
        said = ""
        if newest or not self._clips.count():
            folder = self._recordings_folder()
            latest = self._newest_recordings(folder)
            if not latest and not self._clips.count():
                self._label_folder()
                return
            before = self._clips.count()
            self.add_paths(latest)
            count = self._clips.count() - before
            if count and folder is not None:
                newest_ones = "newest recording" if count == 1 else f"{count} newest recordings"
                said = f"Added the {newest_ones} in {folder.name}."
        self._show_labeling(said)

    def _show_labeling(self, added: str) -> None:
        self._label.say_added(added)
        for path in self._label_paths():
            info = self._infos.get(clip_key(path))
            if info is not None:
                self._analysis.add(info)
        self._labeling_since = time.monotonic()
        self._show_page(self.LABEL)
        self._feed_labeling()

    def _label_paths(self) -> list[Path]:
        """The clips on step 1 whose tricks are labelled: a flight's goggle recording
        stands for its camera recording."""
        return without_camera_twins(self.clip_paths())

    def _recordings_folder(self) -> Path | None:
        """The folder clips were last added from. When that is one dated import
        ("2026-11-29 imported ..."), the folder of all imports, so the newest flights are
        found whichever was opened last."""
        folder = self._settings.clip_folder
        if folder is not None and _DATED.match(folder.name) and folder.is_dir():
            return folder.parent
        return folder

    def _newest_recordings(self, folder: Path | None) -> list[Path]:
        """The latest recordings in ``folder`` or the folders inside it, to label when no
        clips are on step 1; none when it is gone."""
        if folder is None or not folder.is_dir():
            return []
        try:  # the folder itself and the folders in it (one per import)
            folders = [folder, *(p for p in folder.iterdir() if p.is_dir())]
            found = sorted(video_files(folders), key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            return []
        return without_camera_twins(found)[:LABEL_RECORDINGS]

    def _feed_labeling(self) -> None:
        """Give the label screen the tricks of every clip analysed since last time."""
        waiting = False
        for path in self._label_paths():
            key = clip_key(path)
            state = self._analysis.state(key)
            if state is None or not state.finished:
                waiting = waiting or key not in self._unreadable
                continue
            if key in self._labelled_clips or state.result is None:
                continue
            self._labelled_clips.add(key)
            clip = state.result.clip
            if clip is None or clip.cuts is None:
                continue
            run = score_combos(clip.cuts.signals, clip.cuts.usable)
            self._label.add_tricks(
                state.info, turns_of(run), [t for c in run.combos for t in c.tricks]
            )
        self._label.set_waiting(waiting, *self._analysis_status(self._labeling_since))

    def _analysis_status(self, since: float) -> tuple[float, str]:
        """The share of the clips analysed and a line on it for a waiting screen: what is
        running, how many clips are done, and the time left once it can be told."""
        share, doing = self._analysed_share()
        paths = self.clip_paths()
        done = sum(
            1
            for p in paths
            if ((s := self._analysis.state(clip_key(p))) is not None and s.finished)
            or clip_key(p) in self._unreadable
        )
        left = time_left(time.monotonic() - since, share)
        text = f"{doing}   {done} of {len(paths)} done   {share:.0%}"
        return share, f"{text}   {left}" if left else text

    def _choose_folder(self) -> None:
        self._add_chosen(self._pick_folder())

    def _pick_folder(self) -> list[Path]:
        start = str(self._settings.clip_folder or "")
        name = QFileDialog.getExistingDirectory(self, "Add the clips in a folder", start)
        if not name:
            return []
        self._settings.clip_folder = Path(name)
        return [Path(name)]

    def _clear_clips(self) -> bool:
        if self._busy() or self._keeps_montage():
            return False
        self._clips.clear()
        self._clips_changed()
        self._show_page(self.CLIPS)
        return True

    def _remove_clips(self) -> None:
        if self._busy() or not self._clips.selectedItems() or self._keeps_montage():
            return
        for item in self._clips.selectedItems():
            self._clips.takeItem(self._clips.row(item))
        self._clips_changed()

    def _new_montage(self) -> None:
        if self._clear_clips():
            self._montage_done = None
            self._refresh_steps()

    def _edited(self) -> bool:
        """Whether the pilot changed the montage or its lines, or the music, since they
        were made or last exported."""
        if self._plan is None:
            return False
        lists = (self._montage_shots, self._line_shots)
        changed = any(shots is not None and shots.edited for shots in lists)
        return changed or self._review.music != self._saved_music

    def _keeps_montage(self) -> bool:
        """Asked before anything that starts the montage again: True when there are edits
        and the pilot would rather keep them."""
        return self._edited() and keep_montage(self)

    def _clips_moved(self) -> None:
        """A clip was dragged to another place in the list."""
        if self._edited():
            self._order_moved.start()  # asks once the drag, which may be of several, is over
        else:
            self._clips_changed()

    def _ask_about_order(self) -> None:
        if not self._keeps_montage():
            self._clips_changed()
            return
        items = {}
        while self._clips.count():
            item = self._clips.takeItem(0)
            items[Path(item.data(PATH))] = item
        for path in self._clip_order:
            self._clips.addItem(items[path])
        self._refresh_clips()

    def _clips_changed(self) -> None:
        self._say_on_clips("")  # it was about the clips as they were
        self._forward_pages.clear()
        if self._plan is not None:
            self._plan = None
            self._shots = self._montage_shots = self._line_shots = None
            self._lines, self._lines_mode = (), False
            self._set_notes(())
            self._clip_notes.clear()
            self._review.set_montage((), None)
            if self._edit_page in (self.REVIEW, self.DONE):
                self._edit_page = self.CLIPS  # there is nothing to go back to
        self._refresh()

    def _show_source(self, item: QListWidgetItem, path: Path) -> None:
        """The kind of recording on a clip's card, with why as its tooltip; nothing before
        the clip is analysed."""
        state = self._analysis.state(path)
        source = state.source if state is not None else None
        found = self._analysis.found(path)
        label = None
        if source is not None:
            label = f"{source.kind.label} (set)" if source.forced else source.kind.label
        item.setData(SOURCE, label)
        item.setData(FOUND, found.kind.label if found is not None else None)
        item.setData(CHOICE, self._analysis.choice(path))
        tip = str(item.data(BASE_TIP) or path)
        if item.data(REASON) and item.data(REASON) not in tip:
            tip = f"{tip}\n{item.data(REASON)}"
        if source is not None:
            tip = f"{tip}\n{source.kind.label}: {source.reason}"
        item.setToolTip(tip)

    def _set_clip_source(self, path: str, choice: str) -> None:
        """The card's menu: analyse this clip again with its kind of recording named
        (or found out again), leaving the other clips alone."""
        if self._busy() or choice == self._analysis.choice(Path(path)):
            return
        state = self._analysis.state(Path(path))
        if state is None or not state.finished or self._keeps_montage():
            return
        self._analysis.set_source(Path(path), choice)
        self._clips_changed()  # the shots found before no longer match this clip
        self._rate.drop_clip(Path(path))
        self._label.drop_clip(Path(path))
        self._labelled_clips.discard(clip_key(Path(path)))
        self._rated_clips.discard(clip_key(Path(path)))  # its new shots go to the Rate page
        self._refresh_clips()

    def _mirror_clips(self) -> None:
        """The progress screen's list shows the same clips, cards and progress."""
        target = self._work_clips
        if target.count() != self._clips.count():
            target.clear()
            for _ in range(self._clips.count()):
                target.addItem(QListWidgetItem())
        for i in range(self._clips.count()):
            source, mirror = self._clips.item(i), target.item(i)
            for role in (PATH, DETAILS, STATUS, SHARE, PROBLEM, THUMB, REASON):
                mirror.setData(role, source.data(role))
        rows = min(max(1, target.count()), 9)  # taller lists scroll
        target.setFixedHeight(rows * target.card.height + 4)

    def _annotate_clips(self, plan: MontagePlan) -> None:
        """Show what each clip gave: its usable length and shots, or why it gave none."""
        used = {clip.index: clip for clip in plan.clips}
        shots = {index: sum(1 for s in plan.shots if s.clip == index) for index in used}
        self._clip_notes.clear()
        for index, info in enumerate(plan.infos):
            if index not in used:
                continue  # its card says why
            notes = [plain(n) for n in plan.warnings if n.startswith(info.path.name)]
            usable = clock_short(used[index].analysed_duration)
            self._clip_notes[clip_key(info.path)] = (
                f"{usable} flying   {plural(shots[index], 'shot')}"
            )
            for item in self._clip_items(info.path):
                item.setData(BASE_TIP, "\n".join([str(info.path), *notes]))
        self._refresh_clips()

    def _set_notes(self, notes: Sequence[str]) -> None:
        for note in notes:
            log.info("note: %s", note)
        self._notes = tuple(dict.fromkeys(plain(note) for note in notes))
        self._notes_button.setText(f"Notes ({len(self._notes)})")
        self._notes_button.setVisible(bool(self._notes))

    def _show_notes(self) -> None:
        QMessageBox.information(self, "Notes", "\n\n".join(self._notes))

    # ----- finding shots -----

    def _say_on_clips(self, text: str, notes: Sequence[str] = ()) -> None:
        """Show ``text`` above the clip list (empty: hide it), with the first ``notes``."""
        shown = list(notes[:3])
        if len(notes) > len(shown):
            shown.append(f"...and {len(notes) - len(shown)} more (hover a clip for its own).")
        for message in (self._clips_message, self._empty_message):
            message.setText("\n".join([text, *shown]) if text else "")
            message.setVisible(bool(text))

    def _find_shots(self) -> None:
        """Wait for the clips' background analysis to finish, then pick the shots."""
        if not self._clips.count() or self._busy() or self._keeps_montage():
            return
        self._say_on_clips("")
        self._analysis.retry_failed()
        for path in self.clip_paths():
            info = self._infos.get(clip_key(path))
            if info is not None:
                self._analysis.add(info)  # again after a cancel; no-op when done or running
        log.info("finding shots in %d clips", self._clips.count())
        self._task_page = self.CLIPS
        self._finding = (time.monotonic(), self._analysed_share()[0])
        self._show_work("Finding the best shots")
        self._analysis_changed()

    def _open_rating(self) -> None:
        """The rating screen: shots of the clips on step 1, one at a time, no montage."""
        if self._busy():
            return
        if not self._clips.count():
            self._rate_folder()
            return
        for path in self.clip_paths():
            info = self._infos.get(clip_key(path))
            if info is not None:
                self._analysis.add(info)
        self._rating_since = time.monotonic()
        self._show_page(self.RATE)
        self._feed_rating()

    def _feed_rating(self) -> None:
        """Give the rating screen the shots of every clip analysed since last time."""
        waiting = False
        for path in self.clip_paths():
            key = clip_key(path)
            state = self._analysis.state(key)
            if state is None or not state.finished:
                waiting = waiting or key not in self._unreadable
                continue
            if key in self._rated_clips or state.result is None:
                continue
            self._rated_clips.add(key)
            result = state.result.moved_to(0)
            shots = pick_shots(result.candidates, 1, PipelineConfig().montage)
            self._rate.add_shots(state.info, list(shots))
        self._rate.set_waiting(waiting, *self._analysis_status(self._rating_since))

    def _analysed_share(self) -> tuple[float, str]:
        """Share of the clips' footage analysed so far (by length), and what is going on."""
        total = done = 0.0
        running = waiting = 0
        for path in self.clip_paths():
            key = clip_key(path)
            info = self._infos.get(key)
            weight = (info.duration or 60.0) if info is not None else 60.0
            total += weight
            state = self._analysis.state(key)
            if key in self._unreadable or (state is not None and state.finished):
                done += weight
            elif state is not None:
                done += weight * state.share
                running += state.started
                waiting += not state.started
            else:
                waiting += 1
        if running:
            text = f"Analysing {plural(running, 'clip')} at a time"
            if waiting:
                text += f", {waiting} waiting"
        elif waiting:
            text = "Reading the clips"
        else:
            text = "Picking the shots"
        return (done / total if total else 1.0), text

    def _analysis_changed(self) -> None:
        if self._import is not None and self._import.waiting:
            self._score_import()
        if self._pages.currentIndex() == self.LABEL:
            self._feed_labeling()
            return
        if self._pages.currentIndex() == self.RATE:
            self._feed_rating()  # the clip cards are not on screen: keep the player smooth
            return
        self._refresh_clips()
        if self._finding is None:
            return
        share, text = self._analysed_share()
        started, share_then = self._finding
        progress = (share - share_then) / max(1e-9, 1 - share_then)
        self._show_progress(text, share, time_left(time.monotonic() - started, progress))
        if share >= 1.0:
            self._finish_finding()

    def _finish_finding(self) -> None:
        infos: list[MediaInfo] = []
        results = []
        warnings: dict[int, list[str]] = {}
        for path in self.clip_paths():
            key = clip_key(path)
            if key in self._unreadable:
                warnings[-1] = [*warnings.get(-1, []), f"{path.name}: {self._unreadable[key]}"]
                continue
            state = self._analysis.state(key)
            if state is None or not state.finished:
                return  # not ready after all (e.g. added again after a cancel)
            index = len(infos)
            infos.append(state.info)
            if state.result is not None:
                results.append(state.result.moved_to(index))
            else:
                warnings[index] = [f"{path.name}: could not be analysed ({state.error})"]
        config = PipelineConfig().montage  # every distinct shot; no target length
        plan = combine_clips(infos, results, config, warnings)
        self._end_finding()
        # The taste is always learned (ratings and edits); the setting only leaves out shots.
        min_stars = self._settings.min_stars if self._settings.learn_taste else 1
        ratings = self._review.ratings
        if not plan.shots or not scenery.available():
            self._plan_ready(keep_rated(self._tools, plan, min_stars=min_stars, ratings=ratings))
            return
        tools, cache = self._tools, self._cache_dir

        def work(progress: Progress) -> object:
            progress("Rating the shots", 0.0)
            return keep_rated(
                tools,
                plan,
                min_stars=min_stars,
                cache_dir=cache,
                ratings=ratings,
                progress=progress,
            )

        self._run(work, self._plan_ready, self.CLIPS, "Finding the best shots")

    def _end_finding(self) -> None:
        self._finding = None
        self._dot.set_busy(False)
        self._refresh_buttons()
        self._refresh_steps()

    def _plan_ready(self, result: object) -> None:
        if not isinstance(result, MontagePlan):
            raise TypeError(f"expected a MontagePlan, got {type(result).__name__}")
        self._plan = result
        self._clip_order = self.clip_paths()
        self._saved_music = self._review.music
        self._save_scores(result.clips)
        durations = {clip.index: clip.analysed_duration for clip in result.clips}
        cuts = {clip.index: clip.cuts for clip in result.clips if clip.cuts is not None}
        self._montage_shots = ShotList(result.shots, result.candidates, durations, cuts)
        self._shots = self._montage_shots
        self._lines_mode = False
        self._lines, self._line_shots = lines_montage(result.clips, PipelineConfig().lines)
        self._output, self._force = None, False
        self._annotate_clips(result)
        self._set_notes(result.warnings)
        self._last_summary = (
            f"Picked from {result.footage_duration / 60:.0f} min of usable flying in "
            f"{plural(len(result.clips), 'clip')}."
        )
        if result.left_out:
            self._last_summary += (
                f" Left out {plural(len(result.left_out), 'shot')} rated below "
                f"{self._settings.min_stars}★; Add a shot brings them back."
            )
        self._review.set_montage(result.infos, self._shots, self._last_summary)
        self._refresh()
        if result.shots:
            self._show_page(self.REVIEW)
        else:
            self._show_page(self.CLIPS)
            self._say_on_clips("No flip, spin or close pass was found in these clips.", self._notes)

    # ----- shots -----

    def _choose_mode(self, lines: bool) -> None:
        """The Montage | Longest lines tabs: show the other list of the same analysis."""
        if self._plan is None or self._busy() or lines == self._lines_mode:
            return
        self._lines_mode = lines
        self._shots = self._line_shots if lines else self._montage_shots
        self._output, self._force = None, False  # the automatic name differs by mode
        if lines:
            recordings = len({line.clip for line in self._lines})
            summary = f"From {plural(recordings, 'recording')}, each line played whole."
            self._review.set_montage(
                self._plan.infos,
                self._shots,
                summary,
                lines=self._lines,
                no_lines=no_lines_message(PipelineConfig().lines),
            )
        else:
            self._review.set_montage(self._plan.infos, self._shots, self._last_summary)
        self._refresh()
        self._review.activate()

    def _refresh(self) -> None:
        """Bring every screen up to date."""
        if self._plan is None and self._on_review():
            self._show_page(self.CLIPS)
        clips = self._clips.count()
        self._clip_stack.setCurrentIndex(1 if clips else 0)
        self._clips_bar.setVisible(bool(clips))
        self._refresh_clips()
        self._refresh_output()
        self._refresh_buttons()
        self._refresh_steps()

    def _on_review(self) -> bool:
        return self._pages.currentIndex() == self.REVIEW

    def _reviewable(self) -> bool:
        """Whether Review has anything to show, or to bring back with Undo."""
        lists = (self._montage_shots, self._line_shots)
        return bool(self._current_shots()) or any(
            shots is not None and (shots.shots or shots.can_undo) for shots in lists
        )

    def _current_shots(self) -> tuple[Shot, ...]:
        return self._shots.shots if self._shots is not None else ()

    def _refresh_buttons(self) -> None:
        busy = self._busy()
        self._find.setEnabled(self._clips.count() > 0 and not busy)
        self._export.setEnabled(bool(self._current_shots()) and not busy)
        drag = (
            QAbstractItemView.DragDropMode.NoDragDrop
            if busy
            else QAbstractItemView.DragDropMode.InternalMove
        )
        self._clips.setDragDropMode(drag)
        self._refresh_controls()

    def _review_changed(self) -> None:
        """An edit on the review page."""
        self._refresh()
        self._refresh_buttons()
        self._refresh_steps()

    def _undo(self) -> None:
        if self._on_review() and not self._busy():
            self._review.undo()

    # ----- export -----

    def _suffix(self) -> str:
        """The mark on the file name: a montage of lines is named differently."""
        return LINES_SUFFIX if self._lines_mode else MONTAGE_SUFFIX

    def _default_output(self) -> Path | None:
        if self._plan is None or not self._plan.infos:
            return None
        first = self._plan.infos[0].path
        sources = [info.path for info in self._plan.infos]
        videos = videos_folder(self._product.name)
        folder = default_output_folder(self._settings.output_folder, sources, videos)
        try:
            return default_output_path(folder / first.name, self._suffix())
        except FPVEditError:
            return None

    def _has_sound(self, shots: Sequence[Shot]) -> bool:
        """Whether any of the recordings ``shots`` are rendered from has sound."""
        if self._plan is None:
            return False
        shown = shown_from_camera(self._plan.clips, shots, self._plan.pairs)
        return any(self._plan.infos[shot.clip].audio is not None for shot in shown)

    def _refresh_output(self) -> None:
        output = self._output or self._default_output()
        text = f"Saves to  {output}" if output else ""
        metrics = self._output_label.fontMetrics()
        self._output_label.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, 560))
        tip = f"{output}\nYou can change it when you click Export." if output else ""
        self._output_label.setToolTip(tip)

    def _start_render(self) -> None:
        """Ask where and how (the export window), then render."""
        if self._plan is None or self._shots is None or self._busy():
            return
        default = self._output or self._default_output()
        if default is None:
            QMessageBox.warning(self, "Cannot export", "No place to save the montage was found.")
            return
        music = self._review.music
        total = sum(shot.duration for shot in self._shots.shots)
        fit = describe_music(music, total, self._has_sound(self._shots.shots))
        default.parent.mkdir(parents=True, exist_ok=True)  # the Videos\FPVEdit folder
        dialog = ExportDialog(
            default,
            self._settings,
            fit,
            self,
            duration=total,
            remember=lambda f: not is_removable(f),
            combo_sounds=len(self._streak_sounds()),
            has_music=bool(music),
        )
        if not dialog.exec() or dialog.choice is None:
            return
        choice = dialog.choice
        self._output, self._force = choice.path, choice.replace
        self._open_after = choice.open_folder
        self._refresh_output()
        plan, shots = self._plan, self._shots.shots
        tools, force, vertical = self._tools, self._force, choice.vertical
        device = self._settings.encoder
        score_overlay = choice.score_overlay
        sounds = self._streak_sounds()
        try:
            final = resolve_output_path(
                [info.path for info in plan.infos],
                self._output or self._default_output(),
                force,
                suffix=self._suffix(),
            )
        except FPVEditError as exc:
            QMessageBox.warning(self, "Cannot export", str(exc))
            return

        learned = self._review.ratings.learned()

        def work(progress: Progress) -> object:
            started = time.monotonic()
            progress("Checking for NVIDIA GPU encoding", 0.0)
            choices = encoders(tools, device, EncodeConfig())
            log.info("rendering %d shots to %s", len(shots), final)
            length, used = with_fallback(
                choices,
                lambda encode: render_montage(
                    tools,
                    plan.clips,
                    shots,
                    final,
                    force=force,
                    encode=encode,
                    progress=progress,
                    music=music,
                    vertical=vertical,
                    score_overlay=score_overlay,
                    pairs=plan.pairs,
                    sounds=sounds,
                    learned=learned,
                ),
            )
            where = "the GPU (NVENC)" if used == NVENC else "the CPU"
            if used != choices[0]:
                where += " (GPU encoding failed, so the CPU was used)"
            return final, length, time.monotonic() - started, where

        self._run(work, self._rendered, self.REVIEW, "Exporting your montage")

    def _rendered(self, result: object) -> None:
        if not isinstance(result, tuple):
            raise TypeError(f"expected the render result, got {type(result).__name__}")
        final, length, elapsed, where = result
        self._output, self._force = None, False
        self._review.note_exported()
        if self._shots is not None:
            self._shots.note_saved()
        self._saved_music = self._review.music
        text = (
            f"Your montage is ready: {timecode(length)} long, "
            f"{plural(len(self._current_shots()), 'line' if self._lines_mode else 'shot')}. "
            f"Made on {where} in {elapsed:.0f} s and checked frame by frame."
        )
        self._montage_done = Finished(final, text, self.REVIEW)
        self._refresh()
        self._show_done(self._montage_done)
        if self._open_after:
            self._show_output()

    def _open_output(self) -> None:
        if self._finished is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._finished.path)))

    def _show_output(self) -> None:
        if self._finished is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._finished.path.parent)))

    def _apply_theme(self, name: str) -> None:
        palette = theme.THEMES.get(name, theme.DARK)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            theme.apply(app, palette, self._fonts)
        for clips in (self._clips, self._work_clips):
            clips.card.set_theme(palette, self._fonts)
            clips.viewport().update()
        self._mark.set_palette(palette)
        self._logo.set_colour(palette.text, self._product.brand.colour(palette))
        self._home.set_palette(palette)
        for mode in self._modes.values():
            if isinstance(mode, ModuleTab):
                mode.set_palette(palette)
        if isinstance(self._menu_button, SandwichButton):
            self._menu_button.set_colour(palette.muted)
        self._theme_action.setText("Light mode" if palette is theme.DARK else "Dark mode")
        self._title.set_colour(palette.text)
        self._dot.set_colours(palette.muted, palette.accent)
        self._review.set_theme(palette, self._fonts)
        if self._pilot is not None:
            self._pilot.set_palette(palette)
        self._theme_button.setText("Light" if palette is theme.DARK else "Dark")
        self._settings.theme = palette.name

    def _toggle_theme(self) -> None:
        self._apply_theme("light" if self._settings.theme == "dark" else "dark")

    # ----- background work -----

    def _busy(self) -> bool:
        return self._task is not None or self._finding is not None

    def _run(
        self,
        work: Callable[[Progress], object],
        done: Callable[[object], None],
        back_to: int,
        title: str,
    ) -> None:
        task = Task(work, self)
        task.progressed.connect(self._progressed)
        task.succeeded.connect(done)
        task.failed.connect(self._failed)
        task.finished.connect(self._task_finished)
        self._task = task
        self._task_page = back_to
        self._show_work(title)
        task.start()

    def _show_work(self, title: str) -> None:
        finding = self._finding is not None
        self._work_clips_box.setVisible(finding)
        self._work_title.setText(title)
        self._work_hint.setText("")
        self._show_progress("Starting…", 0.0, "")
        self._dot.set_busy(True)
        self._cancel.setEnabled(True)
        self._review.deactivate()
        self._pages.setCurrentIndex(self.WORK)
        self._refresh_buttons()
        self._refresh_steps()

    def _show_progress(self, text: str, share: float, left: str) -> None:
        self._progress.setValue(round(1000 * share))
        self._percent.setText(f"{share:.0%}")
        self._work_status.setText(text)
        self._work_left.setText(left)

    def _progressed(self, text: str, share: float) -> None:
        left = time_left(time.monotonic() - self._task.started_at, share) if self._task else ""
        self._show_progress(text, share, left)

    def _failed(self, message: str) -> None:
        self._show_page(self._task_page)
        if message != "Cancelled.":
            QMessageBox.warning(self, "Something went wrong", failure(message))

    def _task_finished(self) -> None:
        if self._task is not None:
            self._task.deleteLater()
        self._task = None
        self._dot.set_busy(False)
        self._refresh_buttons()
        self._refresh_steps()

    def _cancel_task(self) -> None:
        if self._finding is not None:
            self._analysis.cancel()
            self._end_finding()
            self._show_page(self._task_page)
            return
        if self._task is not None:
            self._task.cancel()
            self._cancel.setEnabled(False)
            self._work_status.setText("Stopping…")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._busy() and not self._closing_anahd:  # else it was answered already
            answer = QMessageBox.question(
                self, "Stop and quit?", f"{self._product.name} is still working. Stop and quit?"
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self._anahd.running:
            # AnaHD asks first if it is cleaning; this window closes once AnaHD has.
            self._closing_anahd = True
            self._forget_close.start()
            self._anahd.request_close()
            event.ignore()
            return
        task = self._task  # it may end, and be forgotten, while the events are handled
        if task is not None:
            task.cancel()
            QApplication.processEvents()
            task.wait()
        QApplication.instance().removeEventFilter(self)  # type: ignore[union-attr]
        self._settings.geometry = self.saveGeometry()
        self._analysis.shutdown()
        self._reader.stop()
        self._review.shutdown()
        super().closeEvent(event)

    def _close_cancelled(self) -> None:
        self._closing_anahd = False
        self._forget_close.stop()

    def _anahd_stopped(self) -> None:
        if self._closing_anahd:
            self.close()

    # ----- menu -----

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self._settings, self._cache_dir, self, self._review.ratings)
        dialog.exec()  # ratings may have been cleared even if it was cancelled
        self._score_import()  # scoring may have been turned on or off
        self._show_sounds()  # and so may the combo sounds
        self._review.refresh()  # the open shot shows its rating and name

    def _open_data(self) -> None:
        base = data_folder(self._product.name)
        if base is not None:
            base.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(base)))

    def _open_log(self) -> None:
        if self._log_file is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._log_file.parent)))
        else:
            QMessageBox.information(self, "Log folder", "The log could not be created.")

    def _report_bug(self) -> None:
        self._open_form(bug_url(self._product.name, self._product.version))

    def _request_feature(self) -> None:
        self._open_form(request_url())

    def _open_form(self, url: str) -> None:
        if not QDesktopServices.openUrl(QUrl(url)):
            page = url.partition("?")[0]
            QMessageBox.information(
                self, "GitHub", f"The browser could not be opened. The page is {page}"
            )

    def _about(self) -> None:
        try:
            version = run_tool([self._tools.ffmpeg, "-version"], action="ffmpeg -version")
            first = version.stdout.splitlines()[0] if version.stdout else ""
        except FPVEditError:
            first = ""
        name = self._product.name
        what = ABOUT_ALL if self._product.modes else ABOUT_MONTAGE
        QMessageBox.about(
            self, f"About {name}", about_text(first, name, self._product.version, what)
        )


def videos_folder(name: str) -> Path:
    """The app's folder in the user's Videos folder (made when it is first needed)."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation)
    return (Path(base) if base else Path.home() / "Videos") / name


def open_history(name: str) -> FlightHistory | None:
    """The pilot's saved scores; without a usable data folder the Pilot page is left out."""
    base = data_folder(name)
    if base is None:
        return None
    try:
        base.mkdir(parents=True, exist_ok=True)
        return FlightHistory(base / HISTORY_FILE, names_file=base / NAMES_FILE)
    except (OSError, sqlite3.Error) as error:
        logging.getLogger("fpvedit.app").warning("could not open flight scores: %s", error)
        return None


def data_folder(name: str) -> Path | None:
    r"""Where the app called ``name`` keeps ratings, saved measurements and logs:
    %LOCALAPPDATA%\<name> on Windows, ~/.local/share/<name> on Linux, and the app's own
    folder when it comes from the Microsoft Store."""
    root = storeapp.data_root()
    return root / name if root is not None else installed_data_folder(name)


def installed_data_folder(name: str) -> Path | None:
    """The data folder of the app called ``name`` when it was not installed from the Store."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
    return Path(base) / name if base else None


def cache_folder(name: str) -> Path | None:
    base = data_folder(name)
    return base / "measurements" if base else None


def ffmpeg_folders(settings: AppSettings) -> list[Path]:
    """The FFmpeg folder the user chose, looked in before PATH (a copy shipped with the
    standalone app is found by `find_tools` first anyway)."""
    folder = settings.ffmpeg_folder
    return [folder] if folder is not None and folder.is_dir() else []


def use_folders_first(folders: Sequence[Path]) -> None:
    """Put ``folders`` at the front of this process's PATH (for FFmpeg)."""
    if folders:
        rest = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join([*(str(f) for f in folders), rest])


def locate_tools(settings: AppSettings, name: str) -> Tools | None:
    """FFmpeg, asking the user where it is until it is found or they give up."""
    use_folders_first(ffmpeg_folders(settings))
    while True:
        try:
            return find_tools()
        except FPVEditError as exc:
            log.warning("FFmpeg not found: %s", exc)
            folder = ask_for_ffmpeg(None, name)
            if folder is None:
                return None
            settings.ffmpeg_folder = folder
            use_folders_first([folder])


def carry_over(product: Product, settings: QSettings) -> str:
    """okFPV's first start copies what the pilot has in FPVEdit; the Store's okFPV rather copies
    an okFPV installed from GitHub, if there is one. Returns a line for the log."""
    target = data_folder(product.name)
    if product == FPVEDIT or target is None:
        return ""
    earlier = (OKFPV, FPVEDIT) if storeapp.data_root() is not None else (FPVEDIT,)
    for app in earlier:
        source = installed_data_folder(app.name)
        if source is None:
            continue
        try:
            copied = bring_data(source, target)
        except (OSError, sqlite3.Error) as error:
            return f"could not copy {app.name}'s ratings and scores: {error}"
        if copied:
            bring_settings(installed_settings(app.name), settings, videos_folder(app.name))
            return f"first start: copied {app.name}'s ratings, scores and settings"
    return ""


def installed_settings(name: str) -> QSettings:
    """The settings of the app called ``name`` when it was not installed from the Store."""
    return QSettings(name, name)


def run(
    argv: Sequence[str],
    product: Product = FPVEDIT,
    started: Callable[[], None] = lambda: None,
) -> int:
    """Open the app and stay until it closes; ``started`` is called once the window shows."""
    packaged = storeapp.package_family() is not None
    if sys.platform == "win32" and not packaged:  # Windows names a Store app itself
        # Its own taskbar entry and icon, not those of the Python that runs it from source.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(product.app_id)
    app = QApplication(list(argv))
    # Settings need an organisation name to be stored at all (without one, Qt keeps them
    # only until the app closes): HKEY_CURRENT_USER\Software\<name> on Windows.
    app.setOrganizationName(product.name)
    app.setApplicationName(product.name)
    app.setApplicationDisplayName(product.name)
    app.setApplicationVersion(product.version)
    app.setWindowIcon(app_icon(product.brand))
    storeapp.settle_in()
    carried = carry_over(product, QSettings())
    base = data_folder(product.name)
    log_file = start_logging(base / "logs") if base else None
    log.info("%s %s starting", product.name, product.version)
    if carried:
        log.info("%s", carried)
    settings = AppSettings()
    theme.apply(app, theme.THEMES.get(settings.theme, theme.DARK), theme.load_fonts())
    tools = locate_tools(settings, product.name)
    if tools is None:
        return 1
    window = MainWindow(tools, cache_folder(product.name), settings, log_file, product)
    label = LABEL_ARG in argv[1:]  # open straight on the label screen
    window.add_paths([Path(arg) for arg in argv[1:] if arg != LABEL_ARG])
    if not packaged:
        set_window_identity(int(window.winId()), product.brand, product.app_id)
    window.show()
    if label:
        window.open_labeling(newest=True)
    started()
    return app.exec()
