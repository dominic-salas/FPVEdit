"""Step 3: the montage as a player with a timeline, and editing one shot at a time.

The player plays the whole montage, shot after shot, and the timeline under it shows
which recording each shot comes from. Clicking a shot on the timeline jumps there and
opens it in the side panel (trim, swap, remove, or loop just that shot); dragging a shot
moves it. Every edit goes through `ShotList`, so it can be undone.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import queue
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QCloseEvent, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fpvedit.app import theme
from fpvedit.app.frames import grab_frame
from fpvedit.app.homepage import FPVEDIT
from fpvedit.app.model import (
    ShotList,
    drop_position,
    locate,
    montage_time,
    rating,
    shot_starts,
)
from fpvedit.app.music import MusicPreview
from fpvedit.app.myratings import MyRatings
from fpvedit.app.preview import PREVIEW_HEIGHT, PreviewView, Segment
from fpvedit.app.settings import AppSettings
from fpvedit.app.timeline import Block, Timeline, clip_colour, rating_colour, stars_text
from fpvedit.app.widgets import Caption, SeekSlider, button, plural, scrolling, timecode
from fpvedit.errors import FPVEditError
from fpvedit.lines import Line, LineEnd
from fpvedit.media import MUSIC_SUFFIXES, AudioFile, MediaInfo, Tools, probe_audio
from fpvedit.montage import Moment, MomentKind, Shot
from fpvedit.trickbook import PICKS

THUMB_HEIGHT = 144  # grabbed once, drawn at timeline, list and panel sizes
TRIM_STEPS = (-0.5, 0.5)
SEARCH_STEP_S = 5.0  # what Left and Right move in a searched recording
SIDE_WIDTH = 360
FULL_SCREEN_HEIGHT = 720  # decoded picture height in full screen
# The controls under the player: a key (coloured like the button it matches) and what
# it does. Colours are the same in both themes and readable on both backgrounds.
HINTS = (
    # Kept apart from the recording colours of the timeline (`timeline.CLIP_COLOURS`).
    ("Click", "Edit a shot", "#f2f2f2"),
    ("Drag", "Move a shot", "#ffd166"),
    ("Space", "Play / pause", "#2ee6a8"),
    ("F", "Full screen", "#ff5fa2"),
    ("1-5", "Your rating", "#8fb8ff"),
    ("Ctrl+Z", "Undo", "#9a9a9a"),
)
PLAY_COLOUR = HINTS[2][2]
FULL_SCREEN_COLOUR = HINTS[3][2]


log = logging.getLogger("fpvedit.app")


class HintBar(QWidget):
    """Key chips with their action, e.g. [Space] Play / pause."""

    def __init__(self) -> None:
        super().__init__()
        self._actions: list[tuple[QLabel, str]] = []
        self._rating: list[QWidget] = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for key, action, colour in HINTS:
            chip = QLabel(key)
            chip.setStyleSheet(
                f"background: {colour}; color: #0a0a0a; border-radius: 3px; padding: 1px 6px;"
                "font-weight: 600; border: 1px solid rgba(0, 0, 0, 0.35);"
            )
            chip.setProperty("role", "caption")
            row.addWidget(chip)
            text = QLabel(action)  # in the theme's own text colour, readable on both
            text.setProperty("role", "caption")
            row.addWidget(text)
            row.addSpacing(10)
            self._actions.append((text, action))
            if key == "1-5":
                self._rating += [chip, text]

    def use_lines(self, lines: bool) -> None:
        """Longest lines: the hints say "line", and lines are not rated."""
        for text, action in self._actions:
            text.setText(action.replace("shot", "line") if lines else action)
        for widget in self._rating:
            widget.setVisible(not lines)


class ModeTabs(QWidget):
    """Montage | Longest lines as text tabs; the chosen one is underlined in the module colour."""

    chosen = Signal(bool)  # True: Longest lines

    def __init__(self) -> None:
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(22)
        self._tabs: list[QPushButton] = []
        for lines, text in ((False, "Montage"), (True, "Longest lines")):
            tab = QPushButton(text)
            tab.setFlat(True)
            tab.setCursor(Qt.CursorShape.PointingHandCursor)
            tab.setToolTip(
                "The best shots of every recording"
                if not lines
                else "The longest runs of flying in every recording, each played whole"
            )
            tab.clicked.connect(functools.partial(self.chosen.emit, lines))
            row.addWidget(tab)
            self._tabs.append(tab)
        row.addStretch(1)
        self._lines = False
        self._palette = theme.DARK
        self._style()

    def set_lines(self, lines: bool) -> None:
        self._lines = lines
        self._style()

    def set_palette(self, palette: theme.Palette) -> None:
        self._palette = palette
        self._style()

    def _style(self) -> None:
        green = FPVEDIT.colour(self._palette)
        for lines, tab in enumerate(self._tabs):
            on = bool(lines) == self._lines
            tab.setStyleSheet(
                "QPushButton { background: transparent; border: none; padding: 4px 0;"
                f" border-bottom: 2px solid {green if on else 'transparent'};"
                f" color: {green if on else self._palette.muted}; font-weight: 600; }}"
                f"QPushButton:hover {{ color: {green}; }}"
            )


# How a line ended, tinted for the dark and the light theme.
END_COLOURS = {
    LineEnd.CRASH: (theme.DARK.error, theme.LIGHT.error),
    LineEnd.LANDED: (FPVEDIT.on_dark, FPVEDIT.on_light),
    LineEnd.LULL: ("#ffd166", "#a86500"),
    LineEnd.RECORDING_END: ("#9a9a9a", "#6e6e6e"),
}


def line_for(shot: Shot, lines: Sequence[Line]) -> Line | None:
    """The line a shot of the lines montage shows (the one it overlaps most)."""
    best, most = None, 0.0
    for line in lines:
        overlap = min(shot.end, line.end) - max(shot.start, line.start)
        if line.clip == shot.clip and overlap > most:
            best, most = line, overlap
    return best


def line_events(shot: Shot, line: Line) -> int:
    """Flips, spins and close passes inside the shot (a trimmed line has fewer)."""
    if not line.moments:
        return line.events
    return sum(1 for m in line.moments if shot.start <= m.time <= shot.end)


def tint(widget: QPushButton, colour: str) -> None:
    """A button outlined in its hint's colour, so the key and the button read as one control.
    The words keep the theme's text colour: bright mint or pink is unreadable on white."""
    widget.setStyleSheet(f"QPushButton {{ border: 2px solid {colour}; }}")


def headline(shot: Shot) -> str:
    """What a shot is, in a few words: only its biggest kind of moment."""
    for kind in (MomentKind.FLIP, MomentKind.SPIN, MomentKind.PROXIMITY):
        top = tuple(m for m in shot.moments if m.kind is kind)
        named = tuple(m for m in top if m.name != kind.value)  # "back flip", not also "flip"
        if top:
            return describe(dataclasses.replace(shot, moments=named or top))
    return describe(shot)


def describe(shot: Shot) -> str:
    counts: dict[str, int] = {}
    for moment in shot.moments:
        counts[moment.name] = counts.get(moment.name, 0) + 1
    names = [
        f"{count} {name}{'es' if name.endswith('ss') else 's'}" if count > 1 else name
        for name, count in counts.items()
    ]
    return ", ".join(names) or "flying"


# Names offered under "Other" for a trick the app named wrong: the trick book's list.
TRICK_NAMES = PICKS


def asked_about(shot: Shot) -> Moment | None:
    """The trick "right name?" asks about: the shot's first flip, roll or spin."""
    return next((m for m in shot.moments if m.kind is MomentKind.FLIP), None)


def label(text: str = "", role: str = "eyebrow") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    return widget


class ThumbnailLoader(QThread):
    """Grabs frames one at a time from a queue of requests."""

    ready = Signal(object, bytes)  # key (path, seconds), PNG

    def __init__(self, tools: Tools, parent: QObject) -> None:
        super().__init__(parent)
        self._tools = tools
        self._requests: queue.Queue[tuple[MediaInfo, float] | None] = queue.Queue()

    def request(self, info: MediaInfo, seconds: float) -> None:
        self._requests.put((info, seconds))

    def stop(self) -> None:
        while not self._requests.empty():  # drop what is still waiting
            try:
                self._requests.get_nowait()
            except queue.Empty:
                break
        self._requests.put(None)
        self.wait()

    def run(self) -> None:
        while (request := self._requests.get()) is not None:
            info, seconds = request
            png = grab_frame(self._tools, info, seconds, THUMB_HEIGHT)
            if png is not None:
                self.ready.emit((info.path, seconds), png)


class FullScreen(QWidget):
    """The player and timeline on their own, full screen; ``closing`` when it goes."""

    closing = Signal()

    def __init__(self, title: str) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle(title)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(32, 24, 32, 20)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.closing.emit()
        super().closeEvent(event)


def describe_music(tracks: Sequence[AudioFile], montage: float, sound: bool) -> str:
    """How the music fits the montage, in one line; without music the exported video keeps
    the recordings' own sound, if any of them has ``sound``. The preview never plays it."""
    if not tracks:
        heard = (
            "The exported video keeps the recordings' own sound; the preview in Review has none."
            if sound
            else "The montage is silent."
        )
        return f"No music. {heard}" if montage else "No music."
    music = sum(track.duration for track in tracks)
    if music > montage + 0.05:
        return f"{timecode(music)} of music, cut and faded out at {timecode(montage)}"
    return f"Music ends at {timecode(music)}; the last {timecode(montage - music)} are silent"


class ReviewPage(QWidget):
    """The review step. ``changed`` fires after every edit of the shots."""

    changed = Signal()
    modeChosen = Signal(bool)  # a tab was clicked: True for Longest lines

    def __init__(
        self,
        tools: Tools,
        settings: AppSettings | None = None,
        parent: QWidget | None = None,
        ratings_file: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._tools = tools
        self._settings = settings or AppSettings()
        self._mine = MyRatings(ratings_file)
        self._music: list[AudioFile] = []
        self._music_preview = MusicPreview(tools)
        self._full_screen: FullScreen | None = None
        self._infos: tuple[MediaInfo, ...] = ()
        self._shots: ShotList | None = None
        self._summary = ""
        self._selected: int | None = None
        self._position = 0.0  # seconds into the montage
        self._mode = "montage"  # or "shot" (one shot looping) or "preview" (a candidate)
        self._alts: list[Shot] = []
        self._lines: tuple[Line, ...] = ()
        self._lines_mode = False
        self._no_lines = ""
        self._choosing: str | None = None  # "swap", "add" or "find" (a missed shot)
        self._find_clips: list[int] = []  # the clips a shot can be marked in
        self._find_at = 0.0  # seconds into the recording being searched
        self._thumbs: dict[tuple[Path, float], QPixmap] = {}
        self._requested: set[tuple[Path, float]] = set()
        self._palette = theme.DARK
        self._loader = ThumbnailLoader(tools, self)
        self._loader.ready.connect(self._thumbnail_ready)
        self._loader.start()
        self.app_name = "FPVEdit"  # the title of the full-screen window
        # Whether these shots have sound; the window knows which are shown from a camera file.
        self.has_sound: Callable[[Sequence[Shot]], bool] = self._recorded_sound
        self._build(tools)

    # ----- layout -----

    def _build(self, tools: Tools) -> None:
        self._video = PreviewView(tools)
        self._video.position.connect(self._playing_at)
        self._video.ended.connect(self._ended)
        self._video.doubleClicked.connect(self.toggle_full_screen)
        self._play = button("▶  Play", self.toggle_play)
        tint(self._play, PLAY_COLOUR)
        self._play.setFixedWidth(96)
        self._time = label(role="data")
        self._now = Caption()
        self._now.setProperty("role", "caption")
        transport = QHBoxLayout()
        transport.setSpacing(12)
        transport.addWidget(self._play)
        transport.addWidget(self._time)
        transport.addWidget(self._now, 1)
        self._full_button = button("⛶  Full screen", self.toggle_full_screen)
        tint(self._full_button, FULL_SCREEN_COLOUR)
        transport.addWidget(self._full_button)
        self._timeline = Timeline()
        self._timeline.picked.connect(self._picked)
        self._timeline.seeked.connect(self._seek)
        self._timeline.scrubbed.connect(self._scrub)
        self._timeline.moved.connect(self._moved)
        self._legend = QLabel()
        self._legend.setProperty("role", "caption")
        self._legend.setTextFormat(Qt.TextFormat.RichText)
        self._legend.setWordWrap(True)
        legend_row = QHBoxLayout()
        self._hints = HintBar()
        legend_row.addWidget(self._hints)
        legend_row.addStretch(1)
        stage = QWidget()
        self._stage = stage
        stage_column = QVBoxLayout(stage)
        stage_column.setContentsMargins(0, 0, 0, 0)
        stage_column.setSpacing(10)
        self._tabs = ModeTabs()
        self._tabs.chosen.connect(self.modeChosen)
        stage_column.addWidget(self._tabs)
        stage_column.addWidget(self._video, 1)
        stage_column.addLayout(transport)
        stage_column.addWidget(self._timeline)
        stage_column.addLayout(legend_row)

        self._side = QStackedWidget()
        self._side.addWidget(scrolling(self._build_overview()))
        self._side.addWidget(self._build_editor())
        self._side.addWidget(self._build_chooser())
        self._side.addWidget(self._build_finder())
        self._message = label()  # above whichever panel is open
        self._message.setWordWrap(True)
        self._message.hide()
        side = QWidget()
        side.setFixedWidth(SIDE_WIDTH)
        side_column = QVBoxLayout(side)
        side_column.setContentsMargins(0, 0, 0, 0)
        side_column.setSpacing(12)
        side_column.addWidget(self._message)
        side_column.addWidget(self._side, 1)

        body = QHBoxLayout()
        self._body = body
        body.setSpacing(28)
        body.addWidget(stage, 1)
        body.addWidget(side)

        self._heading_summary = label(role="muted")
        self._heading_summary.setWordWrap(True)
        column = QVBoxLayout(self)
        column.setContentsMargins(40, 28, 40, 16)
        column.setSpacing(6)
        self._heading = label("Review your montage", "heading")
        column.addWidget(self._heading)
        column.addWidget(self._heading_summary)
        column.addSpacing(14)
        column.addLayout(body, 1)

        self._add_shortcuts(self)
        delete = QShortcut(QKeySequence.StandardKey.Delete, self, self.remove_selected)
        delete.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)

    def _add_shortcuts(self, widget: QWidget) -> None:
        """Space, F, Esc and the arrows, on the page and on the full-screen window."""
        keys: list[tuple[QKeySequence, Callable[[], object]]] = [
            (QKeySequence(Qt.Key.Key_Space), self.toggle_play),
            (QKeySequence(Qt.Key.Key_F), self.toggle_full_screen),
            (QKeySequence(Qt.Key.Key_Escape), self.leave_full_screen),
            (QKeySequence(Qt.Key.Key_Left), functools.partial(self._step_shot, -1)),
            (QKeySequence(Qt.Key.Key_Right), functools.partial(self._step_shot, 1)),
            (QKeySequence(Qt.Key.Key_M), self.mark_here),
            *(
                (QKeySequence(str(stars)), functools.partial(self.rate_current, stars))
                for stars in range(1, 6)
            ),
        ]
        for sequence, slot in keys:
            shortcut = QShortcut(sequence, widget, slot)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)

    def _build_overview(self) -> QWidget:
        self._overview_total = label(role="hero")
        self._music_list = QListWidget()
        self._music_list.currentRowChanged.connect(lambda _: self._refresh_music_buttons())
        self._music_fit = label()
        self._music_fit.setWordWrap(True)
        self._music_up = button("↑", lambda: self._move_music(-1))
        self._music_up.setToolTip("Play this track earlier")
        self._music_down = button("↓", lambda: self._move_music(1))
        self._music_down.setToolTip("Play this track later")
        self._music_remove = button("Remove", self._remove_music)
        music_buttons = QHBoxLayout()
        music_buttons.setSpacing(6)
        music_buttons.addWidget(button("+  Add music", self._add_music))
        music_buttons.addStretch(1)
        music_buttons.addWidget(self._music_up)
        music_buttons.addWidget(self._music_down)
        music_buttons.addWidget(self._music_remove)
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(label("The montage", "section"))
        column.addWidget(self._overview_total)
        column.addWidget(label("Timeline colours", "section"))
        self._colours = QComboBox()
        self._colours.addItem("By rating", True)
        self._colours.addItem("By recording", False)
        self._colours.setCurrentIndex(0 if self._settings.colour_by_rating else 1)
        self._colours.activated.connect(self._choose_colours)
        column.addWidget(self._colours)
        column.addWidget(self._legend)
        self._add_button = button("+  Add a shot", lambda: self._open_chooser("add"))
        column.addWidget(self._add_button)
        self._find_button = button("+  Find a missed shot", self._open_finder)
        self._find_button.setToolTip(
            "Play a whole recording and mark the moment you want: a shot is built around it"
        )
        column.addWidget(self._find_button)
        column.addSpacing(18)
        column.addWidget(label("Music", "section"))
        column.addWidget(label("Tracks play in this order", "hint"))
        column.addWidget(self._music_list)
        column.addWidget(self._music_fit)
        column.addLayout(music_buttons)
        column.addStretch(1)
        return panel

    def _choose_colours(self, _: int) -> None:
        self._settings.colour_by_rating = bool(self._colours.currentData())
        self.refresh()

    def _build_editor(self) -> QWidget:
        self._shot_number = label()
        self._shot_title = label(role="hero")
        self._shot_source = QLabel()
        self._shot_source.setProperty("role", "data")
        self._shot_source.setTextFormat(Qt.TextFormat.RichText)
        self._shot_source.setWordWrap(True)
        self._trims: dict[tuple[bool, str], QPushButton] = {}  # by end and word
        trims = QGridLayout()  # the start above the end, as wide as the panel allows
        trims.setSpacing(6)
        for end in (False, True):
            trims.addWidget(label("Trim end" if end else "Trim start"), int(end), 0)
            for step in TRIM_STEPS:
                word = "Longer" if (step > 0) == end else "Shorter"
                trim = button(word, functools.partial(self._trim, end, step))
                self._trims[end, word] = trim
                trim.setToolTip(
                    f"Make the shot {word.lower()} at its "
                    f"{'end' if end else 'start'} by {abs(step):g} s"
                )
                trims.addWidget(trim, int(end), 1 if word == "Longer" else 2)
        trims.setColumnStretch(3, 1)
        self._loop_button = button("↻  Loop this shot", self._toggle_loop)
        self._loop_button.setToolTip("Play only this shot, again and again")
        actions = QHBoxLayout()
        actions.setSpacing(6)
        actions.addWidget(self._loop_button)
        self._swap_button = button("Swap", lambda: self._open_chooser("swap"))
        actions.addWidget(self._swap_button)
        actions.addWidget(button("Remove", self.remove_selected))
        actions.addStretch(1)
        steps = QHBoxLayout()
        steps.setSpacing(6)
        self._previous = button("←  Previous", lambda: self._step_shot(-1))
        self._next = button("Next  →", lambda: self._step_shot(1))
        steps.addWidget(self._previous)
        steps.addWidget(self._next)
        steps.addStretch(1)
        steps.addWidget(button("Done", self._deselect))
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        column.addWidget(self._shot_number)
        column.addWidget(self._shot_title)
        self._name_row = QWidget()
        teaching = QVBoxLayout(self._name_row)
        teaching.setContentsMargins(0, 0, 0, 0)
        teaching.setSpacing(6)
        naming = QHBoxLayout()
        naming.setSpacing(6)
        self._name_question = label("Teach the app: right name?")
        self._name_question.setWordWrap(True)
        self._name_question.setToolTip("Counts like your answers in Label tricks")
        teaching.addWidget(self._name_question)
        teaching.addLayout(naming)
        yes = button("Yes", lambda: self._answer_name("yes"))
        yes.setToolTip("The trick's name is right")
        naming.addWidget(yes)
        no = button("No", lambda: self._answer_name("no"))
        no.setToolTip("The name is wrong (pick the right one under Other)")
        naming.addWidget(no)
        other = QPushButton("Other ▾")
        other.setToolTip("Pick the right name")
        menu = QMenu(other)
        for name in TRICK_NAMES:
            menu.addAction(name, functools.partial(self._answer_name, name))
        other.setMenu(menu)
        naming.addWidget(other)
        naming.addStretch(1)
        column.addWidget(self._name_row)
        column.addWidget(self._shot_source)
        self._line_facts = QWidget()
        facts = QHBoxLayout(self._line_facts)
        facts.setContentsMargins(0, 0, 0, 0)
        facts.setSpacing(8)
        self._fact_values: list[QLabel] = []
        self._fact_cards: list[QFrame] = []
        for caption in ("Length", "Events", "Active"):
            card = QFrame()
            inside = QVBoxLayout(card)
            inside.setContentsMargins(12, 8, 12, 8)
            inside.setSpacing(0)
            value = QLabel()
            inside.addWidget(value)
            inside.addWidget(label(caption))
            facts.addWidget(card)
            self._fact_values.append(value)
            self._fact_cards.append(card)
        facts.addStretch(1)
        column.addWidget(self._line_facts)
        self._shot_reasons = label(role="muted")
        self._shot_reasons.setWordWrap(True)
        column.addWidget(self._shot_reasons)
        mine = QHBoxLayout()
        mine.setSpacing(4)
        self._rating_widgets: list[QWidget] = [label("Your rating")]
        mine.addWidget(self._rating_widgets[0])
        self._my_star_buttons: list[QPushButton] = []
        for stars in range(1, 6):
            star = button("☆", functools.partial(self.rate_current, stars))
            star.setToolTip(f"{stars} star{'s' if stars > 1 else ''} (or press {stars})")
            star.setFixedWidth(40)
            mine.addWidget(star)
            self._my_star_buttons.append(star)
            self._rating_widgets.append(star)
        mine.addStretch(1)
        column.addLayout(mine)
        column.addSpacing(6)
        column.addLayout(trims)
        column.addSpacing(6)
        column.addLayout(actions)
        column.addStretch(1)
        editor = QWidget()  # the way to the next shot stays in sight while the rest scrolls
        whole = QVBoxLayout(editor)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.setSpacing(10)
        whole.addWidget(scrolling(panel), 1)
        whole.addLayout(steps)
        return editor

    def _build_chooser(self) -> QWidget:
        self._chooser_title = label(role="section")
        self._chooser_title.setWordWrap(True)
        self._alternatives = QListWidget()
        self._alternatives.setIconSize(QPixmap(96, 54).size())
        self._alternatives.setWordWrap(True)
        self._alternatives.currentRowChanged.connect(self._alternative_selected)
        self._use = button("Use this shot", self._use_alternative, primary=True)
        buttons = QHBoxLayout()
        buttons.addWidget(button("Cancel", self._close_chooser))
        buttons.addStretch(1)
        buttons.addWidget(self._use)
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(self._chooser_title)
        column.addWidget(self._alternatives, 1)
        column.addLayout(buttons)
        return panel

    def _build_finder(self) -> QWidget:
        self._find_clip = QComboBox()
        self._find_clip.currentIndexChanged.connect(self._find_clip_changed)
        self._find_slider = SeekSlider()
        self._find_slider.sliderMoved.connect(self._find_scrub)
        self._find_slider.sliderReleased.connect(lambda: self._play_clip(self._find_at))
        self._find_time = label(role="data")
        self._find_play = button("▶  Play", self._toggle_clip)
        tint(self._find_play, PLAY_COLOUR)
        transport = QHBoxLayout()
        transport.addWidget(self._find_play)
        transport.addWidget(self._find_time)
        transport.addStretch(1)
        mark = button("Mark a shot here", self.mark_here, primary=True)
        mark.setToolTip("Build a shot around this moment and add it to the montage (or press M)")
        buttons = QHBoxLayout()
        buttons.addWidget(button("Cancel", self._close_chooser))
        buttons.addStretch(1)
        buttons.addWidget(mark)
        hint = label(
            "Play a whole recording. Click along the bar, or press Left and Right to move "
            "5 s. When the moment you want is on screen, press M or Mark a shot here: a shot "
            "is built around it, cut in calm moments. FPVEdit learns from what you mark.",
            "hint",
        )
        hint.setWordWrap(True)
        panel = QWidget()
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(label("Find a missed shot", "section"))
        column.addWidget(hint)
        column.addWidget(label("Recording", "section"))
        column.addWidget(self._find_clip)
        column.addWidget(self._find_slider)
        column.addLayout(transport)
        column.addStretch(1)
        column.addLayout(buttons)
        return panel

    # ----- the window's side -----

    def set_montage(
        self,
        infos: Sequence[MediaInfo],
        shots: ShotList | None,
        summary: str = "",
        lines: Sequence[Line] | None = None,
        no_lines: str = "",
    ) -> None:
        """Show a new montage (or none); playback starts over. The music stays.

        With ``lines`` the shots are the longest lines (``no_lines`` says why there are
        none), and each panel shows its line's length, events and ending."""
        self._pause_all()
        self._infos, self._shots, self._summary = tuple(infos), shots, summary
        self._lines_mode = lines is not None
        self._lines = tuple(lines or ())
        self._no_lines = no_lines
        self._use_mode_texts()
        self._selected, self._position, self._mode = None, 0.0, "montage"
        self._choosing = None
        self._side.setCurrentIndex(0)
        self._video.clear_picture()
        self._say("")  # it was about the montage before
        self._nothing_plays()
        self.refresh()

    @property
    def lines_mode(self) -> bool:
        return self._lines_mode

    def _noun(self) -> str:
        return "line" if self._lines_mode else "shot"

    def _use_mode_texts(self) -> None:
        lines = self._lines_mode
        self._tabs.set_lines(lines)
        self._hints.use_lines(lines)
        self._heading.setText("Review your longest lines" if lines else "Review your montage")
        self._add_button.setText("+  Add a line" if lines else "+  Add a shot")
        self._loop_button.setText("↻  Loop this line" if lines else "↻  Loop this shot")
        self._swap_button.setToolTip(
            f"Pick another {'line' if lines else 'shot'} from the same recording instead"
        )
        self._find_button.setVisible(not lines)
        for widget in self._rating_widgets:
            widget.setVisible(not lines)
        self._line_facts.setVisible(lines)
        self._shot_reasons.setVisible(not lines)
        self._shot_title.setStyleSheet("")

    def activate(self) -> None:
        """The page is shown: play the montage from where it was."""
        if self._current() and self._choosing is None:
            self._play_montage(self._position if self._position < self._total() - 0.1 else 0.0)

    def deactivate(self) -> None:
        self.leave_full_screen()
        self._pause_all()
        self._show_play_state()

    def shutdown(self) -> None:
        self.leave_full_screen()
        self._pause_all()
        self._video.shutdown()
        self._loader.stop()

    @property
    def music(self) -> tuple[AudioFile, ...]:
        return tuple(self._music)

    # ----- full screen -----

    def toggle_full_screen(self) -> None:
        if self._full_screen is None:
            self.enter_full_screen()
        else:
            self.leave_full_screen()

    def enter_full_screen(self) -> None:
        if self._full_screen is not None or not self._current():
            return
        window = FullScreen(self.app_name)
        self._add_shortcuts(window)
        self._body.removeWidget(self._stage)
        window.layout_.addWidget(self._stage)
        window.closing.connect(self._full_screen_closed)
        self._full_screen = window
        self._full_button.setText("Exit full screen")
        self._video.height_px = FULL_SCREEN_HEIGHT
        window.showFullScreen()
        self._restart_playback()

    def leave_full_screen(self) -> None:
        if self._full_screen is not None:
            self._full_screen.close()  # puts the player back through `closing`

    def _full_screen_closed(self) -> None:
        if self._full_screen is None:
            return
        self._full_screen.layout_.removeWidget(self._stage)
        self._body.insertWidget(0, self._stage, 1)
        self._full_screen.deleteLater()
        self._full_screen = None
        self._full_button.setText("⛶  Full screen")
        self._video.height_px = PREVIEW_HEIGHT
        self._restart_playback()

    def _restart_playback(self) -> None:
        """Play on at the new picture size, if something was playing."""
        if not self._video.playing:
            return
        if self._mode == "montage":
            self._play_montage(self._position)
        elif self._mode == "shot":
            self._loop_selected()
        elif self._mode == "clip":
            self._play_clip(self._find_at)

    # ----- music -----

    def _add_music(self) -> None:
        start = str(self._settings.music_folder or "")
        pattern = " ".join(f"*{suffix}" for suffix in MUSIC_SUFFIXES)
        names, _ = QFileDialog.getOpenFileNames(
            self, "Add music", start, f"Music ({pattern});;All files (*)"
        )
        if not names:
            return
        self._settings.music_folder = Path(names[0]).parent
        problems = []
        for name in names:
            try:
                self._music.append(probe_audio(self._tools, Path(name)))
            except FPVEditError as exc:
                log.warning("could not add music: %s", exc)
                problems.append(f"{Path(name).name} cannot be read as music")
        self._say("; ".join(problems) if problems else "")
        self._music_changed(len(self._music) - 1)

    def _remove_music(self) -> None:
        row = self._music_list.currentRow()
        if 0 <= row < len(self._music):
            del self._music[row]
            self._music_changed(min(row, len(self._music) - 1))

    def _move_music(self, step: int) -> None:
        row = self._music_list.currentRow()
        to = row + step
        if 0 <= row < len(self._music) and 0 <= to < len(self._music):
            self._music.insert(to, self._music.pop(row))
            self._music_changed(to)

    def _music_changed(self, row: int) -> None:
        self._refresh_music(row)
        self.changed.emit()
        if self._mode == "montage" and self._video.playing:
            self._music_preview.play(self._music, self._position, self._total())

    def _refresh_music(self, row: int | None = None) -> None:
        keep = self._music_list.currentRow() if row is None else row
        self._music_list.blockSignals(True)
        self._music_list.clear()
        for number, track in enumerate(self._music, start=1):
            self._music_list.addItem(
                f"{number:02d}   {track.path.name}   {timecode(track.duration)}"
            )
        self._music_list.blockSignals(False)
        self._music_list.setVisible(bool(self._music))
        self._music_list.setFixedHeight(min(len(self._music), 5) * 34 + 6)
        if self._music:
            self._music_list.setCurrentRow(min(max(keep, 0), len(self._music) - 1))
        fit = describe_music(self._music, self._total(), self.has_sound(self._current()))
        if self._music and self._music_preview.ffplay is None:
            fit += " (not heard in this preview: ffplay was not found)"
        self._music_fit.setText(fit)
        self._refresh_music_buttons()

    def _refresh_music_buttons(self) -> None:
        row = self._music_list.currentRow()
        has = 0 <= row < len(self._music)
        self._music_remove.setEnabled(has)
        self._music_up.setEnabled(has and row > 0)
        self._music_down.setEnabled(has and row < len(self._music) - 1)

    def _pause_all(self) -> None:
        self._music_preview.stop()
        self._video.stop()

    def _play_video(
        self,
        segments: Sequence[Segment],
        index: int = 0,
        first: float | None = None,
        *,
        loop: bool = False,
    ) -> None:
        """Play pictures only (a shot on a loop, a candidate): the music stays quiet."""
        self._music_preview.stop()
        self._video.play(segments, index, first, loop=loop)

    @property
    def ratings(self) -> MyRatings:
        """The pilot's own ratings, shared with the Rate shots page and the settings."""
        return self._mine

    def set_theme(self, palette: theme.Palette, fonts: theme.Fonts) -> None:
        self._palette = palette
        self._tabs.set_palette(palette)
        self._timeline.set_theme(palette, fonts)
        self.refresh()

    def undo(self) -> None:
        if self._shots is not None and self._shots.can_undo:
            self._shots.undo()
            self._selected = None
            self._edited(min(self._position, self._total()))

    def remove_selected(self) -> None:
        index = self._selected
        if index is None or self._shots is None or self._choosing is not None:
            return
        start = shot_starts(self._current())[index]
        self._shots.remove(index)
        self._selected = None
        noun = "Line" if self._lines_mode else "Shot"
        self._say(f"{noun} removed. Ctrl+Z brings it back.")
        self._edited(start)

    def note_exported(self) -> None:
        """The montage was exported: remember what the edit said about its shots."""
        if self._shots is None or self._lines_mode:
            return  # lines are not rated, so what was done to them teaches nothing
        outcome = [(self._info(shot).path, shot, what) for shot, what in self._shots.outcome()]
        try:
            self._mine.note_edits(outcome)
        except OSError as exc:  # the montage itself is fine; only the lesson is lost
            log.warning("could not save what the edit said: %s", exc)
            self._say(f"Your edits could not be saved to learn from ({exc}).")
            return
        log.info("noted %d edits", len(outcome))

    # ----- state -----

    def _current(self) -> tuple[Shot, ...]:
        return self._shots.shots if self._shots is not None else ()

    def _total(self) -> float:
        return sum(shot.duration for shot in self._current())

    def _recorded_sound(self, shots: Sequence[Shot]) -> bool:
        return any(self._info(shot).audio is not None for shot in shots)

    def _info(self, shot: Shot) -> MediaInfo:
        return self._infos[shot.clip]

    def _name(self, shot: Shot) -> str:
        return self._info(shot).path.name

    def _segments(self) -> list[Segment]:
        return [Segment(self._info(s), s.start, s.end) for s in self._current()]

    def refresh(self) -> None:
        """Bring the timeline, the panels and the texts up to date."""
        shots = self._current()
        total = self._total()
        by_rating = self._settings.colour_by_rating and not self._lines_mode
        blocks = []
        for number, shot in enumerate(shots, start=1):
            if self._lines_mode:
                line = line_for(shot, self._lines)
                ending = f", {line.ended_by.description.lower()}" if line else ""
                blocks.append(
                    Block(
                        duration=shot.duration,
                        clip=shot.clip,
                        label=f"{number:02d}  {shot.duration:.0f} s",
                        short=f"{number}",
                        tooltip=(
                            f"Line {number}: {shot.duration:.1f} s{ending}\n"
                            f"{self._name(shot)}, {timecode(shot.start)} to {timecode(shot.end)}"
                        ),
                        thumbnail=self._thumbnail(shot),
                        colour=None,
                    )
                )
                continue
            stars = rating(shot, shots)
            blocks.append(
                Block(
                    duration=shot.duration,
                    clip=shot.clip,
                    label=f"{number:02d}  {stars}★"
                    if by_rating
                    else f"{number:02d}  {self._name(shot)}",
                    short=f"{stars}★" if by_rating else f"{number}",
                    tooltip=(
                        f"Shot {number}: {describe(shot)}, {stars_text(stars)}\n"
                        f"{self._name(shot)}, {timecode(shot.start)} to {timecode(shot.end)} "
                        f"({shot.duration:.1f} s)"
                    ),
                    thumbnail=self._thumbnail(shot),
                    colour=rating_colour(stars) if by_rating else None,
                )
            )
        self._colours.setVisible(not self._lines_mode)  # lines are not rated
        self._timeline.set_blocks(blocks)
        self._timeline.set_selected(self._selected if self._mode != "preview" else None)
        self._timeline.set_position(self._position)
        used = sorted({shot.clip for shot in shots})
        if by_rating:
            self._legend.setText(
                "  ".join(
                    f"<span style='color:{rating_colour(n)}'>■</span> {n}★" for n in range(1, 6)
                )
                + "<br>5★ is the top fifth of these shots (tricks, passes, speed)"
            )
        else:
            self._legend.setText(
                "<br>".join(
                    f"<span style='color:{clip_colour(clip)}'>■</span> "
                    f"{self._infos[clip].path.name}"
                    for clip in used
                )
            )
        noun = self._noun()
        self._overview_total.setText(f"{plural(len(shots), noun)}, {timecode(total)}")
        self._refresh_music()
        undoable = self._shots is not None and self._shots.can_undo
        none_found = self._lines_mode and not shots and not undoable
        self._heading_summary.setText(
            self._no_lines
            if none_found
            else f"{plural(len(shots), noun)}, {timecode(total)} long. {self._summary}"
        )
        if none_found:
            self._say(self._no_lines)
        self._show_time()
        self._show_editor()

    def _show_editor(self) -> None:
        shots = self._current()
        index = self._selected
        if self._choosing is not None:
            return
        if index is None or index >= len(shots):
            self._side.setCurrentIndex(0)
            return
        shot = shots[index]
        self._side.setCurrentIndex(1)
        if self._lines_mode:
            self._show_line(index, shots)
            return
        stars = rating(shot, shots)
        self._shot_number.setText(
            f"Shot {index + 1} of {len(shots)}   "
            f"<span style='color:{rating_colour(stars)}'>{stars_text(stars)}</span>"
        )
        path = self._info(shot).path
        named = tuple(
            dataclasses.replace(m, trick=self._mine.name(path, m.time, m.name, m.turn))
            for m in shot.moments
        )
        self._shot_title.setText(headline(dataclasses.replace(shot, moments=named)).capitalize())
        asked = asked_about(shot)
        self._name_row.setVisible(asked is not None)
        if asked is not None:
            answer = self._mine.answer(path, asked.time)
            self._name_question.setText(
                f"Teach the app: right name? ({asked.name})"
                if answer is None
                else f"You said: {'right' if answer == 'yes' else answer}"
            )
        self._shot_source.setText(
            f"<span style='color:{clip_colour(shot.clip)}'>■</span> "
            f"{self._name(shot)}<br>{timecode(shot.start)} to {timecode(shot.end)}   "
            f"{shot.duration:.1f} s"
        )
        reasons = shot.quality.reasons if shot.quality is not None else ()
        already = {m.name.lower() for m in named}
        self._shot_reasons.setText("  ·  ".join(r for r in reasons if r.lower() not in already))
        given = self._mine.stars(self._info(shot).path, shot) or 0
        for number, star in enumerate(self._my_star_buttons, start=1):
            star.setText("★" if number <= given else "☆")
        self._previous.setEnabled(index > 0)
        self._next.setEnabled(index < len(shots) - 1)
        looping = self._mode == "shot" and self._video.playing
        self._loop_button.setText("▶  Play the montage" if looping else "↻  Loop this shot")

    def _show_line(self, index: int, shots: Sequence[Shot]) -> None:
        """The panel of a line: how it ended, its length, its events and its active time."""
        shot = shots[index]
        line = line_for(shot, self._lines)
        dark = self._palette.name == theme.DARK.name
        self._shot_number.setText(f"Line {index + 1} of {len(shots)}")
        self._name_row.setVisible(False)
        if line is None:
            self._shot_title.setText("Line")
            self._shot_title.setStyleSheet("")
            events, active = len(shot.moments), "-"
        else:
            tint_pair = END_COLOURS[line.ended_by]
            self._shot_title.setText(line.ended_by.description)
            self._shot_title.setStyleSheet(f"color: {tint_pair[0] if dark else tint_pair[1]};")
            events = line_events(shot, line)
            active = f"{min(line.active_s, shot.duration):.0f} s"
        self._shot_source.setText(
            f"<span style='color:{clip_colour(shot.clip)}'>■</span> "
            f"{self._name(shot)}<br>{timecode(shot.start)} to {timecode(shot.end)}"
        )
        for value, text in zip(
            self._fact_values, (f"{shot.duration:.1f} s", str(events), active), strict=True
        ):
            value.setText(text)
            value.setStyleSheet("font-size: 20px; font-weight: 600; border: none;")
        for card in self._fact_cards:
            card.setStyleSheet(
                f"QFrame {{ background: {self._palette.surface};"
                f" border: 1px solid {self._palette.border};"
                f" border-radius: {theme.PANEL_RADIUS}px; }}"
                " QLabel { border: none; background: transparent; }"
            )
        self._previous.setEnabled(index > 0)
        self._next.setEnabled(index < len(shots) - 1)
        looping = self._mode == "shot" and self._video.playing
        self._loop_button.setText("▶  Play the montage" if looping else "↻  Loop this line")

    def rate_current(self, stars: int) -> None:
        """The pilot's own stars for the shot open in the panel, else the one playing."""
        shots = self._current()
        if self._lines_mode or not shots or self._choosing is not None:
            return
        index = self._selected if self._selected is not None else locate(shots, self._position)[0]
        shot = shots[index]
        try:
            self._mine.rate(self._info(shot).path, shot, stars)
        except OSError as exc:
            self._say(f"Could not save your rating: {exc}")
            return
        count = self._mine.count
        self._say(
            f"Shot {index + 1}: you gave {stars}★ (app: {rating(shot, shots)}★). "
            f"{count} shot{'s' if count != 1 else ''} rated; the next Find shots learns from them."
        )
        self._now.show_words(f"You rated shot {index + 1}  {stars_text(stars)}")
        self._show_editor()

    def _answer_name(self, answer: str) -> None:
        """Record the pilot's answer to "right name?" for the open shot's first trick."""
        index = self._selected
        shots = self._current()
        if index is None or not shots:
            return
        shot = shots[index]
        asked = asked_about(shot)
        if asked is None:
            return
        try:
            path = self._info(shot).path
            self._mine.note_name(path, asked.time, asked.name, answer, asked.turn)
        except OSError as exc:
            self._say(f"Could not save your answer: {exc}")
            return
        right, answered = self._mine.names_right()
        self._say(f"Noted. {right} of {answered} trick names right so far.")
        self._show_editor()

    def say(self, text: str) -> None:
        """Show ``text`` beside the montage until the next message."""
        self._say(text)

    def _say(self, text: str) -> None:
        self._message.setText(text)
        self._message.setVisible(bool(text))

    # ----- thumbnails -----

    def _thumb_key(self, shot: Shot) -> tuple[Path, float]:
        seconds = shot.moments[0].time if shot.moments else (shot.start + shot.end) / 2
        return (self._info(shot).path, round(seconds, 2))

    def _thumbnail(self, shot: Shot) -> QPixmap | None:
        key = self._thumb_key(shot)
        if key in self._thumbs:
            return self._thumbs[key]
        if key not in self._requested:
            self._requested.add(key)
            self._loader.request(self._info(shot), key[1])
        return None

    def _thumbnail_ready(self, key: object, png: bytes) -> None:
        pixmap = QPixmap()
        if pixmap.loadFromData(png) and isinstance(key, tuple):
            self._thumbs[key] = pixmap
            self.refresh()
            for i, shot in enumerate(self._alts):
                if i < self._alternatives.count() and self._thumb_key(shot) == key:
                    self._alternatives.item(i).setIcon(QIcon(pixmap))

    # ----- playback -----

    def toggle_play(self) -> None:
        if self._choosing == "find":
            self._toggle_clip()
            return
        if not self._current() or self._choosing is not None:
            return
        if self._video.playing:
            self._pause_all()
            self._show_play_state()
        elif self._mode == "shot" and self._selected is not None:
            self._loop_selected()
        else:
            self._play_montage(self._position if self._position < self._total() - 0.1 else 0.0)

    def _play_montage(self, seconds: float) -> None:
        shots = self._current()
        if not shots:
            return
        self._mode = "montage"
        index, clip_seconds = locate(shots, seconds)
        self._position = montage_time(shots, index, clip_seconds)
        self._play_video(self._segments(), index, clip_seconds)
        self._music_preview.play(self._music, self._position, self._total())
        self._show_play_state()
        self.refresh()

    def _loop_selected(self, first: float | None = None) -> None:
        if self._selected is None:
            return
        shot = self._current()[self._selected]
        self._mode = "shot"
        self._play_video([Segment(self._info(shot), shot.start, shot.end)], 0, first, loop=True)
        self._show_play_state()
        self._show_editor()

    def _toggle_loop(self) -> None:
        if self._mode == "shot" and self._video.playing:
            index = self._selected
            start = shot_starts(self._current())[index] if index is not None else 0.0
            self._play_montage(start)
        else:
            self._loop_selected()

    def _nothing_plays(self) -> None:
        """The button and the caption of an empty player."""
        self._now.show_words("")
        self._show_play_state()

    def _show_play_state(self) -> None:
        playing = self._video.playing
        self._play.setText("❚❚  Pause" if playing else "▶  Play")
        self._find_play.setText("❚❚  Pause" if playing else "▶  Play")
        if self._selected is not None:
            self._show_editor()

    def _playing_at(self, segment: int, seconds: float) -> None:
        shots = self._current()
        if self._mode == "montage" and 0 <= segment < len(shots):
            self._position = montage_time(shots, segment, seconds)
            self._timeline.set_position(self._position)
            self._show_now(segment)
        elif self._mode == "shot" and self._selected is not None:
            self._position = montage_time(shots, self._selected, seconds)
            self._timeline.set_position(self._position)
            self._show_now(self._selected, looping=True)
        elif self._mode == "clip":
            self._find_moved(seconds)
            return
        self._show_time()

    def _show_now(self, index: int, *, looping: bool = False) -> None:
        shots = self._current()
        shot = shots[index]
        state = "Looping" if looping else "Now"
        self._now.show_words(
            f"{state} {index + 1} of {len(shots)}",
            f"{self._name(shot)}   {headline(shot)}",
            clip_colour(shot.clip),
        )

    def _show_time(self) -> None:
        self._time.setText(f"{timecode(self._position)} / {timecode(self._total())}")

    def _ended(self) -> None:
        self._music_preview.stop()
        self._position = self._total()
        self._timeline.set_position(self._position)
        self._show_play_state()
        self._show_time()

    def _scrub(self, seconds: float) -> None:
        """The playhead is being dragged: show the frame under it; it plays on when let go."""
        shots = self._current()
        if self._choosing is not None or not shots:
            return
        index, clip_seconds = locate(shots, seconds)
        self._music_preview.stop()
        self._video.show_frame(self._info(shots[index]), clip_seconds)
        self._position = seconds
        self._show_now(index)
        self._show_time()

    def _seek(self, seconds: float) -> None:
        if self._choosing is None and self._current():
            self._play_montage(seconds)

    def _picked(self, index: int, share: float) -> None:
        """A click on a shot: open it for editing and play from where it was clicked."""
        if self._choosing is not None:
            self._close_chooser()
        shots = self._current()
        if not 0 <= index < len(shots):
            return
        self._selected = index
        self._play_montage(shot_starts(shots)[index] + share * shots[index].duration)

    def close_side_panel(self) -> bool:
        """Return the side panel to the overview the way its own back control does.

        False when it already shows the overview."""
        if self._choosing is not None:
            self._close_chooser()
        elif self._selected is not None:
            self._deselect()
        else:
            return False
        return True

    def _deselect(self) -> None:
        self._selected = None
        if self._mode == "shot":
            self._mode = "montage"
            if self._video.playing:
                self._play_montage(self._position)
        self.refresh()

    def _step_shot(self, step: int) -> None:
        if self._choosing == "find":
            self._skip_in_recording(step * SEARCH_STEP_S)
            return
        shots = self._current()
        if not shots or self._choosing is not None:
            return
        current = self._selected if self._selected is not None else locate(shots, self._position)[0]
        target = current + step
        target = min(max(0, target), len(shots) - 1)
        self._selected = target
        if self._mode == "shot":
            self._loop_selected()
            self.refresh()
        else:
            self._play_montage(shot_starts(shots)[target])

    # ----- edits -----

    def _edited(self, play_from: float) -> None:
        """After an edit: tell the window, redraw, and play from ``play_from``."""
        self.changed.emit()
        if not self._current():
            self._show_empty()
            return
        if self._mode == "shot" and self._selected is not None:
            self.refresh()
            self._loop_selected()
        else:
            self._play_montage(min(play_from, max(0.0, self._total() - 0.05)))

    def _show_empty(self) -> None:
        """There is no shot left: nothing plays and the overview is open."""
        self._pause_all()
        self._video.clear_picture()
        self._position = 0.0
        self._nothing_plays()
        self.refresh()

    def _moved(self, index: int, gap: int) -> None:
        if self._shots is None or self._choosing is not None:
            return
        to = drop_position(index, gap)
        self._shots.move(index, to)
        self._selected = to
        self._mode = "montage"
        self._say(f"Shot moved to number {to + 1}. Ctrl+Z undoes it.")
        self._edited(shot_starts(self._current())[to])

    def _trim(self, end: bool, step: float) -> None:
        index = self._selected
        if index is None or self._shots is None:
            return
        if end:
            self._shots.trim(index, end=step)
        else:
            self._shots.trim(index, start=step)
        shot = self._current()[index]
        start = shot_starts(self._current())[index]
        # An end change plays the last seconds; a start change plays from the start.
        if self._mode == "shot":
            self.changed.emit()
            self.refresh()
            self._loop_selected(max(shot.start, shot.end - 3) if end else None)
        else:
            self._edited(start + max(0.0, shot.duration - 3) if end else start)

    # ----- choosing another shot -----

    def _open_chooser(self, mode: str) -> None:
        if self._shots is None:
            return
        index = self._selected
        if mode == "swap":
            if index is None:
                return
            self._alts = self._shots.alternatives(index)
            title = f"Swap {self._noun()} {index + 1} for one of these (same recording)"
        else:
            self._alts = self._shots.alternatives(limit=40)
            title = f"Add one of these {self._noun()}s (all recordings)"
        self._choosing = mode
        self._chooser_title.setText(title if self._alts else f"No other {self._noun()}s to offer")
        self._alternatives.blockSignals(True)
        self._alternatives.clear()
        for shot in self._alts:
            pixmap = self._thumbnail(shot)
            icon = QIcon(pixmap) if pixmap is not None else QIcon()
            if self._lines_mode:
                lead = f"{shot.duration:.0f} s"
            else:
                lead = stars_text(rating(shot, [*self._current(), shot]))
            text = (
                f"{lead}  {describe(shot)}\n{self._name(shot)}   "
                f"{timecode(shot.start)}  ·  {shot.duration:.1f} s"
            )
            self._alternatives.addItem(QListWidgetItem(icon, text))
        self._alternatives.blockSignals(False)
        self._use.setText("Use instead" if mode == "swap" else f"Add this {self._noun()}")
        self._use.setEnabled(bool(self._alts))
        self._side.setCurrentIndex(2)
        if self._alts:
            self._alternatives.setCurrentRow(0)
        else:
            self._pause_all()
            self._show_play_state()

    # ----- finding a missed shot -----

    def _open_finder(self) -> None:
        if self._shots is None or self._choosing is not None:
            return
        self._find_clips = [i for i in range(len(self._infos)) if self._shots.can_mark(i)]
        if not self._find_clips:
            self._say("No recording here has the analysis a marked shot needs.")
            return
        self._choosing = "find"
        self._mode = "clip"
        self._side.setCurrentIndex(3)
        selected = self._current()[self._selected].clip if self._selected is not None else None
        self._find_clip.blockSignals(True)
        self._find_clip.clear()
        for i in self._find_clips:
            self._find_clip.addItem(self._infos[i].path.name)
        self._find_clip.blockSignals(False)
        first = self._find_clips.index(selected) if selected in self._find_clips else 0
        self._find_clip.setCurrentIndex(first)
        self._find_clip_changed(first)

    def _searched(self) -> int | None:
        row = self._find_clip.currentIndex()
        return self._find_clips[row] if 0 <= row < len(self._find_clips) else None

    def _find_clip_changed(self, row: int) -> None:
        clip = self._searched()
        if clip is None or self._shots is None:
            return
        self._find_slider.setRange(0, round(self._shots.clip_duration(clip) * 10))
        self._find_moved(0.0)
        self._play_clip(0.0)

    def _play_clip(self, seconds: float) -> None:
        clip = self._searched()
        if clip is None or self._shots is None or self._choosing != "find":
            return
        self._mode = "clip"
        segment = Segment(self._infos[clip], 0.0, self._shots.clip_duration(clip))
        self._play_video([segment], 0, seconds)
        self._now.show_words("Searching", self._infos[clip].path.name)
        self._show_play_state()

    def _toggle_clip(self) -> None:
        if self._video.playing:
            self._pause_all()
            self._show_play_state()
        else:
            self._play_clip(self._find_at)

    def _find_scrub(self, tenths: int) -> None:
        clip = self._searched()
        if clip is None:
            return
        self._find_moved(tenths / 10)
        self._video.show_frame(self._infos[clip], self._find_at)
        self._show_play_state()

    def _skip_in_recording(self, seconds: float) -> None:
        """Move through the searched recording; it keeps playing, or stays paused."""
        playing = self._video.playing
        end = self._find_slider.maximum() / 10
        self._find_scrub(round(min(end, max(0.0, self._find_at + seconds)) * 10))
        if playing:
            self._play_clip(self._find_at)

    def _find_moved(self, seconds: float) -> None:
        clip = self._searched()
        self._find_at = seconds
        if not self._find_slider.isSliderDown():
            self._find_slider.setValue(round(seconds * 10))
        length = self._shots.clip_duration(clip) if clip is not None and self._shots else 0.0
        self._find_time.setText(f"{timecode(seconds)} / {timecode(length)}")

    def mark_here(self) -> None:
        """Build a shot around the moment being shown and add it to the montage."""
        clip = self._searched()
        if self._choosing != "find" or clip is None or self._shots is None:
            return
        try:
            position = self._shots.mark(clip, self._find_at)
        except ValueError as exc:
            self._say(f"Not possible: {exc}.")
            return
        self._choosing = None
        self._mode = "montage"
        self._selected = position
        self._say(f"Shot marked and added as number {position + 1}. Ctrl+Z undoes it.")
        self._edited(shot_starts(self._current())[position])

    def _close_chooser(self) -> None:
        if self._choosing is None:
            return
        self._choosing = None
        self._mode = "montage"
        if self._current():
            self._play_montage(self._position)
        else:
            self._show_empty()

    def _alternative_selected(self, row: int) -> None:
        if 0 <= row < len(self._alts):
            shot = self._alts[row]
            self._mode = "preview"
            self._play_video([Segment(self._info(shot), shot.start, shot.end)], loop=True)
            self._now.show_words(
                "Preview, not in the montage",
                f"{self._name(shot)}   {headline(shot)}",
                clip_colour(shot.clip),
            )
            self._show_play_state()

    def _use_alternative(self) -> None:
        row = self._alternatives.currentRow()
        if self._shots is None or not 0 <= row < len(self._alts) or self._choosing is None:
            return
        chosen = self._alts[row]
        try:
            if self._choosing == "swap" and self._selected is not None:
                self._shots.replace(self._selected, chosen)
                position = self._selected
                self._say(f"Shot {position + 1} swapped. Ctrl+Z undoes it.")
            else:
                position = self._shots.add(chosen)
                self._say(f"Shot added as number {position + 1}. Ctrl+Z undoes it.")
        except ValueError as exc:
            self._say(f"Not possible: {exc}.")
            return
        self._choosing = None
        self._mode = "montage"
        self._selected = position
        self._edited(shot_starts(self._current())[position])
