"""Label tricks: one trick plays on a loop, press the key of its name, the next one comes.

The tricks are the fast turns the combo score finds (`combo.py`) in the clips on step 1,
as soon as each clip is analysed. Each answer goes to the same file as the "right name?"
answers in Review, with the turn it was about, so the app learns the pilot's names from
it (`learned.py`). The tricks that teach the most come first: turns the app could only
call "flip", then a turn of each name in turn, those least like any answered turn first.
Tricks already answered are skipped.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCompleter,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fpvedit.app.clips import clip_key
from fpvedit.app.myratings import MyRatings
from fpvedit.app.preview import PreviewView, Segment
from fpvedit.app.widgets import BusyBar, plural
from fpvedit.combo import ComboRun, Trick, title
from fpvedit.learned import GENERAL, NOT_A_TRICK, LearnedNames
from fpvedit.media import MediaInfo, Tools
from fpvedit.trickbook import TRICKTIONARY

LEAD_S = 0.8  # shown before the trick starts ...
AFTER_S = 0.6  # ... and after it ends
MIN_WATCH_S = 0.6  # an answer within this long of a trick appearing is ignored
CHECK_FROM = 6  # answers before the screen shows how well they teach
# The names to pick from, each with its key. Tricks the rules cannot name yet are here
# too: the app learns them from the answers.
NAMES = (
    ("1", "back flip"),
    ("2", "front flip"),
    ("3", "roll"),
    ("4", "yaw spin"),
    ("5", "double back flip"),
    ("6", "double front flip"),
    ("7", "double roll"),
    ("8", "corkscrew"),
    ("9", "rodeo flip"),
    ("0", "laser flip"),
    ("Q", "makita flip"),
    ("W", "inverted yaw spin"),
    ("E", "split-S"),
    ("R", "Matty flip"),
    ("T", "juicy flick"),
    ("A", "tic-toc"),
    ("P", "power loop"),
    ("D", "trippy spin"),
    ("V", "tornado dive"),
    ("X", NOT_A_TRICK),
)
PER_ROW = 5
SEARCH_KEY = "/"  # types any other Tricktionary name
# Every name the search box offers: the quick picks, then the whole Tricktionary.
ALL_NAMES = tuple(dict.fromkeys([*(n for _, n in NAMES if n != NOT_A_TRICK), *TRICKTIONARY]))
Item = tuple[MediaInfo, Trick]


def turns_of(run: ComboRun) -> list[Trick]:
    """The tricks in ``run`` that are measured turns (the ones a name can be learned for)."""
    return [t for c in run.combos for t in c.tricks if t.turn is not None]


def play_window(trick: Trick, others: Sequence[Trick]) -> tuple[float, float]:
    """The stretch of video shown for ``trick``: a little before and after it, but never
    into the tricks next to it, so the answer is about this trick and not the one before."""
    start = max(0.0, trick.start - LEAD_S)
    end = trick.end + AFTER_S
    for other in others:
        if other.end <= trick.start:
            start = max(start, other.end)
        elif other.start >= trick.end:
            end = min(end, other.start)
    return start, end


def teaching_order(items: Sequence[Item], learned: LearnedNames) -> list[Item]:
    """``items`` with the ones that teach the most first: one of each name the app would
    show in turn, the names it only guessed from the Tricktionary (the rules said just
    "flip" or "roll") first, each name's least covered turns first."""
    groups: dict[tuple[bool, str], list[tuple[int, Item]]] = {}
    for item in items:
        trick = item[1]
        shown = learned.name(trick.name, trick.turn, trick.quad_axes)
        turn = trick.turn or (0.0, 0.0, 0.0)
        close = len(learned.close(turn, trick.quad_axes))
        groups.setdefault((trick.name not in GENERAL, shown), []).append((close, item))
    queues = [
        [item for _, item in sorted(group, key=lambda pair: pair[0])]
        for _, group in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1])))
    ]
    order: list[Item] = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return order


def _label(text: str = "", role: str = "eyebrow") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    return widget


def _button(text: str, slot: Callable[[], object]) -> QPushButton:
    widget = QPushButton(text)
    widget.clicked.connect(slot)
    return widget


class LabelPage(QWidget):
    """``back`` when the user leaves."""

    back = Signal()

    def __init__(self, tools: Tools, mine: MyRatings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mine = mine
        self._items: list[Item] = []  # every trick not answered yet, in no order
        self._windows: dict[str, tuple[float, float]] = {}  # what to play for each trick
        self._queue: list[Item] = []
        self._seen: set[str] = set()
        self._current: Item | None = None
        self._last: tuple[Item, str] | None = None  # the trick answered last, for undo
        self._shown_at = 0.0
        self._waiting = False
        self._answered = 0  # this session

        self._video = PreviewView(tools)
        self._video.setMinimumSize(320, 120)  # the names under it need the room more
        self._progress = _label(role="hero")
        self._guess = _label(role="heading")
        self._about = _label(role="data")
        self._about.setWordWrap(True)
        self._note = _label()
        self._names = QWidget()
        grid = QGridLayout(self._names)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        for i, (key, name) in enumerate(NAMES):
            pick = _button(f"{key}   {title(name)}", functools.partial(self.answer, name))
            grid.addWidget(pick, i // PER_ROW, i % PER_ROW)
        self._search = QLineEdit()
        self._search.setPlaceholderText("/  Any other trick: type its name")
        self._search.setMinimumWidth(300)
        completer = QCompleter(list(ALL_NAMES), self._search)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.activated.connect(self._searched)
        self._search.setCompleter(completer)
        self._search.returnPressed.connect(lambda: self._searched(self._search.text()))
        controls = QHBoxLayout()
        controls.addWidget(_button("←  Back", self.back.emit))
        controls.addWidget(self._search)
        controls.addStretch(1)
        controls.addWidget(
            _label("Enter if the app is right   Key of the right name   S skips   Backspace undoes")
        )
        controls.addStretch(1)
        controls.addWidget(_button("↶  Undo last", self.undo))
        controls.addWidget(_button("Skip  →", self.skip))
        self._right = _button("✓  App is right", self.confirm)
        controls.addWidget(self._right)

        column = QVBoxLayout(self)
        column.setContentsMargins(40, 20, 40, 16)
        column.setSpacing(10)
        self._added = _label()  # the recordings opening this page put on the clip list
        top = QHBoxLayout()
        top.addWidget(_label("Teach the app: which trick is this?", "heading"))
        top.addStretch(1)
        top.addWidget(self._added)
        column.addLayout(top)
        column.addWidget(self._progress)
        self._busy = BusyBar()  # moves while clips are analysed, so nothing looks stuck
        column.addWidget(self._busy)
        column.addWidget(self._note)
        column.addWidget(self._video, 1)
        self._nothing = QWidget()
        column.addWidget(self._nothing, 1)
        column.addWidget(self._guess)
        column.addWidget(self._about)
        column.addWidget(self._names)
        column.addLayout(controls)

        def shortcut(sequence: str, slot: Callable[[], object]) -> None:
            key = QShortcut(QKeySequence(sequence), self, slot)
            key.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            key.setAutoRepeat(False)

        for key, name in NAMES:
            shortcut(key, self._unless_typing(functools.partial(self.answer, name)))
        for sequence in ("Return", "Enter", "Y"):
            shortcut(sequence, self._unless_typing(self.confirm))
        for sequence in ("Backspace", "Ctrl+Z"):
            shortcut(sequence, self._unless_typing(self.undo))
        for sequence in ("S", "Right"):
            shortcut(sequence, self._unless_typing(self.skip))
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # the keys come back here after a search
        shortcut(SEARCH_KEY, self._start_search)
        shortcut("Escape", self._escape)
        self._show_progress()

    def add_tricks(
        self, info: MediaInfo, tricks: Sequence[Trick], others: Sequence[Trick] = ()
    ) -> None:
        """Queue the not yet answered tricks of one analysed clip; ``others`` are all the
        clip's tricks, so each one plays without its neighbours."""
        for trick in tricks:
            key = self._key(info, trick)
            self._windows[key] = play_window(trick, others or tricks)
            if key in self._seen or self._mine.answer(info.path, trick.start) is not None:
                continue
            self._seen.add(key)
            self._items.append((info, trick))
        self._reorder()
        if self._current is None:
            self._next()
        self._show_progress()

    def drop_clip(self, path: Path) -> None:
        """Forget the tricks of one clip (its analysis is being redone)."""
        key = clip_key(path)
        self._items = [i for i in self._items if clip_key(i[0].path) != key]
        self._queue = [i for i in self._queue if clip_key(i[0].path) != key]
        prefix = f"{path}|"
        self._seen = {seen for seen in self._seen if not seen.startswith(prefix)}
        if self._last is not None and clip_key(self._last[0][0].path) == key:
            self._last = None
        if self._current is not None and clip_key(self._current[0].path) == key:
            self._next()
        else:
            self._show_progress()

    def say_added(self, text: str) -> None:
        self._added.setText(text)

    def set_waiting(self, waiting: bool, share: float = 0.0, text: str = "") -> None:
        """Whether clips are still being analysed, how much of them is done (0-1) and a
        line on what is going on. The bar pulses until there is a share to show."""
        self._waiting = waiting
        self._busy.set(waiting, share, text)
        self._show_progress()

    def start(self) -> None:
        if self._current is None:
            self._next()
        else:
            self._play()

    def stop(self) -> None:
        self._video.stop()

    def confirm(self) -> None:
        """The name the app shows is right."""
        if self._current is not None:
            self._save("yes")

    def answer(self, name: str) -> None:
        if self._current is None:
            return
        self._save("yes" if name == self._shown(self._current[1]) else name)

    def undo(self) -> None:
        """Take back the last answer and show that trick again."""
        if self._last is None:
            return
        item, _ = self._last
        info, trick = item
        try:
            self._mine.forget_name(info.path, trick.start)
        except OSError as exc:
            self._about.setText(f"Could not undo: {exc}")
            return
        self._answered = max(0, self._answered - 1)
        if self._current is not None:
            self._queue.insert(0, self._current)
        self._current, self._last = item, None
        self._items.append(item)
        self._show_progress()
        self._play()
        self._toast("Answer taken back: name this trick again")

    def skip(self) -> None:
        """Show the next trick; the skipped one comes back later instead of being dropped."""
        if self._current is not None:
            self._queue.append(self._current)
            self._next()

    def _unless_typing(self, slot: Callable[[], object]) -> Callable[[], None]:
        """``slot``, except while a name is typed in the search box (the keys type)."""

        def run() -> None:
            if not self._search.hasFocus():
                slot()

        return run

    def _start_search(self) -> None:
        if self._current is not None:
            self._search.setFocus()
            self._search.selectAll()

    def _escape(self) -> None:
        if self._search.hasFocus():
            self._search.clear()
            self.setFocus()
        else:
            self.back.emit()

    def _searched(self, text: str) -> None:
        """A name picked or typed in the search box answers the trick shown."""
        typed = text.strip()
        name = next((n for n in ALL_NAMES if n.lower() == typed.lower()), typed)
        self._search.clear()
        self.setFocus()
        if name:
            self.answer(name)

    def _save(self, answer: str) -> None:
        if self._current is None:
            return
        if time.monotonic() - self._shown_at < MIN_WATCH_S:
            self._toast("Too quick: watch the trick first, then answer")
            return
        info, trick = self._current
        shown = self._shown(trick)
        try:
            self._mine.note_name(
                info.path, trick.start, shown, answer, trick.turn, quad_axes=trick.quad_axes
            )
        except OSError as exc:
            self._about.setText(f"Could not save your answer: {exc}")
            return
        self._answered += 1
        self._last = (self._current, answer)
        self._items = [i for i in self._items if i is not self._current]
        said = shown if answer == "yes" else answer
        self._reorder()  # what the app shows, and so what teaches most, may have changed
        self._next()
        self._toast(f"Saved: {title(said)}   Backspace undoes it")

    def _shown(self, trick: Trick) -> str:
        return self._mine.learned().name(trick.name, trick.turn, trick.quad_axes)

    def _reorder(self) -> None:
        waiting = [i for i in self._items if i is not self._current]
        self._queue = teaching_order(waiting, self._mine.learned())

    def _toast(self, text: str) -> None:
        self._note.setText(text)
        QTimer.singleShot(
            2500, lambda: self._note.setText("") if self._note.text() == text else None
        )

    @staticmethod
    def _key(info: MediaInfo, trick: Trick) -> str:
        return f"{info.path}|{trick.start:.2f}"

    def _next(self) -> None:
        self._current = self._queue.pop(0) if self._queue else None
        self._show_progress()
        if self._current is None:
            self._video.stop()
            self._video.clear_picture()
            return
        self._play()

    def _play(self) -> None:
        if self._current is None:
            return
        info, trick = self._current
        self._shown_at = time.monotonic()
        start, end = self._windows.get(
            self._key(info, trick), (max(0.0, trick.start - LEAD_S), trick.end + AFTER_S)
        )
        self._video.play([Segment(info, start, end)], loop=True)
        self._guess.setText(f"The app says: {title(self._shown(trick))}")
        self._about.setText(
            f"{info.path.name}   {start // 60:.0f}:{start % 60:04.1f}   "
            f"{trick.end - trick.start:.1f} s"
        )

    def _show_progress(self) -> None:
        learned = self._mine.learned()
        taught = len(learned.examples)
        left = len(self._queue) + (1 if self._current is not None else 0)
        if self._current is None and self._waiting:
            text = "Finding the tricks in your clips. They show up as each clip is done."
        elif self._current is None:
            text = "No tricks left to label. Add more clips on step 1."
        else:
            text = (
                f"{plural(taught, 'answer')} teaching the names   ({plural(left, 'trick')} waiting)"
            )
            now, before, checked = learned.check()
            if checked >= CHECK_FROM:
                text += (
                    f"\nTested on your own answers: the app now gets {now} of {checked}"
                    f" right, {before} before your labels"
                )
        self._progress.setText(text)
        showing = self._current is not None
        for widget in (self._video, self._names, self._guess, self._about, self._right):
            widget.setVisible(showing)
        self._nothing.setVisible(not showing)
