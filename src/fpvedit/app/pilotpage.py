"""The FlowFlight page: the combo sounds its videos play, Freestyle and Flow over time, a
scorecard for every flight, and the tricks in them (`trickspage.py`)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QHideEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fpvedit.app.homepage import FLOWFLIGHT
from fpvedit.app.theme import DARK, Palette
from fpvedit.app.trickspage import TricksPanel
from fpvedit.app.widgets import button, plural, restyle, scrolling
from fpvedit.badges import challenge_done, earned, recap, weekly_challenge
from fpvedit.combo import shorten_chain
from fpvedit.history import (
    Flight,
    FlightHistory,
    Summary,
    best_combo,
    best_line,
    insight,
    leaderboard,
    summarise,
)
from fpvedit.media import Tools

CONDITIONS = (("Any light", None), ("Daylight", "daylight"), ("Low light", "low light"))
PARTS = (  # of a score: its field, its name and what it says
    ("difficulty", "Difficulty", "How much you flip, roll and spin per minute"),
    ("variety", "Variety", "How many different turns you use, and how evenly"),
    ("linking", "Linking", "How often one turn follows the last without a long gap"),
    ("continuity", "Continuity", "How much of the flight has no idling or long lulls"),
    ("smoothness", "Smoothness", "How clean the turning is, without shakes and corrections"),
)
SCORED_IN = {"difficulty": "Freestyle", "variety": "Freestyle", "linking": "Freestyle"}
LABEL_WIDTH = 96
BLOCKS = 20  # in a score part's bar
LIST_HEIGHT = 240  # its own, so the list scrolls inside the page that scrolls


def _label(text: str = "", role: str = "eyebrow") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    return widget


def describe_sounds(on: bool, own: int, folder: Path | None) -> str:
    """What the combo sounds do in this pilot's videos: the app's, or the pilot's ``own``
    files in ``folder`` (`streak.py`)."""
    if not on:
        return "Combo sounds are off. Turn them on in Menu > Settings."
    heard = "Combo sounds are on in Save replay and Save score clip: each trick in a combo lands"
    if own == 1:
        return f"{heard} with your sound."
    if own:
        return f"{heard} with the next of your {own} sounds, and the last one repeats."
    where = f" To use your own, put sound files named 1, 2, 3 and so on in {folder}"
    return f"{heard} a step higher, and the top sound repeats.{where if folder else ''}"


VIEWS = (
    ("Newest first", None),
    ("Best freestyle first", "freestyle"),
    ("Best flow first", "flow"),
)


class TrendChart(QWidget):
    """Freestyle and Flow levels, flight by flight, on one 0-100 scale."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary: Summary | None = None
        self._theme = DARK
        self.setMinimumHeight(150)

    def set_palette(self, palette: Palette) -> None:
        self._theme = palette
        self.update()

    def show_summary(self, summary: Summary | None) -> None:
        self._summary = summary
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        summary = self._summary
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        faint = QColor(self._theme.muted)
        area = QRectF(self.rect()).adjusted(30, 22, -12, -22)
        for value in (0, 50, 100):
            y = area.bottom() - area.height() * value / 100
            painter.setPen(QPen(palette.color(QPalette.ColorRole.AlternateBase), 1))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(faint)
            painter.drawText(QRectF(0, y - 8, 24, 16), Qt.AlignmentFlag.AlignRight, str(value))
        if summary is None:
            painter.end()
            return
        count = len(summary.freestyle)
        step = area.width() / max(1, count - 1)
        if summary.baseline < count:
            x = area.left() + step * (summary.baseline - 1)
            painter.setPen(QPen(faint, 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            painter.drawText(
                QRectF(x + 6, area.top() - 18, 160, 16),
                Qt.AlignmentFlag.AlignLeft,
                "After first import",
            )
        accent = QColor(FLOWFLIGHT.colour(self._theme))
        text = palette.color(QPalette.ColorRole.Text)
        self._line(painter, summary.freestyle, area, step, accent)
        self._line(painter, summary.flow, area, step, text)
        painter.setPen(accent)
        painter.drawText(QRectF(area.left(), self.height() - 18, 90, 16), 0, "Freestyle")
        painter.setPen(text)
        painter.drawText(QRectF(area.left() + 92, self.height() - 18, 90, 16), 0, "Flow")
        painter.end()

    @staticmethod
    def _line(
        painter: QPainter, values: Sequence[float], area: QRectF, step: float, colour: QColor
    ) -> None:
        points = [
            QPointF(area.left() + step * i, area.bottom() - area.height() * value / 100)
            for i, value in enumerate(values)
        ]
        painter.setPen(QPen(colour, 2))
        if len(points) == 1:
            painter.setBrush(colour)
            painter.drawEllipse(points[0], 3, 3)
            painter.setBrush(Qt.BrushStyle.NoBrush)
        else:
            painter.drawPolyline(QPolygonF(points))


class PartBar(QWidget):
    """One named part of a score, 0-100."""

    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name = name
        self._value = 0.0
        self._theme = DARK
        self.setFixedHeight(22)

    def set_palette(self, palette: Palette) -> None:
        self._theme = palette
        self.update()

    def show_value(self, value: float) -> None:
        self._value = value
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        palette = self.palette()
        painter.setPen(palette.color(QPalette.ColorRole.Text))
        height = self.height()
        painter.drawText(
            QRectF(0, 0, LABEL_WIDTH, height), Qt.AlignmentFlag.AlignVCenter, self._name
        )
        right = self.width() - 34
        width = max(0, right - LABEL_WIDTH)
        # Blocks, like the bars of an 8-bit game: one for each five points.
        step = width // BLOCKS
        empty = palette.color(QPalette.ColorRole.AlternateBase)
        accent = QColor(FLOWFLIGHT.colour(self._theme))
        for block in range(BLOCKS):
            full = self._value >= (block + 0.5) * 100 / BLOCKS
            left = LABEL_WIDTH + block * step
            painter.fillRect(left, height // 2 - 4, step - 2, 8, accent if full else empty)
        painter.drawText(
            QRectF(right, 0, 34, height),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            f"{self._value:.0f}",
        )
        painter.end()


class PilotPage(QWidget):
    """``back`` when the user leaves."""

    back = Signal()
    add_flights = Signal()
    add_folder = Signal()
    turn_on = Signal()  # score flights again (Settings turned it off)
    replay = Signal(object)  # a Flight whose replay the user wants made
    score_clip = Signal(object)  # a Flight whose best combo the user wants as a clip

    def __init__(
        self,
        history: FlightHistory,
        show_back: bool = True,
        parent: QWidget | None = None,
        tools: Tools | None = None,
    ) -> None:
        super().__init__(parent)
        self._history = history
        self._flights: list[Flight] = []
        self._shown: list[Flight] = []
        self._rows: list[Flight] = []
        self._current: Flight | None = None

        self._filter = QComboBox()
        for text, value in CONDITIONS:
            self._filter.addItem(text, value)
        self._filter.currentIndexChanged.connect(lambda _: self._apply_filter())
        top = QHBoxLayout()
        if show_back:
            top.addWidget(button("←  Clips", self.back.emit))
        self._add = button("Add flights", self.add_flights.emit)
        self._add.setToolTip("Score recordings here. FPVEdit lists them too.")
        top.addWidget(self._add)
        top.addWidget(button("Add a folder", self.add_folder.emit))
        top.addStretch(1)
        self._tricks_button = QPushButton("Tricks")
        self._tricks_button.setToolTip("Every trick the app names, with your best one of each")
        self._tricks_button.clicked.connect(self._toggle_tricks)
        top.addWidget(self._tricks_button)
        top.addWidget(self._filter)

        self._sounds = _label("", "hero")
        self._sounds.setWordWrap(True)
        self._sounds.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.show_sounds(True, 0, None)

        self._status = _label("", "muted")  # what is being read, or could not be
        self._status.setWordWrap(True)
        self._turn_on = button("Turn scoring on", self.turn_on.emit)
        status = QHBoxLayout()
        status.setSpacing(12)
        status.addWidget(self._status, 1)
        status.addWidget(self._turn_on)
        self.show_status("", scoring=True)

        stats = QHBoxLayout()
        stats.setSpacing(32)
        self._stats: dict[str, QLabel] = {}
        self._changes: dict[str, QLabel] = {}
        self._columns: dict[str, QWidget] = {}
        for key, title in (
            ("freestyle", "Freestyle"),
            ("flow", "Flow"),
            ("best", "Best freestyle / flow"),
            ("line", "Best line"),
            ("combo", "Best combo"),
            ("flights", "Flights counted"),
        ):
            holder = QWidget()
            self._columns[key] = holder
            column = QVBoxLayout(holder)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(2)
            column.addWidget(_label(title))
            self._stats[key] = _label("-", "stat")
            column.addWidget(self._stats[key])
            self._changes[key] = _label("", "hint")
            column.addWidget(self._changes[key])
            stats.addWidget(holder)
        stats.addStretch(1)

        self._recap = _label("", "hint")
        self._recap.setWordWrap(True)
        self._badges = _label("", "hint")
        self._badges.setWordWrap(True)
        self._challenge = _label("", "hint")
        self._challenge.setWordWrap(True)
        self._chart = TrendChart()
        self._insight = _label("", "hint")
        self._insight.setWordWrap(True)
        note = _label(
            "An estimate from the motion in your recordings, compared only with your own "
            "flights. Trick names describe how the camera turned; they are not recognised "
            "tricks.",
            "hint",
        )
        note.setWordWrap(True)

        self._view = QComboBox()
        for text, value in VIEWS:
            self._view.addItem(text, value)
        self._view.currentIndexChanged.connect(lambda _: self._fill_list())
        self._list = QListWidget()
        self._list.setMinimumHeight(LIST_HEIGHT)
        self._list.currentRowChanged.connect(self._select)

        self._card_title = _label("", "data")
        self._card_title.setWordWrap(True)
        self._card_scores = _label("", "stat")
        self._reason = _label("", "hint")
        self._reason.setWordWrap(True)
        self._bars = {key: PartBar(name) for key, name, _ in PARTS}
        for key, _, meaning in PARTS:
            self._bars[key].setToolTip(f"{meaning}. Part of {SCORED_IN.get(key, 'Flow')}.")
        self._facts = _label("", "hint")
        self._facts.setWordWrap(True)
        self._combo = _label("", "stat")
        self._combo_chain = _label("", "hint")
        self._combo_chain.setWordWrap(True)
        self._replay = QPushButton("Save replay")
        self._replay.setToolTip(
            "Makes a video of the whole flight with your combo sounds as the tricks land, and "
            "their names and points drawn over it. The recording itself is not changed."
        )
        self._replay.clicked.connect(self._ask_replay)
        self._replay.hide()
        self._clip = QPushButton("Save score clip")
        self._clip.setToolTip(
            "Makes a 15 to 30 second vertical video of the best combo with your combo sounds, "
            "to post if you want to. Nothing is uploaded."
        )
        self._clip.clicked.connect(self._ask_clip)
        self._clip.hide()
        self._anyway = QPushButton("Count it anyway")
        self._anyway.clicked.connect(self._toggle_anyway)
        self._anyway.hide()
        self._remove = QPushButton("Remove flight…")
        self._remove.setToolTip("Takes it out of your history. The recording is not deleted.")
        self._remove.clicked.connect(self._ask_remove)
        self._remove.hide()
        self._share = QPushButton("Save score card")
        self._share.setToolTip("Saves a picture to post if you want to. Nothing is uploaded.")
        self._share.clicked.connect(self._choose_card_file)
        self._share.hide()

        card = QFrame()
        self._card = card
        card.setFixedWidth(356)
        card_layout = QVBoxLayout(card)
        self._card_layout = card_layout
        card_layout.setContentsMargins(16, 0, 16, 0)
        card_layout.setSpacing(8)
        card_layout.addWidget(self._card_title)
        card_layout.addWidget(self._card_scores)
        card_layout.addWidget(self._reason)
        for pair in ((self._replay, self._clip), (self._share, self._anyway)):
            row = QHBoxLayout()
            row.setSpacing(8)
            for item in pair:
                row.addWidget(item)
            card_layout.addLayout(row)
        for bar in self._bars.values():
            card_layout.addWidget(bar)
        card_layout.addWidget(self._facts)
        card_layout.addWidget(self._combo)
        card_layout.addWidget(self._combo_chain)
        card_layout.addWidget(self._remove, 0, Qt.AlignmentFlag.AlignLeft)
        card_layout.addStretch(1)

        rows = QVBoxLayout()
        rows.addWidget(self._view)
        rows.addWidget(self._list, 1)
        flights = QWidget()
        lower = QHBoxLayout(flights)
        lower.setContentsMargins(0, 0, 0, 0)
        lower.addLayout(rows, 1)
        lower.addWidget(card)
        self._tricks = TricksPanel(tools)
        self._lower = QStackedWidget()
        self._lower.addWidget(flights)
        self._lower.addWidget(self._tricks)

        page = QWidget()
        self._scroll = scrolling(page)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._scroll)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(12)
        layout.addLayout(top)
        layout.addWidget(self._sounds)
        layout.addLayout(status)
        layout.addLayout(stats)
        layout.addWidget(self._recap)
        layout.addWidget(self._badges)
        layout.addWidget(self._challenge)
        layout.addWidget(self._chart, 1)
        layout.addWidget(self._insight)
        layout.addWidget(self._lower, 1)
        layout.addWidget(note)

    def _toggle_tricks(self) -> None:
        """Switch the lower half between the flight list and the tricks."""
        showing = self._lower.currentIndex() == 1
        self._lower.setCurrentIndex(0 if showing else 1)
        self._tricks_button.setText("Tricks" if showing else "Flights")
        if showing:
            self._tricks.stop()
        else:
            self._tricks.show_flights(self._shown)

    def show_sounds(self, on: bool, own: int, folder: Path | None) -> None:
        self._sounds.setText(describe_sounds(on, own, folder))

    def show_status(self, text: str, *, scoring: bool) -> None:
        """What is being read or could not be; with ``scoring`` off, that and a way back."""
        if not scoring:
            text = "Scoring is turned off in Settings, so new flights get no score."
        self._status.setText(text)
        self._status.setVisible(bool(text))
        self._turn_on.setVisible(not scoring)

    def hideEvent(self, event: QHideEvent) -> None:
        self._tricks.stop()
        super().hideEvent(event)

    def set_palette(self, palette: Palette) -> None:
        self._chart.set_palette(palette)
        for bar in self._bars.values():
            bar.set_palette(palette)

    def refresh(self) -> None:
        """Read the saved flights again; the flight being looked at stays open."""
        looking_at = self._current.id if self._current is not None else None
        self._flights = self._history.flights()
        restyle(self._add, "primary", not self._flights)
        self._apply_filter()
        rows = [flight.id for flight in self._rows]
        if looking_at in rows:
            self._list.setCurrentRow(rows.index(looking_at))

    def _apply_filter(self) -> None:
        wanted = self._filter.currentData()
        self._shown = [f for f in self._flights if wanted is None or f.conditions == wanted]
        summary = summarise(self._shown)
        self._chart.show_summary(summary)
        self._insight.setText(insight(self._shown) if summary else "Add flights to score them.")
        self._show_stats(summary)
        self._show_extras(date.today())
        self._fill_list()
        if self._lower.currentIndex() == 1:
            self._tricks.show_flights(self._shown)

    def _show_extras(self, today: date) -> None:
        """The last import's recap, the badges earned and this week's challenge, from all
        the flights whatever the filter."""
        self._recap.setText(recap(self._flights))
        got = earned(self._flights)
        self._badges.setText("Badges  " + "  ·  ".join(e.badge.name for e in got) if got else "")
        self._badges.setToolTip(
            "\n".join(f"{e.badge.name}: {e.badge.how} (first in {e.flight.name})" for e in got)
        )
        challenge = weekly_challenge(today)
        done = challenge_done(self._flights, today)
        self._challenge.setText(
            f"This week  {challenge.text}"
            + (f"  ·  DONE in {done.name}" if done is not None else "")
        )

    def _fill_list(self) -> None:
        """The flights newest first, or the leaderboard: the flights that count, best first."""
        score = self._view.currentData()
        self._rows = leaderboard(self._shown, score) if score else list(reversed(self._shown))
        self._list.blockSignals(True)
        self._list.clear()
        for place, flight in enumerate(self._rows, 1):
            text = self._row_text(flight)
            self._list.addItem(QListWidgetItem(f"{place}.  {text}" if score else text))
        self._list.blockSignals(False)
        if self._rows:
            scored = (i for i, f in enumerate(self._rows) if f.status == "scored")
            self._list.setCurrentRow(next(scored, 0))
        else:
            self._clear_card()

    def _show_stats(self, summary: Summary | None) -> None:
        best = best_combo(self._shown)
        self._columns["combo"].setVisible(best is not None)
        if best is not None:
            self._stats["combo"].setText(f"{best[1].points:,}")
            self._changes["combo"].setText(best[1].word)
        if summary is None:
            self._columns["line"].hide()
            for label in self._stats.values():
                label.setText("-")
            for label in self._changes.values():
                label.setText("")
            return
        self._stats["freestyle"].setText(f"{summary.freestyle[-1]:.0f}")
        self._stats["flow"].setText(f"{summary.flow[-1]:.0f}")
        self._stats["best"].setText(f"{summary.best_freestyle:.0f} / {summary.best_flow:.0f}")
        self._stats["flights"].setText(str(summary.flights))
        line = best_line(self._shown)
        self._columns["line"].setVisible(line is not None)
        if line is not None:
            minutes, seconds = divmod(round(line), 60)
            self._stats["line"].setText(f"{minutes}:{seconds:02d}")
        beyond = summary.flights > summary.baseline
        for key, level, start in (
            ("freestyle", summary.freestyle[-1], summary.start_freestyle),
            ("flow", summary.flow[-1], summary.start_flow),
        ):
            self._changes[key].setText(
                f"{level - start:+.0f} since your first import" if beyond else "starting level"
            )

    @staticmethod
    def _row_text(flight: Flight) -> str:
        if flight.status != "scored":
            return f"{flight.name}   Not scored: {flight.status}"
        scores = f"{flight.freestyle:.0f} / {flight.flow:.0f}"
        if flight.disqualified:
            mark = "Counted by you" if flight.count_anyway else "Disqualified"
            return f"{flight.name}   {scores}   {mark}"
        return f"{flight.name}   {scores}"

    def _select(self, row: int) -> None:
        if not 0 <= row < len(self._rows):
            self._clear_card()
            return
        flight = self._rows[row]
        self._current = flight
        self._card_title.setText(flight.name)
        scored = flight.status == "scored"
        self._card_scores.setText(f"{flight.freestyle:.0f} / {flight.flow:.0f}" if scored else "-")
        if flight.disqualified:
            self._reason.setText(f"Disqualified: {flight.disqualified}")
        elif scored:
            self._reason.setText("")
        else:
            self._reason.setText(f"Not scored: {flight.status}.")
        for key, bar in self._bars.items():
            bar.show_value(float(getattr(flight, key)))
            bar.setVisible(scored)
        minutes, seconds = divmod(round(flight.flying_s), 60)
        self._facts.setText(
            f"{plural(flight.turns, 'turn')}, "
            f"{flight.crashes} crash{'' if flight.crashes == 1 else 'es'}, "
            f"{minutes}:{seconds:02d} of flying, "
            f"{flight.conditions}."
            if scored
            else f"{minutes}:{seconds:02d} of flying, {flight.conditions}."
        )
        self._show_combo(flight)
        self._anyway.setVisible(bool(flight.disqualified))
        self._share.setVisible(flight.counts)
        self._remove.show()
        self._anyway.setText("Stop counting it" if flight.count_anyway else "Count it anyway")

    def _show_combo(self, flight: Flight) -> None:
        run = flight.combo_run
        top = run.best if run is not None else None
        if run is None or top is None:
            self._combo.setText("")
            self._combo_chain.setText("")
        else:
            record = best_combo(self._flights)
            mark = "  ·  Your best" if record is not None and record[0].id == flight.id else ""
            self._combo.setText(f"{top.points:,}")
            self._combo_chain.setText(
                f"Best combo  {top.word}{mark}\n{shorten_chain(top.chain, 55)}\n"
                f"{plural(len(run.combos), 'combo')}, {run.total:,} points in all."
            )
        self._replay.setVisible(run is not None and bool(flight.source))
        self._clip.setVisible(top is not None and bool(flight.source))

    def _ask_replay(self) -> None:
        if self._current is not None:
            self.replay.emit(self._current)

    def _ask_clip(self) -> None:
        if self._current is not None:
            self.score_clip.emit(self._current)

    def _clear_card(self) -> None:
        self._current = None
        self._combo.setText("")
        self._combo_chain.setText("")
        self._replay.hide()
        self._clip.hide()
        self._card_title.setText("")
        self._card_scores.setText("")
        self._reason.setText("")
        self._facts.setText("")
        self._anyway.hide()
        self._share.hide()
        self._remove.hide()
        for bar in self._bars.values():
            bar.hide()

    def _choose_card_file(self) -> None:
        name = self._current.name if self._current else "flight"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save score card", f"{Path(name).stem} score.png", "PNG image (*.png)"
        )
        if path:
            self.save_card(Path(path))

    def save_card(self, path: Path) -> bool:
        """The selected flight's card as a picture, without the buttons on it."""
        every = (self._anyway, self._share, self._replay, self._clip, self._remove)
        buttons = [b for b in every if b.isVisible()]
        for item in buttons:
            item.hide()
        margins = self._card_layout.contentsMargins()
        self._card_layout.setContentsMargins(16, 16, 16, 16)
        self._card_layout.activate()  # what is below moves up into their place
        height = self._card_layout.totalHeightForWidth(self._card.width())
        saved = self._card.grab(QRect(0, 0, self._card.width(), height)).save(str(path))
        self._card_layout.setContentsMargins(margins)
        for item in buttons:
            item.show()
        return saved

    def _ask_remove(self) -> None:
        flight = self._current
        if flight is None:
            return
        answer = QMessageBox.question(
            self,
            "Remove flight",
            f"Remove {flight.name} from your flights? Its scores no longer count. The "
            "recording itself is not deleted; adding it here again scores it again.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._history.remove(flight.id)
            self.refresh()

    def _toggle_anyway(self) -> None:
        if self._current is not None:
            self._history.count_anyway(self._current.id, not self._current.count_anyway)
            self.refresh()
