"""Things drawn in code: the dot-matrix names of the app and its modules, and the status dot.
Their logos are in `brand.py`."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from fpvedit.app.theme import DARK

# A 5-dot-wide dot-matrix face, kept for the names of the app and its modules only; all
# other text is in the theme's fonts. Drawn as dots, so it needs no font file. Rows 0-1 hold
# ascenders, rows 2-6 the x-height (the baseline is row 6) and rows 7-8 descenders, so every
# lowercase letter lines up. Letters not listed are left blank.
X_TOP, BASELINE, ROWS = 2, 6, 9
GLYPHS: dict[str, tuple[str, ...]] = {
    "a": (".....", ".....", ".###.", "....#", ".####", "#...#", ".####", ".....", "....."),
    "d": ("....#", "....#", ".####", "#...#", "#...#", "#...#", ".####", ".....", "....."),
    "e": (".....", ".....", ".###.", "#...#", "#####", "#....", ".###.", ".....", "....."),
    "f": ("..##.", ".#...", "####.", ".#...", ".#...", ".#...", ".#...", ".....", "....."),
    "g": (".....", ".....", ".####", "#...#", "#...#", "#...#", ".####", "....#", ".###."),
    "h": ("#....", "#....", "####.", "#...#", "#...#", "#...#", "#...#", ".....", "....."),
    "i": ("..#..", ".....", ".##..", "..#..", "..#..", "..#..", ".###.", ".....", "....."),
    "k": ("#....", "#....", "#..#.", "#.#..", "##...", "#.#..", "#..#.", ".....", "....."),
    "l": (".##..", "..#..", "..#..", "..#..", "..#..", "..#..", ".###.", ".....", "....."),
    "n": (".....", ".....", "####.", "#...#", "#...#", "#...#", "#...#", ".....", "....."),
    "o": (".....", ".....", ".###.", "#...#", "#...#", "#...#", ".###.", ".....", "....."),
    "p": (".....", ".....", "####.", "#...#", "#...#", "#...#", "####.", "#....", "#...."),
    "r": (".....", ".....", "#.##.", "##..#", "#....", "#....", "#....", ".....", "....."),
    "t": (".#...", ".#...", "####.", ".#...", ".#...", ".#..#", "..##.", ".....", "....."),
    "v": (".....", ".....", "#...#", "#...#", "#...#", ".#.#.", "..#..", ".....", "....."),
    "w": (".....", ".....", "#...#", "#...#", "#.#.#", "#.#.#", ".#.#.", ".....", "....."),
}


SOLID_CELL = 4


def name_columns(text: str) -> int:
    """How many dots wide a name is."""
    return 6 * len(text) - 1


def draw_name(
    painter: QPainter, text: str, cell: int, colour: QColor, accent: QColor, accent_from: int
) -> None:
    solid = cell <= SOLID_CELL  # separate dots this small read as an optical illusion
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, not solid)
    painter.setPen(Qt.PenStyle.NoPen)
    radius = cell * 0.36
    for index, letter in enumerate(text):
        painter.setBrush(accent if index >= accent_from else colour)
        for y, row in enumerate(GLYPHS.get(letter, ())):
            for x, bit in enumerate(row):
                if bit != "#":
                    continue
                left = (index * 6 + x) * cell
                if solid:
                    painter.drawRect(left, y * cell, cell, cell)
                else:
                    centre = QPointF(left + 0.5 * cell, (y + 0.5) * cell)
                    painter.drawEllipse(centre, radius, radius)


class DotTitle(QWidget):
    """Lowercase text drawn as a grid of dots, in the accent colour from ``accent_from`` on."""

    def __init__(
        self,
        text: str,
        cell: int = 7,
        parent: QWidget | None = None,
        accent_from: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._text = text.lower()
        self._cell = cell
        self._colour = QColor(DARK.text)
        self._accent = self._colour
        self._accent_from = len(self._text) if accent_from is None else accent_from
        self.setFixedSize(name_columns(self._text) * cell, ROWS * cell)

    def set_cell(self, cell: int) -> None:
        if cell != self._cell:
            self._cell = cell
            self.setFixedSize(name_columns(self._text) * cell, ROWS * cell)
            self.update()

    def set_colour(self, colour: str, accent: str | None = None) -> None:
        self._colour = QColor(colour)
        self._accent = QColor(accent or colour)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        if not self.isEnabled():
            painter.setOpacity(0.35)
        draw_name(painter, self._text, self._cell, self._colour, self._accent, self._accent_from)
        painter.end()


class StatusDot(QWidget):
    """A small dot: still and grey when idle, pulsing in the accent colour while busy."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self._idle = QColor(DARK.muted)
        self._accent = QColor(DARK.accent)
        self._busy = False
        self._phase = 0
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)

    def set_colours(self, idle: str, accent: str) -> None:
        self._idle, self._accent = QColor(idle), QColor(accent)
        self.update()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 1) % 30
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        colour = QColor(self._accent if self._busy else self._idle)
        if self._busy:
            colour.setAlphaF(0.35 + 0.65 * abs(15 - self._phase) / 15)
        painter.setBrush(colour)
        painter.drawEllipse(QPointF(5, 5), 3.5, 3.5)
        painter.end()
