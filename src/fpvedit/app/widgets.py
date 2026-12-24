"""Small helpers shared by the app's pages."""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QHideEvent, QMouseEvent, QResizeEvent, QWheelEvent
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)


def timecode(seconds: float) -> str:
    """'1:05.3': minutes and seconds to a tenth."""
    minutes, rest = divmod(max(0.0, seconds), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


class BusyBar(QWidget):
    """A thin bar and a line under it while something runs, so a wait never looks frozen:
    the bar pulses until there is a share done to show, then fills."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(4)
        self.bar.setRange(0, 0)
        self.line = QLabel()
        self.line.setProperty("role", "eyebrow")
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        column.addWidget(self.bar)
        column.addWidget(self.line)
        self.hide()

    def set(self, busy: bool, share: float = 0.0, text: str = "") -> None:
        """Show (``busy``) how much is done (0-1) and what is going on, or hide."""
        self.setVisible(busy)
        if share < 0.01:
            self.bar.setRange(0, 0)  # a moving busy bar
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(round(min(share, 1.0) * 1000))
        self.line.setText(text if busy else "")


class Caption(QLabel):
    """One line that is cut with an ellipsis when it does not fit, instead of making the
    window wider; the whole line is its tooltip. A coloured square can stand in it."""

    MARK = "■ "

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._lead = ""
        self._words = ""
        self._colour = ""

    def show_words(self, lead: str, words: str = "", colour: str = "") -> None:
        """``lead``, a square in ``colour`` if there is one, then ``words``."""
        self._lead, self._words, self._colour = lead, words, colour
        self.setToolTip(f"<span>{html.escape(self._joined())}</span>" if words else "")
        self.updateGeometry()
        self._fit()

    def _joined(self) -> str:
        mark = self.MARK if self._colour else ""
        return f"{self._lead}   {mark}{self._words}" if self._words else self._lead

    def _fit(self) -> None:
        """Shorten the plain words first, then add the colour, so no tag is ever cut."""
        shown = self.fontMetrics().elidedText(
            self._joined(), Qt.TextElideMode.ElideRight, max(0, self.width() - 2)
        )
        text = html.escape(shown).replace("  ", "&nbsp; ")
        if self._colour:
            square = f"<span style='color:{self._colour}'>■</span>"
            text = text.replace("■", square, 1)
        self.setText(text)

    def sizeHint(self) -> QSize:
        width = self.fontMetrics().horizontalAdvance(self._joined()) + 4
        return QSize(width, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            self._fit()


def scrolling(content: QWidget) -> QScrollArea:
    """``content``, scrolled up and down when there is no room for all of it."""
    area = QScrollArea()
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(content)
    return area


class SeekSlider(QSlider):
    """A slider that jumps to where it is clicked and can be dragged on from there."""

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the page's own keys move the video

    def _go_to(self, event: QMouseEvent) -> None:
        share = event.position().x() / max(1, self.width() - 1)
        span = self.maximum() - self.minimum()
        there = self.minimum() + round(min(1.0, max(0.0, share)) * span)
        if there == self.sliderPosition():
            self.sliderMoved.emit(there)  # Qt says nothing, but the video must stop here
        self.setSliderPosition(there)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)  # so that `sliderMoved` is sent
            self._go_to(event)
        else:
            event.ignore()

    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()  # it would move the handle without the video

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        if self.isSliderDown():  # hidden during a drag, so no release will come
            self.blockSignals(True)
            self.setSliderDown(False)
            self.blockSignals(False)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.isSliderDown():
            self._go_to(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)  # sends `sliderReleased`


def restyle(widget: QWidget, name: str, value: object) -> None:
    """Change a style-sheet property and repaint the widget with it."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def button(text: str, slot: Callable[[], object], *, primary: bool = False) -> QPushButton:
    widget = QPushButton(text)
    if primary:
        widget.setProperty("primary", True)
    widget.clicked.connect(slot)
    return widget
