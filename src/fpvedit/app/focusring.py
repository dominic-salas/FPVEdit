"""A clear outline around the button, list or slider the keyboard is on.

Style sheets can only recolour a button's own border, which is lost on buttons that already
have a coloured one. So one outline is drawn over whatever has the focus: just outside the
control, or just inside it at the edge of the window or of a scrolled area. Like in web browsers,
only moving with the keyboard shows it; a click does not."""

from __future__ import annotations

import contextlib

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QSlider,
    QWidget,
)

WIDTH = 2
GAP = 2  # between the control and its outline
FOLLOWED = (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide)
OUTLINED = (QAbstractButton, QComboBox, QAbstractItemView, QSlider)


def _around(target: QWidget, parent: QWidget) -> QRect:
    """Where the outline of ``target`` lies in ``parent``, one of the widgets it is in."""
    out = GAP + WIDTH
    control = QRect(target.mapTo(parent, QPoint(0, 0)), target.size())
    return control.adjusted(-out, -out, out, out)


def _roomy_parent(target: QWidget, parent: QWidget) -> QWidget:
    """The nearest widget around ``target`` with room for an outline outside it: a button in
    the corner of its layout has none in ``parent``. ``parent`` itself when there is none."""
    widget: QWidget | None = parent
    while widget is not None:
        if widget.rect().contains(_around(target, widget)):
            return widget
        above = widget.parentWidget()
        if widget.isWindow() or isinstance(above, QAbstractScrollArea):
            break  # what is scrolled out of sight must not be outlined
        widget = above
    return parent


class FocusRing(QWidget):
    """The outline of ``target``, lying over it in ``parent`` and letting clicks through."""

    def __init__(self, target: QWidget, parent: QWidget) -> None:
        parent = _roomy_parent(target, parent)
        super().__init__(parent)
        # The parent is not kept: that would hold a closed window until the focus next moves,
        # and free it in the middle of that move, which crashes Qt.
        self._target = target
        self._dismissed = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        moving: QWidget | None = target  # it moves with any widget between it and the parent
        while moving is not None and moving is not parent:
            moving.installEventFilter(self)
            moving = moving.parentWidget()
        self._place()

    def _place(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        around, room = _around(self._target, parent), parent.rect()
        out = GAP + WIDTH
        # A control at the edge of the window (a tab in the header) has the outline inside.
        inside = around.adjusted(out, out, -out, -out) & room
        self.setGeometry(around if room.contains(around) else inside)
        self.setVisible(self._target.isVisible())
        self.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in FOLLOWED and not self._dismissed:
            self._place()
        return False

    def dismiss(self) -> None:
        """Gone at once; until Qt deletes it, it no longer follows a control that may be gone."""
        self._dismissed = True
        self.hide()
        self.deleteLater()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QApplication.palette().color(QPalette.ColorRole.Text), WIDTH))
        half = WIDTH / 2
        area = QRectF(QRect(self.rect())).adjusted(half, half, -half, -half)
        painter.drawRoundedRect(area, 4, 4)
        painter.end()


class _Follower(QObject):
    """Moves the outline along with the keyboard focus."""

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)
        self._ring: FocusRing | None = None
        app.focusChanged.connect(self._moved)

    def _moved(self, old: QWidget | None, new: QWidget | None) -> None:
        ring, self._ring = self._ring, None
        if ring is not None:
            with contextlib.suppress(RuntimeError):  # deleted with the page it was on
                ring.dismiss()
        if not isinstance(new, OUTLINED) or new.window().windowType() == Qt.WindowType.Popup:
            return
        parent = new.parentWidget()
        # Qt marks the window while the focus is moved by the keyboard.
        by_keyboard = new.window().testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange)
        if parent is not None and by_keyboard:
            self._ring = FocusRing(new, parent)


_follower: _Follower | None = None


def install(app: QApplication) -> None:
    """Outline what has the keyboard focus from now on; calling it again changes nothing."""
    global _follower
    if _follower is None:
        _follower = _Follower(app)
