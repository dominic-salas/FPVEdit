"""A clear outline around the button or list box the keyboard is on.

Style sheets can only recolour a button's own border, which is lost on buttons that already
have a coloured one. So one outline is drawn over whatever has the focus: just outside the
control where there is room, else just inside. Like in web browsers, only moving with the
keyboard shows it; a click does not."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QRect, QRectF, Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import QAbstractButton, QApplication, QComboBox, QWidget

WIDTH = 2
GAP = 2  # between the control and its outline
FOLLOWED = (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide)


class FocusRing(QWidget):
    """The outline of ``target``, a sibling lying over it that lets clicks through."""

    def __init__(self, target: QWidget, parent: QWidget) -> None:
        super().__init__(parent)
        self._target, self._parent = target, parent
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        target.installEventFilter(self)
        self._place()

    def _place(self) -> None:
        control, room = self._target.geometry(), self._parent.rect()
        out = GAP + WIDTH
        around = control.adjusted(-out, -out, out, out)
        # A control at its parent's edge (a tab in the header) has the outline inside.
        self.setGeometry(around if room.contains(around) else control & room)
        self.setVisible(self._target.isVisible())
        self.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in FOLLOWED:
            self._place()
        return False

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
            try:
                ring.hide()
                ring.deleteLater()
            except RuntimeError:  # deleted with the page it was on
                pass
        if not isinstance(new, (QAbstractButton, QComboBox)):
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
