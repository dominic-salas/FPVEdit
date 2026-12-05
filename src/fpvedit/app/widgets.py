"""Small helpers shared by the app's pages."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget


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
        self.line.setText(text.upper() if busy else "")


def button(text: str, slot: Callable[[], object], *, primary: bool = False) -> QPushButton:
    widget = QPushButton(text)
    if primary:
        widget.setProperty("primary", True)
    widget.clicked.connect(slot)
    return widget
