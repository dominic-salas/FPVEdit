"""The Tricks panel of the Pilot page: one card per trick the app names, with what it looks
like through the camera, how often it shows up in the pilot's flights, and their best one
playing on a loop."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fpvedit.app.preview import PreviewView, Segment
from fpvedit.combo import title
from fpvedit.errors import FPVEditError
from fpvedit.history import Flight
from fpvedit.media import MediaInfo, Tools, probe
from fpvedit.trickbook import ENTRIES, Entry, Sighting, sightings

LEAD_S = 1.0  # shown before the trick starts ...
AFTER_S = 0.8  # ... and after it lands


def _label(text: str = "", role: str = "hint") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("role", role)
    widget.setWordWrap(True)
    return widget


def card_rows(found: dict[str, Sighting]) -> list[tuple[Entry, Sighting | None]]:
    """The tricks to list: the ones in the pilot's flights first, most seen first, then
    the rest of the tricks the app names."""
    named = [entry for entry in ENTRIES if entry.named]
    seen = sorted((e for e in named if e.name in found), key=lambda e: -found[e.name].count)
    rest = [e for e in named if e.name not in found]
    return [(e, found[e.name]) for e in seen] + [(e, None) for e in rest]


def example_span(sighting: Sighting) -> tuple[float, float]:
    """The part of the recording that shows the trick, with a little before and after."""
    trick = sighting.trick
    return max(0.0, trick.start - LEAD_S), trick.end + AFTER_S


class TricksPanel(QWidget):
    def __init__(self, tools: Tools | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tools = tools
        self._rows: list[tuple[Entry, Sighting | None]] = []
        self._infos: dict[str, MediaInfo] = {}
        self._list = QListWidget()
        self._list.setFixedWidth(300)
        self._list.currentRowChanged.connect(self._select)
        self._name = _label("", "stat")
        self._count = _label("", "eyebrow")
        self._looks = _label()
        self._where = _label()
        self._player = PreviewView(tools) if tools is not None else None
        card = QVBoxLayout()
        card.setSpacing(8)
        card.addWidget(self._name)
        card.addWidget(self._count)
        card.addWidget(self._looks)
        if self._player is not None:
            card.addWidget(self._player, 1)
        card.addWidget(self._where)
        card.addStretch(0 if self._player is not None else 1)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        layout.addWidget(self._list)
        layout.addLayout(card, 1)

    def show_flights(self, flights: Sequence[Flight]) -> None:
        """List the tricks with the pilot's own examples from ``flights``."""
        row = self._list.currentRow()
        looking_at = self._rows[row] if 0 <= row < len(self._rows) else None
        self._rows = card_rows(sightings(flights))
        self._list.blockSignals(True)
        self._list.clear()
        for entry, seen in self._rows:
            count = f"{seen.count}x" if seen else "not yet"
            self._list.addItem(QListWidgetItem(f"{title(entry.name)}   {count}"))
        self._list.blockSignals(False)
        if not self._rows:
            return
        names = [entry.name for entry, _ in self._rows]
        kept = names.index(looking_at[0].name) if looking_at and looking_at[0].name in names else 0
        self._list.blockSignals(True)
        self._list.setCurrentRow(kept)
        self._list.blockSignals(False)
        if self._rows[kept] != looking_at or not self._playing():
            self._select(kept)  # else its example goes on playing

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._playing():
            self._select(self._list.currentRow())

    def _playing(self) -> bool:
        return self._player is not None and self._player.playing

    def stop(self) -> None:
        if self._player is not None:
            self._player.stop()

    def _select(self, row: int) -> None:
        if not 0 <= row < len(self._rows):
            return
        entry, seen = self._rows[row]
        self._name.setText(title(entry.name))
        self._looks.setText(entry.looks)
        if seen is None:
            self._count.setText("Not in your flights yet")
            self._where.setText("Land one and it shows up here.")
            if self._player is not None:
                self._player.clear_picture()
                self._player.hide()  # no black box for a trick with no example
            return
        times = "once" if seen.count == 1 else f"{seen.count} times"
        self._count.setText(f"In your flights {times}")
        start, end = example_span(seen)
        self._where.setText(
            f"Your best one: {seen.flight.name} at {int(start // 60)}:{int(start % 60):02d}"
        )
        if not self.isVisible():
            return  # it plays once it is seen
        info = self._info(seen.flight)
        if self._player is None or info is None:
            return
        self._player.show()
        self._player.play([Segment(info, start, end)], loop=True)

    def _info(self, flight: Flight) -> MediaInfo | None:
        source = flight.source
        if self._tools is None or not source:
            return None
        if source not in self._infos:
            try:
                self._infos[source] = probe(self._tools, Path(source))
            except (FPVEditError, OSError):
                self._where.setText(f"{self._where.text()} (the recording is not there now)")
                return None
        return self._infos[source]
