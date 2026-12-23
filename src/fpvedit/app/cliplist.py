"""The clip list of step 1: one card per clip with a thumbnail, its length, when it was
recorded and how its analysis is going.

`ClipReader` probes each added clip and grabs a thumbnail in a background thread; the
cards are drawn by `ClipCard` in the app's theme.
"""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PySide6.QtCore import (
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QPoint,
    QRect,
    QSize,
    Qt,
    QThread,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QIcon,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QMenu,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from fpvedit.app import theme
from fpvedit.app.frames import grab_frame
from fpvedit.errors import FPVEditError
from fpvedit.media import MediaInfo, Tools, probe
from fpvedit.source import AUTO, SourceKind

PATH = Qt.ItemDataRole.UserRole  # str: the clip's file
DETAILS = Qt.ItemDataRole.UserRole + 1  # str: length, rate, recording time
STATUS = Qt.ItemDataRole.UserRole + 2  # str: what the analysis says, upper case
SHARE = Qt.ItemDataRole.UserRole + 3  # float 0..1 while analysing, else None
THUMB = Qt.ItemDataRole.UserRole + 4  # QPixmap
PROBLEM = Qt.ItemDataRole.UserRole + 5  # bool: the status is a problem (shown in red)
SOURCE = Qt.ItemDataRole.UserRole + 6  # str: the kind of recording, once analysed
FOUND = Qt.ItemDataRole.UserRole + 7  # str: the kind analysis found by itself (label)
CHOICE = Qt.ItemDataRole.UserRole + 8  # str: the kind the user named, or "auto"
BASE_TIP = Qt.ItemDataRole.UserRole + 9  # str: the card's tooltip before the kind's reason

CARD_HEIGHT = 84
THUMB_SIZE = QSize(112, 63)
COMPACT_HEIGHT = 52  # the read-only list on the progress screen
COMPACT_THUMB = QSize(64, 36)
THUMB_HEIGHT = 126  # grabbed at twice the drawn size for high-DPI screens
PROBES_AT_ONCE = 6
THUMB_AT = 0.3  # thumbnail from 30 % into the clip: past take-off, into the flight


class ClipReader(QThread):
    """Probes clips and grabs a thumbnail of each, one at a time."""

    probed = Signal(object)  # MediaInfo
    failed = Signal(object, str)  # path, why
    thumbnail = Signal(object, bytes)  # path, PNG

    def __init__(self, tools: Tools, parent: QObject) -> None:
        super().__init__(parent)
        self._tools = tools
        self._requests: queue.Queue[Path | None] = queue.Queue()

    def request(self, path: Path) -> None:
        self._requests.put(path)

    def stop(self) -> None:
        while not self._requests.empty():
            try:
                self._requests.get_nowait()
            except queue.Empty:
                break
        self._requests.put(None)
        self.wait()

    def run(self) -> None:
        # Probing comes first and runs several at a time (the analysis waits for it);
        # thumbnails are grabbed one by one whenever no clip is waiting to be probed.
        thumbs: list[MediaInfo] = []
        with ThreadPoolExecutor(PROBES_AT_ONCE) as pool:
            while True:
                try:
                    first = self._requests.get(block=not thumbs)
                except queue.Empty:
                    info = thumbs.pop(0)
                    seconds = THUMB_AT * (info.duration or 0.0)
                    png = grab_frame(self._tools, info, seconds, THUMB_HEIGHT)
                    if png is not None:
                        self.thumbnail.emit(info.path, png)
                    continue
                batch = [first]
                while True:
                    try:
                        batch.append(self._requests.get_nowait())
                    except queue.Empty:
                        break
                if None in batch:
                    return
                futures = {pool.submit(self._probe, p): p for p in batch if p is not None}
                for done in as_completed(futures):  # each clip as soon as it is probed
                    path, result = futures[done], done.result()
                    if isinstance(result, str):
                        self.failed.emit(path, result)
                    else:
                        self.probed.emit(result)
                        thumbs.append(result)

    def _probe(self, path: Path) -> MediaInfo | str:
        try:
            return probe(self._tools, path)
        except FPVEditError as exc:
            return str(exc)


class ClipList(QListWidget):
    """The clips, in montage order: drag to reorder, drop files or folders to add."""

    dropped = Signal(list)
    source_chosen = Signal(str, str)  # clip file, "auto" or a recording kind

    def __init__(self, *, compact: bool = False) -> None:
        """``compact``: smaller cards that only show progress (no editing, no drops)."""
        super().__init__()
        self._compact = compact
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.card = ClipCard(self, compact=compact)
        self.setItemDelegate(self.card)
        if compact:
            self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        else:
            self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
            self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            self.dropped.emit([Path(url.toLocalFile()) for url in event.mimeData().urls()])
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """Right-click a card whose clip is analysed: name the kind of recording."""
        item = None if self._compact else self.itemAt(event.pos())
        found = item.data(FOUND) if item is not None else None
        if item is None or not found:
            return
        current = str(item.data(CHOICE) or AUTO)
        menu = QMenu(self)
        heading = menu.addAction("Recording type")
        heading.setEnabled(False)  # a label, not an option
        menu.addSeparator()
        mark = check_icon(self.card.palette.text)
        blank = check_icon(None)
        options = [(f"Auto ({found})", AUTO)] + [(k.label, k.value) for k in SourceKind]
        for text, value in options:
            action = menu.addAction(mark if value == current else blank, text)
            action.setData(value)
        chosen = menu.exec(event.globalPos())
        if chosen is not None and str(chosen.data()) != current:
            self.source_chosen.emit(str(item.data(PATH)), str(chosen.data()))

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self.count() == 0:
            painter = QPainter(self.viewport())
            painter.setPen(self.palette().placeholderText().color())
            painter.drawText(
                self.viewport().rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Drop recordings (.ts, .mp4) or folders here",
            )


class ClipCard(QStyledItemDelegate):
    """Draws a clip as a card: number, thumbnail, name, details, analysis status."""

    def __init__(self, parent: QObject, *, compact: bool = False) -> None:
        super().__init__(parent)
        self.compact = compact
        self.height = COMPACT_HEIGHT if compact else CARD_HEIGHT
        self.thumb = COMPACT_THUMB if compact else THUMB_SIZE
        self.palette = theme.DARK
        self.fonts = theme.Fonts("Segoe UI", "Segoe UI", "Consolas")

    def set_theme(self, palette: theme.Palette, fonts: theme.Fonts) -> None:
        self.palette, self.fonts = palette, fonts

    def sizeHint(
        self, option: QStyleOptionViewItem, index: QModelIndex | QPersistentModelIndex
    ) -> QSize:
        return QSize(option.rect.width(), self.height)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        p = self.palette
        state = option.state
        rect: QRect = option.rect.adjusted(0, 3, -1, -4)
        selected = bool(state & QStyle.StateFlag.State_Selected)
        hovered = bool(state & QStyle.StateFlag.State_MouseOver)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill = p.surface_2 if selected else p.surface if hovered else p.bg
        edge = p.border_strong if selected or hovered else p.border
        painter.setPen(QPen(QColor(edge), 1))
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(rect, theme.PANEL_RADIUS, theme.PANEL_RADIUS)

        # Number in playing order.
        mono = theme.data_font(self.fonts)
        painter.setFont(mono)
        painter.setPen(QColor(p.muted))
        number = QRect(rect.left() + 14, rect.top(), 28, rect.height())
        painter.drawText(number, Qt.AlignmentFlag.AlignVCenter, f"{index.row() + 1:02d}")

        # Thumbnail (or a placeholder while it loads).
        box = QRect(
            number.right() + 4,
            rect.top() + (rect.height() - self.thumb.height()) // 2,
            self.thumb.width(),
            self.thumb.height(),
        )
        pixmap = index.data(THUMB)
        painter.setPen(QPen(QColor(p.border), 1))
        painter.setBrush(QColor(p.surface_2))
        painter.drawRoundedRect(box, theme.MEDIA_RADIUS, theme.MEDIA_RADIUS)
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            scaled = pixmap.scaled(
                box.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            source = QRect(
                (scaled.width() - box.width()) // 2,
                (scaled.height() - box.height()) // 2,
                box.width(),
                box.height(),
            )
            painter.drawPixmap(box, scaled, source)

        # Status on the right: what the analysis is doing, with a thin progress line.
        status = str(index.data(STATUS) or "")
        share = index.data(SHARE)
        status_width = 150 if self.compact else 190
        right = QRect(rect.right() - status_width - 16, rect.top(), status_width, rect.height())
        status_font = painter.font()
        status_font.setFamily(self.fonts.sans)
        status_font.setPointSizeF(10)
        painter.setFont(status_font)
        painter.setPen(QColor(p.error if index.data(PROBLEM) else p.muted))
        painter.drawText(right, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, status)
        if isinstance(share, float):
            below = 10 if self.compact else 13
            track = QRect(right.right() - 120, right.center().y() + below, 120, 2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.border))
            painter.drawRect(track)
            painter.setBrush(QColor(p.accent))
            painter.drawRect(QRect(track.left(), track.top(), round(120 * share), 2))

        # Name and details.
        text_left = box.right() + 18
        text = QRect(text_left, rect.top(), right.left() - text_left - 12, rect.height())
        name_font = painter.font()
        name_font.setFamily(self.fonts.sans)
        name_font.setPointSizeF(10.5 if self.compact else 12)
        name_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(name_font)
        painter.setPen(QColor(p.text))
        name = Path(str(index.data(PATH))).name
        metrics = painter.fontMetrics()
        name = metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, text.width())
        top = QRect(text.left(), text.top(), text.width(), text.height() // 2 - 2)
        painter.drawText(top, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft, name)
        painter.setFont(mono)
        painter.setPen(QColor(p.muted))
        bottom = QRect(text.left(), text.center().y() + 4, text.width(), text.height() // 2)
        details = str(index.data(DETAILS) or "Reading…")
        if self.compact:
            details = details.split("   ")[0]  # just the length
        elif index.data(SOURCE):
            details = f"{details}   {index.data(SOURCE)}"
        painter.drawText(bottom, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, details)
        painter.restore()


def check_icon(color: str | None) -> QIcon:
    """A check mark in ``color`` for the chosen menu row; None: the same space, empty."""
    pixmap = QPixmap(14, 14)
    pixmap.fill(Qt.GlobalColor.transparent)
    if color is not None:
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(color), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPolyline([QPoint(2, 7), QPoint(5, 10), QPoint(12, 3)])
        painter.end()
    return QIcon(pixmap)


def thumbnail_pixmap(png: bytes) -> QPixmap | None:
    pixmap = QPixmap()
    return pixmap if pixmap.loadFromData(png) else None
