"""The logos of okFPV and its modules, drawn as dots like the names beside them.

Each logo is a small grid of dots, so it stays sharp at 16 pixels and one drawing serves the
window, the taskbar, the installer and the README. ``python -m fpvedit.app.brand`` writes the
icon files in ``icons`` and the README's pictures again after a logo has changed.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPaintEvent, QPixmap
from PySide6.QtWidgets import QWidget

from fpvedit.app.look import ROWS, draw_name, name_columns
from fpvedit.app.theme import DARK, LIGHT, Palette

ICONS = Path(__file__).parent / "icons"
SIZES = (16, 24, 32, 48, 64, 128, 256)
COLUMNS = 11
SQUARE_DOTS_BELOW = 48  # pixels of tile; round dots this small only blur

# What a letter in a grid stands for: the logo's colour at a strength, or the text colour.
STRENGTH = {"a": 1.0, "b": 0.6, "c": 0.38}
TEXT, MUTED = "t", "m"


@dataclass(frozen=True)
class Brand:
    """A product or module: its name, colours and logo."""

    label: str
    accent_from: int  # the letters of its name in its colour start here
    on_dark: str
    on_light: str
    mark: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.label.lower()

    def colour(self, palette: Palette) -> str:
        return self.on_dark if palette.name == DARK.name else self.on_light


OKFPV = Brand(  # FPV goggles with the horizon tilting in the visor
    "okFPV",
    2,
    "#f2a93b",
    "#b45309",
    (
        ".ttttttttt.",
        "t.........t",
        "taa.......t",
        "t..aaa....t",
        "t.....aaa.t",
        "t........at",
        "t...ttt...t",
        ".ttt...ttt.",
    ),
)
FLOWFLIGHT = Brand(  # a score climbing over its bars
    "FlowFlight",
    4,
    "#F5A524",
    "#A86500",
    (
        "..........a",
        ".........aa",
        "........aa.",
        ".......aa..",
        "...a...a..c",
        "..aaa.aa.cc",
        ".aa.aaa..cc",
        ".a...a..ccc",
        "aa......ccc",
        "a..ccc.cccc",
        "..cccc.cccc",
    ),
)
FPVEDIT = Brand(  # a timeline with one shot picked under the playhead
    "FPVEdit",
    3,
    "#4FD6A2",
    "#0A7D55",
    (
        "......t....",
        "cccc.bt.bbb",
        "cccc.bt.bbb",
        "......t....",
        "..cc.ataaa.",
        "..cc.ataaa.",
        "..cc.ataaa.",
        "......t....",
        "cc.bbbt.ccc",
        "cc.bbbt.ccc",
        "......t....",
    ),
)
ANAHD = Brand(  # broken analog lines made whole
    "AnaHD",
    3,
    "#F2559B",
    "#BE1F6E",
    (
        "..ttt.aaaaa",
        "...........",
        ".mmmm.aaaaa",
        "...........",
        "...tt.aaaaa",
        "...........",
        "mmmmm.aaaaa",
        "...........",
        ".tttt.aaaaa",
        "...........",
        "..mmm.aaaaa",
    ),
)
APPS = (OKFPV, FPVEDIT)  # those that are programs of their own, with an icon file


def _dot_colour(letter: str, brand: Brand, palette: Palette) -> QColor:
    if letter in STRENGTH:
        colour = QColor(brand.colour(palette))
        colour.setAlphaF(STRENGTH[letter])
        return colour
    return QColor(palette.text if letter == TEXT else palette.muted)


def draw_mark(
    painter: QPainter, brand: Brand, area: QRectF, palette: Palette, *, square: bool = True
) -> None:
    """The logo alone, as large as whole dots allow, in the middle of ``area``. Square dots
    fall on whole pixels; round ones are for large sizes."""
    rows = brand.mark
    cell = min(area.width() / COLUMNS, area.height() / len(rows))
    left = area.x() + (area.width() - COLUMNS * cell) / 2
    top = area.y() + (area.height() - len(rows) * cell) / 2
    if square:
        cell = max(1, int(cell))
        left = round(area.x() + (area.width() - COLUMNS * cell) / 2)
        top = round(area.y() + (area.height() - len(rows) * cell) / 2)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, not square)
    painter.setPen(Qt.PenStyle.NoPen)
    inset = 0.0 if square else cell * 0.08
    for y, row in enumerate(rows):
        for x, letter in enumerate(row):
            if letter == ".":
                continue
            painter.setBrush(_dot_colour(letter, brand, palette))
            dot = QRectF(left + x * cell, top + y * cell, cell, cell)
            if square:
                painter.drawRect(dot)
            else:
                painter.drawEllipse(dot.adjusted(inset, inset, -inset, -inset))
    painter.restore()


def tile(brand: Brand, size: int) -> QImage:
    """The logo on its dark rounded square: the program's icon."""
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    small = size < SQUARE_DOTS_BELOW
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(DARK.bg))
    radius = size * (0.14 if small else 0.22)  # rounder corners would cut into the dots
    painter.drawRoundedRect(QRectF(0, 0, size, size), radius, radius)
    # A logo as tall as it is wide needs more room, to stay clear of the corners.
    margin = 1.0 if small else size * (0.14 if len(brand.mark) == COLUMNS else 0.09)
    inside = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    draw_mark(painter, brand, inside, DARK, square=small)
    painter.end()
    return image


def app_icon(brand: Brand) -> QIcon:
    icon = QIcon()
    for size in SIZES:
        icon.addPixmap(QPixmap.fromImage(tile(brand, size)))
    return icon


class Mark(QWidget):
    """The logo without its square, for a bar that already has a background."""

    def __init__(self, brand: Brand, cell: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._brand = brand
        self._palette = DARK
        self.setFixedSize(COLUMNS * cell, len(brand.mark) * cell)

    def set_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        draw_mark(painter, self._brand, QRectF(self.rect()), self._palette)
        painter.end()


# --- The files made from the logos.


def icon_path(brand: Brand) -> Path:
    return ICONS / f"{brand.name}.ico"


def ico_bytes(brand: Brand) -> bytes:
    """A multi-size .ico with PNG images (Windows Vista and later)."""
    images = []
    for size in SIZES:
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        tile(brand, size).save(buffer, "PNG")  # type: ignore[call-overload]
        images.append((size, bytes(buffer.data().data())))
    offset = 6 + 16 * len(images)
    entries, pictures = b"", b""
    for size, png in images:
        side = 0 if size >= 256 else size  # 0 means 256 in the ICO format
        entries += struct.pack("<BBBBHHII", side, side, 0, 0, 1, 32, len(png), offset)
        pictures += png
        offset += len(png)
    return struct.pack("<HHH", 0, 1, len(images)) + entries + pictures


def name_picture(brand: Brand, cell: int) -> QImage:
    """The name in dots, for a dark picture."""
    size = name_columns(brand.name) * cell, ROWS * cell
    image = QImage(*size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    colours = QColor(DARK.text), QColor(brand.on_dark)
    draw_name(painter, brand.name, cell, *colours, brand.accent_from)
    painter.end()
    return image


LOCKUP_GAP = 5  # columns between the logo and the name


def _lockup_columns(brand: Brand) -> int:
    return COLUMNS + LOCKUP_GAP + name_columns(brand.name)


def lockup(brand: Brand, palette: Palette, cell: int = 8) -> QImage:
    """The logo and the name side by side on nothing, for a page."""
    height = ROWS + 2  # a row free above and below the name
    image = QImage(_lockup_columns(brand) * cell, height * cell, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    mark = QRectF(0, 0, COLUMNS * cell, height * cell)
    draw_mark(painter, brand, mark, palette, square=False)
    painter.translate((COLUMNS + LOCKUP_GAP) * cell, cell)
    colours = QColor(palette.text), QColor(brand.colour(palette))
    draw_name(painter, brand.name, cell, *colours, brand.accent_from)
    painter.end()
    return image


def wizard_pictures(brand: Brand, folder: Path) -> None:
    """The installer's pictures, at the sizes it picks from for 100% to 200% scaling."""
    folder.mkdir(parents=True, exist_ok=True)
    for scale in (100, 125, 150, 200):
        side = 55 * scale // 100
        corner = QImage(side, side, QImage.Format.Format_RGB32)
        corner.fill(Qt.GlobalColor.white)
        painter = QPainter(corner)
        painter.drawImage(0, 0, tile(brand, side))
        painter.end()
        corner.save(str(folder / f"corner-{scale}.bmp"))
        width, height = 164 * scale // 100, 314 * scale // 100
        panel = QImage(width, height, QImage.Format.Format_RGB32)
        panel.fill(QColor(DARK.bg))
        name = name_picture(brand, max(1, width // (name_columns(brand.name) + 8)))
        painter = QPainter(panel)
        mark = QRectF(width * 0.2, height * 0.3, width * 0.6, width * 0.6)
        draw_mark(painter, brand, mark, DARK, square=False)
        painter.drawImage((width - name.width()) // 2, int(mark.bottom() + height * 0.06), name)
        painter.end()
        panel.save(str(folder / f"panel-{scale}.bmp"))


STORE_SCALES = (100, 125, 150, 200, 400)
STORE_SQUARES = {  # the picture and its side at 100%
    "StoreLogo": 50,
    "Square44x44Logo": 44,
    "Square71x71Logo": 71,
    "Square150x150Logo": 150,
    "Square310x310Logo": 310,
}
STORE_ICON_SIZES = (16, 24, 32, 48, 256)


def store_pictures(brand: Brand, folder: Path) -> None:
    """A Microsoft Store package's pictures. The tiles are the logo on nothing, for Windows to
    put on the package's dark background; the icons Windows shows without a plate (taskbar,
    Start) have their own."""
    folder.mkdir(parents=True, exist_ok=True)
    for scale in STORE_SCALES:
        for name, side in STORE_SQUARES.items():
            size = round(side * scale / 100)
            share = 0.7 if side <= 50 else 0.5  # small ones need the room
            _on_nothing(brand, size, size, size * share).save(
                str(folder / f"{name}.scale-{scale}.png")
            )
        width, height = round(310 * scale / 100), round(150 * scale / 100)
        wide = _on_nothing(brand, width, height, 0)
        name_and_mark = lockup(brand, DARK, max(1, int(width * 0.7 / _lockup_columns(brand))))
        painter = QPainter(wide)
        painter.drawImage(
            (width - name_and_mark.width()) // 2,
            (height - name_and_mark.height()) // 2,
            name_and_mark,
        )
        painter.end()
        wide.save(str(folder / f"Wide310x150Logo.scale-{scale}.png"))
    for size in STORE_ICON_SIZES:
        icon = tile(brand, size)
        for form in ("", "_altform-unplated", "_altform-lightunplated"):
            icon.save(str(folder / f"Square44x44Logo.targetsize-{size}{form}.png"))


def _on_nothing(brand: Brand, width: int, height: int, room: float) -> QImage:
    """The logo, ``room`` pixels wide at most, in the middle of a transparent picture."""
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    if room:
        painter = QPainter(image)
        area = QRectF((width - room) / 2, (height - room) / 2, room, room)
        draw_mark(painter, brand, area, DARK, square=room < SQUARE_DOTS_BELOW)
        painter.end()
    return image


def write_files(icons: Path, pictures: Path) -> None:
    icons.mkdir(parents=True, exist_ok=True)
    for brand in APPS:
        (icons / f"{brand.name}.ico").write_bytes(ico_bytes(brand))
        tile(brand, 512).save(str(pictures / f"{brand.name}-icon.png"))
    for brand in (OKFPV, FPVEDIT, FLOWFLIGHT, ANAHD):
        for palette in (DARK, LIGHT):
            lockup(brand, palette).save(str(pictures / f"{brand.name}-{palette.name}.png"))


if __name__ == "__main__":
    write_files(ICONS, Path(__file__).parents[3] / "docs" / "images")
