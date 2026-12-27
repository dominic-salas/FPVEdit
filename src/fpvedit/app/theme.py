"""The app's look, following dvsalas.com: neutral near-black (or warm off-white) surfaces,
thin lines, square-ish corners, heavy condensed headings and plain sentence-case labels.

Red marks only what is live: the playhead, running work and its progress. Errors have their
own softer red and always come with words. Colours that carry a meaning are not part of the
theme and live beside what they mark: ratings and recordings (`timeline`), the modules and
their score lines (`homepage`), keys and how a line ended (`review`).

Colours are tokens in a palette per theme, with the site's values; `stylesheet` turns a
palette into Qt style sheet rules. Fonts: Sofia Sans, Sofia Sans Condensed (headings) and
Martian Mono (times, file names and other data) from ``fonts/`` (SIL Open Font License),
otherwise Windows' own.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from fpvedit.app import focusring, titlebar

FONTS = Path(__file__).parent / "fonts"
IMAGES = Path(__file__).parent / "images"  # the arrow of drop-down lists, per theme
SYMBOLS = "Segoe UI Symbol"  # draws ★ ▶ ↶ and other signs the bundled fonts lack


# Corner radii in px: pictures, controls, panels.
MEDIA_RADIUS, CONTROL_RADIUS, PANEL_RADIUS = 2, 3, 4


@dataclass(frozen=True)
class Palette:
    name: str
    bg: str
    surface: str
    surface_2: str
    border: str
    border_strong: str
    border_input: str
    text: str  # headings, names, buttons
    body: str
    muted: str
    faint: str  # disabled
    accent: str  # live: the playhead and running work
    error: str


DARK = Palette(
    name="dark",
    bg="#121212",
    surface="#1b1b1b",
    surface_2="#242424",
    border="#2e2e2e",
    border_strong="#454545",
    border_input="#777777",
    text="#f2f2f0",
    body="#d0d0cd",
    muted="#a3a3a0",
    faint="#777777",
    accent="#ff4d38",
    error="#ef8773",
)
LIGHT = Palette(
    name="light",
    bg="#f4f4f2",
    surface="#eaeae8",
    surface_2="#dfdfdc",
    border="#d6d6d3",
    border_strong="#b5b5b1",
    border_input="#80807c",
    text="#161616",
    body="#303030",
    muted="#575755",
    faint="#80807c",
    accent="#c4230f",
    error="#a93226",
)
THEMES = {DARK.name: DARK, LIGHT.name: LIGHT}


@dataclass(frozen=True)
class Fonts:
    sans: str
    display: str  # headings
    mono: str  # data
    pixel: str  # FlowFlight's scores, as in its videos; sharp at multiples of 20 pixels


def load_fonts() -> Fonts:
    """Register the bundled font files (if any) and pick the families to use."""
    if FONTS.is_dir():
        for path in sorted(FONTS.glob("*.[ot]tf")):
            QFontDatabase.addApplicationFont(str(path))
    families = set(QFontDatabase.families())

    def first(*names: str) -> str:
        return next((name for name in names if name in families), names[-1])

    fonts = Fonts(
        sans=first("Sofia Sans", "Segoe UI", "Arial"),
        display=first("Sofia Sans Condensed", "Bahnschrift", "Segoe UI", "Arial"),
        mono=first("Martian Mono", "Cascadia Mono", "Consolas", "Courier New"),
        pixel=first("FlowFlight Pixel", "Consolas", "Courier New"),
    )
    for family in (fonts.sans, fonts.display, fonts.mono):
        # Left to itself, Windows takes the signs from a font with jagged small sizes.
        QFont.insertSubstitution(family, SYMBOLS)
    return fonts


def data_font(fonts: Fonts, size: float = 8.0) -> QFont:
    """The face of times, file details and other data."""
    font = QFont(fonts.mono)
    font.setPointSizeF(size)
    return font


def apply(app: QApplication, palette: Palette, fonts: Fonts) -> None:
    """Restyle the whole application in ``palette``."""
    app.setStyle("Fusion")  # draws every widget from the palette and style sheet
    qt = QPalette()
    for role, colour in (
        (QPalette.ColorRole.Window, palette.bg),
        (QPalette.ColorRole.WindowText, palette.body),
        (QPalette.ColorRole.Base, palette.surface),
        (QPalette.ColorRole.AlternateBase, palette.surface_2),
        (QPalette.ColorRole.Text, palette.text),
        (QPalette.ColorRole.Button, palette.surface),
        (QPalette.ColorRole.ButtonText, palette.text),
        (QPalette.ColorRole.Highlight, palette.surface_2),
        (QPalette.ColorRole.HighlightedText, palette.text),
        (QPalette.ColorRole.ToolTipBase, palette.surface_2),
        (QPalette.ColorRole.ToolTipText, palette.text),
        (QPalette.ColorRole.PlaceholderText, palette.muted),
        (QPalette.ColorRole.Link, palette.text),
    ):
        qt.setColor(role, QColor(colour))
    qt.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(palette.faint))
    qt.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(palette.faint))
    app.setPalette(qt)
    sans = QFont(fonts.sans)
    sans.setPointSizeF(10.5)
    app.setFont(sans)
    app.setStyleSheet(stylesheet(palette, fonts))
    focusring.install(app)
    titlebar.install(app, titlebar.TitleColours(palette.bg, palette.text, palette.border))


def stylesheet(p: Palette, fonts: Fonts) -> str:
    sans, display, mono = f'"{fonts.sans}"', f'"{fonts.display}"', f'"{fonts.mono}"'
    control, panel = f"{CONTROL_RADIUS}px", f"{PANEL_RADIUS}px"
    arrow = (IMAGES / f"down-{p.name}.png").as_posix()
    return f"""
    QMainWindow, QDialog {{ background: {p.bg}; }}
    QWidget {{ color: {p.body}; }}
    QToolTip {{ background: {p.surface_2}; color: {p.text}; border: 1px solid {p.border_strong};
        padding: 8px; }}

    QLabel[role="section"] {{ color: {p.text}; font-weight: 600; font-size: 11pt; }}
    QLabel[role="eyebrow"], QLabel[role="caption"], QLabel[role="muted"],
    QLabel[role="hint"] {{ color: {p.muted}; }}
    QLabel[role="status"] {{ color: {p.muted}; font-weight: 600; }}
    QLabel[role="data"] {{ color: {p.muted}; font-family: {mono}; font-size: 8pt; }}
    QLabel[role="hero"] {{ color: {p.body}; font-size: 13pt; }}
    QLabel[role="heading"] {{ color: {p.text}; font-family: {display}; font-size: 28pt;
        font-weight: 800; }}
    QLabel[role="stat"] {{ color: {p.text}; font-family: "{fonts.pixel}"; font-size: 40px; }}
    QLabel[role="big-number"] {{ color: {p.text}; font-family: {display}; font-size: 72pt;
        font-weight: 800; }}
    QPushButton[role="step"] {{ border: none; background: transparent; padding: 6px 4px;
        color: {p.faint}; font-weight: 400; }}
    QPushButton[role="step"]:enabled {{ color: {p.muted}; }}
    QPushButton[role="step"]:enabled:hover {{ color: {p.text}; }}
    QPushButton[role="step"][state="on"] {{ color: {p.text}; font-weight: 700; }}

    QFrame[role="header"] {{ background: {p.bg}; border: none;
        border-bottom: 1px solid {p.border}; }}
    QFrame[role="footer"] {{ background: {p.bg}; border: none;
        border-top: 1px solid {p.border}; }}

    QPushButton {{ background: transparent; color: {p.text}; border: 1px solid {p.border_strong};
        border-radius: {control}; padding: 6px 12px; font-family: {sans}; font-size: 10.5pt;
        font-weight: 600; outline: none; min-height: 19px; }}  /* as high as one with a ★ */
    QPushButton:hover {{ border-color: {p.border_input}; background: {p.surface}; }}
    QPushButton:pressed {{ background: {p.surface_2}; }}
    QPushButton:disabled {{ color: {p.faint}; border-color: {p.border}; background: transparent; }}
    QPushButton[primary="true"] {{ background: {p.text}; color: {p.bg}; border-color: {p.text};
        padding: 8px 16px; font-size: 11pt; }}
    QPushButton[primary="true"]:hover {{ background: {p.body}; border-color: {p.body}; }}
    QPushButton[primary="true"]:disabled {{ background: {p.surface_2}; color: {p.faint};
        border-color: {p.border}; }}
    QPushButton[flat="true"] {{ border-color: transparent; }}
    QPushButton::menu-indicator {{ image: none; width: 0; }}
    QPushButton[flat="true"]:hover {{ border-color: {p.border}; }}

    QListWidget {{ background: transparent; border: none; outline: none; }}
    QListWidget::item {{ color: {p.text}; border: 1px solid transparent; border-radius: {panel};
        padding: 4px; margin: 2px 0; }}
    QListWidget::item:hover {{ background: {p.surface}; border-color: {p.border}; }}
    QListWidget::item:selected {{ background: {p.surface_2}; border-color: {p.border_strong};
        color: {p.text}; }}

    QComboBox, QDoubleSpinBox, QLineEdit {{ background: {p.surface}; color: {p.text};
        border: 1px solid {p.border_input}; border-radius: {control}; padding: 6px 8px; }}
    QDoubleSpinBox:focus, QLineEdit:focus {{ border: 2px solid {p.text}; padding: 5px 7px; }}
    QComboBox:disabled {{ color: {p.faint}; background: transparent; border-color: {p.border}; }}
    QComboBox QAbstractItemView {{ background: {p.surface}; border: 1px solid {p.border_strong};
        selection-background-color: {p.surface_2}; color: {p.text}; }}
    QComboBox::drop-down {{ border: none; width: 24px; }}
    QComboBox::down-arrow {{ image: url("{arrow}"); width: 10px; height: 10px; }}
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}

    QCheckBox {{ outline: none; }}
    QCheckBox::indicator:unchecked {{ width: 12px; height: 12px; background: {p.surface};
        border: 1px solid {p.border_input}; border-radius: {control}; }}

    QSlider::groove:horizontal {{ height: 4px; background: {p.border_strong}; }}
    QSlider::handle:horizontal {{ width: 12px; margin: -4px 0; background: {p.text};
        border-radius: {control}; }}

    QProgressBar {{ background: {p.border}; border: none; max-height: 4px; min-height: 4px; }}
    QProgressBar::chunk {{ background: {p.accent}; }}

    QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
    QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
    QScrollBar::handle {{ background: {p.border_strong}; border-radius: 2px; min-height: 24px;
        min-width: 24px; }}
    QScrollBar::handle:hover {{ background: {p.border_input}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

    QSplitter::handle {{ background: {p.bg}; }}
    QSplitter::handle:horizontal {{ width: 12px; }}
    QSplitter::handle:vertical {{ height: 12px; }}

    QMenuBar {{ background: {p.bg}; color: {p.body}; }}
    QMenuBar::item {{ padding: 4px 10px; border-radius: {control}; }}
    QMenuBar::item:selected {{ background: {p.surface_2}; color: {p.text}; }}
    QMenu {{ background: {p.surface}; border: 1px solid {p.border_strong}; padding: 4px;
        border-radius: {panel}; }}
    QMenu::item {{ padding: 6px 24px 6px 12px; border-radius: {control}; color: {p.text}; }}
    QMenu::item:selected {{ background: {p.surface_2}; color: {p.text}; }}
    QMenu::item:disabled {{ color: {p.muted}; background: transparent; }}
    QMenu::icon {{ padding-left: 4px; }}
    QMenu::separator {{ height: 1px; background: {p.border}; margin: 4px 6px; }}

    QMessageBox {{ background: {p.bg}; }}
    """
