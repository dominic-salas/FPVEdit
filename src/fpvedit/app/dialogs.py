"""The app's dialogs: settings, About, and help when FFmpeg is missing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QWidget,
)

from fpvedit.app.myratings import MyRatings
from fpvedit.app.settings import MOST_STARS, AppSettings
from fpvedit.media import INSTALL_HINT

CACHE_PATTERNS = ("*.measurements.npz", "*.osd-v*.npz", "*.times.npz", "*.lens.json")


def cache_size(folder: Path | None) -> int:
    if folder is None or not folder.is_dir():
        return 0
    return sum(path.stat().st_size for path in _cached(folder))


def _cached(folder: Path) -> list[Path]:
    return [path for pattern in CACHE_PATTERNS for path in folder.glob(pattern)]


def clear_cache(folder: Path | None) -> int:
    """Delete the app's own measurement files (never anything else); returns how many."""
    if folder is None or not folder.is_dir():
        return 0
    removed = 0
    for path in _cached(folder):
        path.unlink(missing_ok=True)
        removed += 1
    return removed


def _heading(text: str) -> QLabel:
    heading = QLabel(text)
    heading.setProperty("role", "section")
    heading.setContentsMargins(0, 12, 0, 0)  # apart from the group above
    return heading


class SettingsDialog(QDialog):
    def __init__(
        self,
        settings: AppSettings,
        cache_dir: Path | None,
        parent: QWidget,
        ratings: MyRatings | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._settings = settings
        self._ratings = ratings
        self._cache_dir = cache_dir

        self._encoder = QComboBox()
        self._encoder.addItem("NVIDIA GPU when available, else CPU", "auto")
        self._encoder.addItem("CPU only", "cpu")
        self._encoder.setCurrentIndex(max(0, self._encoder.findData(settings.encoder)))

        self._cache_label = QLabel()
        self._clear = QPushButton("Clear…")
        self._clear.clicked.connect(self._clear_cache)
        cache_row = QHBoxLayout()
        cache_row.addWidget(self._cache_label, 1)
        cache_row.addWidget(self._clear)
        self._show_cache()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        form = QFormLayout(self)
        form.addRow(_heading("Export"))
        form.addRow("Video encoding", self._encoder)
        form.addRow(_heading("FlowFlight"))
        self._sounds = QCheckBox("Play a rising sound for each trick in a combo")
        self._sounds.setToolTip("In replays, score clips and montages with the combo score")
        self._sounds.setChecked(settings.combo_sounds)
        form.addRow("Combo sounds", self._sounds)
        self._score = QCheckBox("Score my flights and keep my history")
        self._score.setChecked(settings.score_flights)
        form.addRow("Scores", self._score)
        form.addRow(_heading("My ratings"))
        self._learn = QCheckBox("Leave out shots I'd likely dislike, from the next montage on")
        self._learn.setToolTip("Learned from your ratings and edits")
        self._learn.setChecked(settings.learn_taste)
        self._min_stars = QComboBox()
        for stars in range(2, MOST_STARS + 1):
            self._min_stars.addItem(f"Shots predicted below {stars} stars", stars)
        self._min_stars.setCurrentIndex(max(0, self._min_stars.findData(settings.min_stars)))
        self._min_stars.setEnabled(settings.learn_taste)
        self._learn.toggled.connect(self._min_stars.setEnabled)
        form.addRow("Taste", self._learn)
        form.addRow("Leave out", self._min_stars)
        self._ratings_label = QLabel()
        self._forget = QPushButton("Clear my ratings…")
        self._forget.clicked.connect(self._clear_ratings)
        ratings_row = QHBoxLayout()
        ratings_row.addWidget(self._ratings_label, 1)
        ratings_row.addWidget(self._forget)
        self._show_ratings()
        form.addRow("Saved ratings", ratings_row)
        form.addRow(_heading("Storage"))
        form.addRow("Saved measurements", cache_row)
        form.addRow(buttons)

    def _show_cache(self) -> None:
        size = cache_size(self._cache_dir)
        megabytes = size / 1e6
        self._clear.setEnabled(size > 0)
        self._cache_label.setText(
            f"{megabytes:.0f} MB (makes finding shots in the same clips again take seconds)"
        )

    def _clear_cache(self) -> None:
        answer = QMessageBox.question(
            self,
            "Clear saved measurements",
            "Delete the saved measurements now? Finding shots in clips you have used before "
            "takes as long as the first time again. Your recordings and scores are kept.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            clear_cache(self._cache_dir)
            self._show_cache()

    def _show_ratings(self) -> None:
        count = self._ratings.count if self._ratings is not None else 0
        edits = self._ratings.edit_count if self._ratings is not None else 0
        self._ratings_label.setText(
            f"{count} shot{'s' if count != 1 else ''} rated, {edits} learned from your edits "
            "(kept on this computer only)"
        )
        self._forget.setEnabled(bool(count or edits))

    def _clear_ratings(self) -> None:
        if self._ratings is None:
            return
        answer = QMessageBox.question(
            self,
            "Clear my ratings",
            f"Forget all {self._ratings.count} of your shot ratings and what your edits "
            "taught? What was learned from them goes too. This happens now and cannot be undone.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                self._ratings.clear()
            except OSError as exc:
                QMessageBox.warning(self, "Clear my ratings", f"Could not delete them: {exc}")
            self._show_ratings()

    def _save(self) -> None:
        self._settings.encoder = str(self._encoder.currentData())
        self._settings.combo_sounds = self._sounds.isChecked()
        self._settings.score_flights = self._score.isChecked()
        self._settings.learn_taste = self._learn.isChecked()
        self._settings.min_stars = int(self._min_stars.currentData())
        self.accept()


ABOUT_MONTAGE = "Turns FPV recordings into a montage of their best shots."
ABOUT_ALL = "Scores your FPV flights, cuts their best shots and cleans analog footage."


def about_text(ffmpeg_version: str, name: str, version: str, what: str) -> str:
    return (
        f"<h3>{name} {version}</h3>"
        f"<p>{what} Everything runs on "
        "this computer; footage is never uploaded.</p>"
        "<p>MIT License. Uses Qt for Python (PySide6, LGPL-3.0), NumPy (BSD), OpenCV "
        "(Apache-2.0) and FFmpeg"
        + (f" ({ffmpeg_version})" if ffmpeg_version else "")
        + " (LGPL/GPL, run as a separate program). Licence texts are in the "
        "<code>licenses</code> folder of the installation.</p>"
    )


def keep_montage(parent: QWidget | None) -> bool:
    """Ask before an edited montage is thrown away; closing the box keeps it."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Your montage has edits")
    box.setText("This starts the montage again, and your edits to it would be lost.")
    box.setInformativeText("Export it first if you want to keep a copy.")
    keep = box.addButton("Keep my montage", QMessageBox.ButtonRole.RejectRole)
    again = box.addButton("Start again", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(keep)
    box.setEscapeButton(keep)
    box.exec()
    return box.clickedButton() is not again


def ask_for_ffmpeg(parent: QWidget | None, name: str) -> Path | None:
    """Explain that FFmpeg is missing and let the user point to it; None if they cancel."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("FFmpeg not found")
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(f"{name} needs FFmpeg to read and write video, and could not find it.")
    box.setInformativeText(
        f"{INSTALL_HINT}\n\nIf FFmpeg is already installed somewhere else, choose the folder "
        "that contains ffmpeg and ffprobe."
    )
    choose = box.addButton("Choose folder…", QMessageBox.ButtonRole.AcceptRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    if box.clickedButton() is not choose:
        return None
    folder = QFileDialog.getExistingDirectory(parent, "Folder with ffmpeg and ffprobe")
    return Path(folder) if folder else None


@dataclass(frozen=True)
class ExportChoice:
    path: Path
    replace: bool  # the user agreed to replace an existing file
    open_folder: bool
    vertical: bool = False  # 9:16 for phones
    score_overlay: bool = False  # combo sounds, trick names and points


SHORT_FORM_LIMIT_S = 180.0
BAD_NAME_CHARACTERS = '<>:"/\\|?*'


class ExportDialog(QDialog):
    """Where the montage goes and how it is made, asked when Export is clicked."""

    def __init__(
        self,
        default: Path,
        settings: AppSettings,
        music: str,
        parent: QWidget,
        duration: float = 0.0,
        remember: Callable[[Path], bool] = lambda folder: True,
        combo_sounds: int = 0,
        has_music: bool = False,
    ) -> None:
        """``remember(folder)`` says whether the chosen folder becomes the next default.
        ``combo_sounds`` is how many will play (`streak.py`), none when turned off; music
        takes their place."""
        super().__init__(parent)
        self._remember = remember
        self.setWindowTitle("Export montage")
        self.setMinimumWidth(560)
        self._settings = settings
        self.choice: ExportChoice | None = None
        self._folder = QLineEdit(str(default.parent))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self._folder, 1)
        folder_row.addWidget(browse)
        self._name = QLineEdit(default.stem)
        name_row = QHBoxLayout()
        name_row.addWidget(self._name, 1)
        name_row.addWidget(QLabel(".mp4"))
        self._shape = QComboBox()
        self._shape.addItem("As recorded (landscape)", False)
        self._shape.addItem("Vertical 1080x1920 (the middle of the picture)", True)
        self._shape.setCurrentIndex(1 if settings.vertical_export else 0)
        self._length_note = QLabel(
            f"{duration / 60:.1f} minutes is over the 3 minutes of a Short or a recommended Reel."
        )
        self._length_note.setWordWrap(True)
        self._too_long = duration > SHORT_FORM_LIMIT_S
        self._shape.currentIndexChanged.connect(self._show_length_note)
        self._score = QCheckBox("Combo score: a sound for each trick, its name and points")
        self._score.setChecked(settings.score_overlay)
        self._sound_note = QLabel(
            "Your music replaces the combo sounds; only names and points are added."
            if has_music
            else "Combo sounds are off in Settings; only names and points are added."
        )
        self._sound_note.setWordWrap(True)
        self._no_sounds = has_music or not combo_sounds
        self._score.toggled.connect(self._show_sound_note)
        self._open = QCheckBox("Open the folder when it is done")
        self._open.setChecked(settings.open_folder_after_export)
        music_label = QLabel(music)
        music_label.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        export = buttons.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        export.setProperty("primary", True)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout(self)
        form.addRow("Save in", folder_row)
        form.addRow("File name", name_row)
        form.addRow("Video", QLabel("H.264 MP4 at the frame rate of your clips"))
        form.addRow("Shape", self._shape)
        form.addRow("", self._length_note)
        self._show_length_note()
        form.addRow("Music", music_label)
        form.addRow("", self._score)
        form.addRow("", self._sound_note)
        self._show_sound_note()
        form.addRow("", self._open)
        form.addRow(buttons)

    def _show_length_note(self) -> None:
        self._length_note.setVisible(self._too_long and bool(self._shape.currentData()))

    def _show_sound_note(self) -> None:
        self._sound_note.setVisible(self._no_sounds and self._score.isChecked())

    def _browse(self) -> None:
        name = QFileDialog.getExistingDirectory(self, "Save the montage in", self._folder.text())
        if name:
            self._folder.setText(name)

    def _accept(self) -> None:
        folder = Path(self._folder.text().strip())
        stem = self._name.text().strip().removesuffix(".mp4")
        if not stem or any(c in stem for c in BAD_NAME_CHARACTERS):
            QMessageBox.warning(
                self, "File name", f"A file name cannot be empty or use {BAD_NAME_CHARACTERS}"
            )
            return
        if not folder.is_dir():
            QMessageBox.warning(self, "Folder", f"{folder} is not a folder.")
            return
        path = folder / f"{stem}.mp4"
        replace = False
        if path.exists():
            answer = QMessageBox.question(self, "Replace file?", f"{path} exists. Replace it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            replace = True
        if self._remember(folder):
            self._settings.output_folder = folder
        self._settings.open_folder_after_export = self._open.isChecked()
        vertical = bool(self._shape.currentData())
        self._settings.vertical_export = vertical
        score = self._score.isChecked()
        self._settings.score_overlay = score
        self.choice = ExportChoice(path, replace, self._open.isChecked(), vertical, score)
        self.accept()
