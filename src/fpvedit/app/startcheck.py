"""``--start-check``: whether this program can open its window, for checking a build.

The window opens as in any start and closes at once; the exit code is 0 when it opened. It
keeps its data and settings in Qt's test folder, away from the user's own, and never asks
anything: whatever goes wrong is an exit code.
"""

from __future__ import annotations

import logging
import sys

from PySide6.QtCore import QSettings, QStandardPaths, QTimer
from PySide6.QtWidgets import QApplication

log = logging.getLogger("fpvedit.app")


def start_check(combined: bool) -> int:
    try:
        from fpvedit.app import window
        from fpvedit.media import find_tools

        QStandardPaths.setTestModeEnabled(True)
        product = window.OKFPV if combined else window.FPVEDIT
        folder = window.data_folder(product.name)
        if folder is None:
            return 1
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(folder))
        find_tools()  # without FFmpeg the app would ask where it is
        opened: list[bool] = []

        def look() -> None:
            for shown in QApplication.topLevelWidgets():
                if isinstance(shown, window.MainWindow):
                    opened.append(shown.isVisible())
                    shown.close()
            QApplication.exit()

        return window.run(sys.argv[:1], product, started=lambda: QTimer.singleShot(0, look)) or (
            0 if opened == [True] else 1
        )
    except Exception:
        log.exception("the window did not open")
        return 1
