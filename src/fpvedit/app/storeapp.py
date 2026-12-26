"""What differs when the app was installed from the Microsoft Store.

Windows gives a Store app an identity and a folder of its own,
``%LOCALAPPDATA%\\Packages\\<package family>``, and removes that folder with the app. Files a
Store app creates elsewhere in AppData are quietly kept in a private copy, which Explorer and
other programs do not see, while files that already exist there are changed in place. The app
therefore keeps everything in its own folder: nothing is hidden, and an okFPV installed from
GitHub keeps its own data.
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from functools import cache
from pathlib import Path

from PySide6.QtCore import QSettings

_INSUFFICIENT_BUFFER = 122


@cache
def package_family() -> str | None:
    """The package this process runs from, or None when it is not a Store app."""
    if sys.platform != "win32":
        return None
    ask = ctypes.windll.kernel32.GetCurrentPackageFamilyName
    length = ctypes.c_uint32(0)
    if ask(ctypes.byref(length), None) != _INSUFFICIENT_BUFFER:
        return None  # APPMODEL_ERROR_NO_PACKAGE
    name = ctypes.create_unicode_buffer(length.value)
    return name.value if ask(ctypes.byref(length), name) == 0 else None


def package_folder() -> Path | None:
    """The Store app's own folder, or None when this is not a Store app."""
    family, local = package_family(), os.environ.get("LOCALAPPDATA")
    return Path(local) / "Packages" / family if family and local else None


def data_root() -> Path | None:
    """Where a Store app's data folders go; None when this is not a Store app."""
    folder = package_folder()
    return folder / "LocalState" if folder is not None else None


def settle_in() -> None:
    """In a Store app, keep settings and temporary files in its own folder as well: before the
    first ``QSettings()``, and before anything starts FFmpeg with a temporary file."""
    folder, root = package_folder(), data_root()
    if folder is None or root is None:
        return
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(root))
    temporary = folder / "TempState"
    try:
        temporary.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    os.environ["TEMP"] = os.environ["TMP"] = str(temporary)
    tempfile.tempdir = None  # looked up again
