"""The app's identity on the Windows taskbar: its button, and a pin made from it.

From source the window belongs to a copy of the Python interpreter (see `ownexe.py`), and a
pin made from it would start a bare interpreter. The window therefore says what starts it
again, under which name and with which icon. Shortcuts carry the same app id, so a window
opened from one sits on that shortcut's button. Everything here does nothing off Windows.
"""

from __future__ import annotations

import ctypes
import logging
import subprocess
import sys
import uuid
from pathlib import Path

from fpvedit.app import ownexe
from fpvedit.app.brand import Brand

log = logging.getLogger("fpvedit.app")

# The System.AppUserModel property keys: one format id, and the property ids below.
_FORMAT = "9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"
_COMMAND, _ICON, _NAME, _ID = 2, 3, 4, 5
_PROPERTY_STORE = "886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"
_VT_LPWSTR = 31
_READ_WRITE = 2


class _Guid(ctypes.Structure):
    _fields_ = (("data", ctypes.c_ubyte * 16),)

    @classmethod
    def of(cls, text: str) -> _Guid:
        return cls.from_buffer_copy(uuid.UUID(text).bytes_le)


class _PropertyKey(ctypes.Structure):
    _fields_ = (("format", _Guid), ("id", ctypes.c_ulong))


class _Value(ctypes.Structure):
    # The type, three reserved words, then the value: 24 bytes on 64-bit Windows.
    _fields_ = (
        ("type", ctypes.c_ushort),
        ("reserved", ctypes.c_ushort * 3),
        ("text", ctypes.c_wchar_p),
        ("padding", ctypes.c_void_p),
    )


def relaunch_command(name: str) -> str:
    """What starts the app that is running now."""
    if ownexe.runs_as_copy():
        return subprocess.list2cmdline(ownexe.command(name, Path(sys.executable).parent))
    return subprocess.list2cmdline([sys.executable])  # a standalone build


def _write(store: ctypes.c_void_p, values: tuple[tuple[int, str], ...]) -> None:
    """Set and save properties, then let go of the store. Raises OSError."""
    if sys.platform != "win32":
        return
    methods = ctypes.cast(store, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    set_value = ctypes.WINFUNCTYPE(
        ctypes.HRESULT, ctypes.c_void_p, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_Value)
    )(methods[6])
    commit = ctypes.WINFUNCTYPE(ctypes.HRESULT, ctypes.c_void_p)(methods[7])
    release = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(methods[2])
    try:
        for number, text in values:
            key = _PropertyKey(_Guid.of(_FORMAT), number)
            value = _Value(type=_VT_LPWSTR, text=text)
            set_value(store, ctypes.byref(key), ctypes.byref(value))
        commit(store)
    finally:
        release(store)


def set_window_identity(window: int, brand: Brand, app_id: str) -> bool:
    """Give the window its app id with what starts it again, its name and its icon."""
    if sys.platform != "win32" or not (ownexe.runs_as_copy() or getattr(sys, "frozen", False)):
        return False
    store = ctypes.c_void_p()
    interface = _Guid.of(_PROPERTY_STORE)
    try:
        if ctypes.windll.shell32.SHGetPropertyStoreForWindow(
            ctypes.c_void_p(window), ctypes.byref(interface), ctypes.byref(store)
        ):
            return False
        # The relaunch properties only count beside an app id, so the id goes last.
        _write(
            store,
            (
                (_COMMAND, relaunch_command(brand.label)),
                (_NAME, brand.label),
                (_ICON, f"{sys.executable},0"),
                (_ID, app_id),
            ),
        )
    except OSError as error:
        log.warning("the taskbar button could not be named: %s", error)
        return False
    return True


def set_shortcut_app_id(shortcut: Path, app_id: str) -> None:
    """Give a .lnk file the app id its window has. Raises OSError."""
    if sys.platform != "win32":
        return
    ctypes.windll.ole32.CoInitialize(None)
    store = ctypes.c_void_p()
    interface = _Guid.of(_PROPERTY_STORE)
    result = ctypes.windll.shell32.SHGetPropertyStoreFromParsingName(
        ctypes.c_wchar_p(str(shortcut)),
        None,
        _READ_WRITE,
        ctypes.byref(interface),
        ctypes.byref(store),
    )
    if result:
        raise OSError(f"{shortcut.name} could not be opened (0x{result & 0xFFFFFFFF:08X})")
    _write(store, ((_ID, app_id),))
