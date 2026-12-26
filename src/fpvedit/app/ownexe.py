"""The app under its own name when it runs from source, so Windows does not show Python.

A standalone build is its own program. From source the app is ``pythonw.exe``, and Task
Manager, the taskbar and shortcuts would show Python's name and logo. This keeps copies of the
base interpreter in the virtual environment's ``apps`` folder, ``okFPV.exe`` and
``FPVEdit.exe``, each with that app's logo, name and version. The folder's parent holds the
environment's ``pyvenv.cfg``, so a copy finds the same packages as the environment's own
``pythonw.exe``. Copies are made again when the interpreter, the logo or the version changes.
Windows only; elsewhere, and where a copy cannot be made, the app runs as it was started.

``python -m fpvedit.app.ownexe okFPV`` also points the app's desktop, Start menu and taskbar
shortcuts at its copy, and adds the Start menu one if there is none.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import struct
import subprocess
import sys
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from fpvedit import OKFPV_VERSION, __version__

log = logging.getLogger("fpvedit.app")

FOLDER = "apps"
STAMP = "apps.json"
BUILD = 1  # raise when what goes into the copies changes, so they are made again
COMBINED_ARG = "--okfpv"  # `python -m fpvedit.app --okfpv` is okFPV
VERSIONS = {"okFPV": OKFPV_VERSION, "FPVEdit": __version__}
ICONS = Path(__file__).parent / "icons"
_LANGUAGE = 0x0409
_RT_ICON, _RT_GROUP_ICON, _RT_VERSION, _RT_MANIFEST = 3, 14, 16, 24


def icon_file(name: str) -> Path:
    return ICONS / f"{name.lower()}.ico"


def venv_folder() -> Path | None:
    """The virtual environment this process runs in, or None."""
    return Path(sys.prefix) if sys.prefix != sys.base_prefix else None


def venv_home(venv: Path) -> Path | None:
    """The base interpreter's folder, from the environment's ``pyvenv.cfg``."""
    try:
        lines = (venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip().lower() == "home" and value.strip():
            return Path(value.strip())
    return None


def _libraries(home: Path) -> list[Path]:
    """The DLLs the interpreter loads from its own folder."""
    names = ("python3.dll", "vcruntime140.dll", "vcruntime140_1.dll")
    return [home / name for name in names if (home / name).is_file()] + sorted(
        home.glob("python3[0-9]*.dll")
    )


def _stamp(home: Path) -> dict[str, object]:
    return {
        "build": BUILD,
        "sources": {
            path.name: [path.stat().st_size, path.stat().st_mtime_ns]
            for path in (home / "pythonw.exe", *_libraries(home))
        },
        "icons": {n: hashlib.sha256(icon_file(n).read_bytes()).hexdigest() for n in VERSIONS},
        "versions": VERSIONS,
    }


def ensure(venv: Path | None = None) -> Path | None:
    """Make or refresh the copies. Their folder, or None where there are none."""
    venv = venv or venv_folder()
    if sys.platform != "win32" or venv is None:
        return None
    home = venv_home(venv)
    if home is None or not (home / "pythonw.exe").is_file():
        return None
    folder = venv / FOLDER
    try:
        stamp = _stamp(home)
        _clear_old(folder)
        if _read_stamp(folder) == stamp and all((folder / f"{n}.exe").is_file() for n in VERSIONS):
            return folder
        folder.mkdir(exist_ok=True)
        for library in _libraries(home):
            _install(folder / library.name, library.read_bytes())
        for name in VERSIONS:
            _install(folder / f"{name}.exe", (home / "pythonw.exe").read_bytes(), brand=name)
        (folder / STAMP).write_text(json.dumps(stamp), encoding="utf-8")
    except OSError as error:
        log.warning("could not make the app's own program file: %s", error)
        return None
    return folder


def command(name: str, folder: Path, arguments: Sequence[str] = ()) -> list[str]:
    """What starts the app from its copy in ``folder``."""
    # -P: a Python file in the folder the app is started from must not stand in for a library.
    start = [str(folder / f"{name}.exe"), "-P", "-m", "fpvedit.app"]
    return [*start, *([COMBINED_ARG] if name == "okFPV" else []), *arguments]


def hop(
    name: str,
    arguments: Sequence[str],
    start: Callable[[list[str]], object] | None = None,
) -> bool:
    """When the app was started as ``pythonw.exe``, start it again from its own copy. True
    when it did, and this process should end."""
    if sys.platform != "win32" or Path(sys.executable).name.lower() != "pythonw.exe":
        return False
    folder = ensure()
    if folder is None:
        return False
    try:
        (start or _start_apart)(command(name, folder, arguments))
    except OSError as error:
        log.warning("could not start %s.exe: %s", name, error)
        return False
    return True


def _start_apart(line: list[str]) -> None:
    """Start a process that outlives this one and the launcher it came from."""
    flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    breakaway = 0x01000000  # CREATE_BREAKAWAY_FROM_JOB
    try:
        subprocess.Popen(line, stdin=subprocess.DEVNULL, creationflags=flags | breakaway)
    except OSError:  # started inside a job that allows no breaking away
        subprocess.Popen(line, stdin=subprocess.DEVNULL, creationflags=flags)


def runs_as_copy() -> bool:
    executable = Path(sys.executable)
    return executable.parent.name == FOLDER and executable.stem in VERSIONS


def keep_workers() -> None:
    """Analysis worker processes start from the app's copy too. In a virtual environment
    ``multiprocessing`` starts them from the base interpreter, looked up under the running
    program's name, which only exists here."""
    if sys.platform == "win32" and runs_as_copy():
        sys._base_executable = sys.executable  # type: ignore[attr-defined]


def _read_stamp(folder: Path) -> object:
    try:
        return json.loads((folder / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _install(target: Path, data: bytes, brand: str | None = None) -> None:
    """Write ``target`` whole. One that is running cannot be overwritten, but it can be
    renamed, so it is moved aside and removed another time."""
    if brand is None and target.is_file() and target.read_bytes() == data:
        return
    fresh = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.new")
    fresh.write_bytes(data)
    try:
        if brand is not None:
            _put_resources(fresh, brand)
        try:
            fresh.replace(target)
        except PermissionError:
            target.replace(target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.old"))
            fresh.replace(target)
    finally:
        fresh.unlink(missing_ok=True)


def _clear_old(folder: Path) -> None:
    for path in [*folder.glob("*.old"), *folder.glob("*.new")]:
        try:
            path.unlink()
        except OSError:
            log.debug("%s is still running", path.name)


# --- What Windows reads from the program file: its logo, name, version and manifest.


def _put_resources(path: Path, name: str) -> None:
    """Replace the copy's resources with the app's, keeping the interpreter's manifest."""
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LoadLibraryExW.restype = wintypes.HMODULE
    kernel.LoadLibraryExW.argtypes = [wintypes.LPCWSTR, wintypes.HANDLE, wintypes.DWORD]
    kernel.FindResourceW.restype = ctypes.c_void_p
    kernel.FindResourceW.argtypes = [wintypes.HMODULE, ctypes.c_void_p, ctypes.c_void_p]
    kernel.LoadResource.restype = ctypes.c_void_p
    kernel.LoadResource.argtypes = [wintypes.HMODULE, ctypes.c_void_p]
    kernel.LockResource.restype = ctypes.c_void_p
    kernel.LockResource.argtypes = [ctypes.c_void_p]
    kernel.SizeofResource.restype = wintypes.DWORD
    kernel.SizeofResource.argtypes = [wintypes.HMODULE, ctypes.c_void_p]
    kernel.FreeLibrary.argtypes = [wintypes.HMODULE]
    kernel.BeginUpdateResourceW.restype = wintypes.HANDLE
    kernel.BeginUpdateResourceW.argtypes = [wintypes.LPCWSTR, wintypes.BOOL]
    kernel.UpdateResourceW.restype = wintypes.BOOL
    kernel.UpdateResourceW.argtypes = [
        *(wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, wintypes.WORD),
        *(ctypes.c_char_p, wintypes.DWORD),
    ]
    kernel.EndUpdateResourceW.restype = wintypes.BOOL
    kernel.EndUpdateResourceW.argtypes = [wintypes.HANDLE, wintypes.BOOL]

    def failed(step: str) -> OSError:
        return OSError(f"{step} failed for {path.name} (error {ctypes.get_last_error()})")

    # The manifest says which Windows the interpreter is made for and lets it use long paths.
    module = kernel.LoadLibraryExW(str(path), None, 0x2 | 0x20)  # as data, not to run
    if not module:
        raise failed("reading the resources")
    try:
        found = kernel.FindResourceW(module, ctypes.c_void_p(1), ctypes.c_void_p(_RT_MANIFEST))
        manifest = b""
        if found:
            size = kernel.SizeofResource(module, found)
            manifest = ctypes.string_at(
                kernel.LockResource(kernel.LoadResource(module, found)), size
            )
    finally:
        kernel.FreeLibrary(module)

    group, images = icon_resources(icon_file(name).read_bytes())
    entries = [
        (_RT_VERSION, 1, version_resource(name, VERSIONS[name])),
        *([(_RT_MANIFEST, 1, manifest)] if manifest else []),
        (_RT_GROUP_ICON, 1, group),
        *((_RT_ICON, number, image) for number, image in images),
    ]
    handle = kernel.BeginUpdateResourceW(str(path), True)  # drop Python's own resources
    if not handle:
        raise failed("opening the resources")
    for kind, number, data in entries:
        if not kernel.UpdateResourceW(
            handle, ctypes.c_void_p(kind), ctypes.c_void_p(number), _LANGUAGE, data, len(data)
        ):
            kernel.EndUpdateResourceW(handle, True)
            raise failed("writing a resource")
    if not kernel.EndUpdateResourceW(handle, False):
        raise failed("saving the resources")


def icon_resources(ico: bytes) -> tuple[bytes, list[tuple[int, bytes]]]:
    """An .ico file as a program's icon group and its numbered images."""
    _reserved, kind, count = struct.unpack_from("<HHH", ico, 0)
    if kind != 1 or count == 0:
        raise OSError("the logo file is not an icon")
    group = struct.pack("<HHH", 0, 1, count)
    images: list[tuple[int, bytes]] = []
    for index in range(count):
        *head, size, offset = struct.unpack_from("<BBBBHHII", ico, 6 + 16 * index)
        group += struct.pack("<BBBBHHIH", *head, size, index + 1)
        images.append((index + 1, ico[offset : offset + size]))
    return group, images


def version_strings(name: str, version: str) -> dict[str, str]:
    """What Task Manager and a file's Properties show."""
    return {
        "CompanyName": "Dominic Salas",
        "FileDescription": name,
        "FileVersion": version,
        "InternalName": name,
        "LegalCopyright": "MIT License",
        "OriginalFilename": f"{name}.exe",
        "ProductName": name,
        "ProductVersion": version,
    }


def version_numbers(version: str) -> tuple[int, int, int, int]:
    parts = [int(part) for part in version.split(".")[:4]]
    a, b, c, d = [*parts, 0, 0, 0, 0][:4]
    return a, b, c, d


def _pad(data: bytes) -> bytes:
    return data + b"\0" * (-len(data) % 4)


def _node(
    key: str, value: bytes = b"", *, text: bool = False, children: Iterable[bytes] = ()
) -> bytes:
    """One block of a version resource: its header, key, value and child blocks."""
    body = _pad(b"\0" * 6 + (key + "\0").encode("utf-16-le")) + value
    inner = b"".join(_pad(child) for child in children)
    if inner:
        body = _pad(body) + inner
    length = len(value) // 2 if text else len(value)
    return struct.pack("<HHH", len(body), length, 1 if text else 0) + body[6:]


def version_resource(name: str, version: str) -> bytes:
    a, b, c, d = version_numbers(version)
    high, low = (a << 16) | b, (c << 16) | d
    fixed = struct.pack(
        "<13I", 0xFEEF04BD, 0x00010000, high, low, high, low, 0x3F, 0, 0x40004, 1, 0, 0, 0
    )
    strings = [
        _node(key, (value + "\0").encode("utf-16-le"), text=True)
        for key, value in version_strings(name, version).items()
    ]
    table = _node("StringFileInfo", text=True, children=[_node("040904B0", children=strings)])
    translation = _node("Translation", struct.pack("<HH", _LANGUAGE, 1200))
    return _node(
        "VS_VERSION_INFO",
        fixed,
        children=[table, _node("VarFileInfo", text=True, children=[translation])],
    )


# --- Shortcuts.


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def shortcuts_script(name: str, folder: Path) -> str:
    """PowerShell that points the app's shortcuts at its copy, adds the Start menu one if
    there is none, and prints each shortcut it wrote. Shortcuts to anything else are left."""
    exe, *arguments = command(name, folder)
    launcher = folder.parent / "Scripts" / f"{name.lower()}-app.exe"
    return f"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$shell = New-Object -ComObject WScript.Shell
$exe = {_quote(exe)}
$arguments = {_quote(subprocess.list2cmdline(arguments))}
$menu = [Environment]::GetFolderPath('Programs')
$pins = Join-Path $env:APPDATA 'Microsoft\\Internet Explorer\\Quick Launch\\User Pinned\\TaskBar'
function Write-Link($link) {{
  $link.TargetPath = $exe
  $link.Arguments = $arguments
  $link.IconLocation = "$exe,0"
  $link.Description = {_quote(name)}
  $link.Save()
  $link.FullName
}}
foreach ($place in @([Environment]::GetFolderPath('Desktop'), $menu, $pins)) {{
  if (-not (Test-Path -LiteralPath $place)) {{ continue }}
  Get-ChildItem -LiteralPath $place -Filter *.lnk | ForEach-Object {{
    $link = $shell.CreateShortcut($_.FullName)
    if (@({_quote(str(launcher))}, $exe) -contains $link.TargetPath) {{ Write-Link $link }}
  }}
}}
$own = Join-Path $menu {_quote(name + ".lnk")}
if (-not (Test-Path -LiteralPath $own)) {{ Write-Link $shell.CreateShortcut($own) }}
"""


def point_shortcuts(name: str, folder: Path, app_id: str) -> list[Path]:
    """Point the app's shortcuts at its copy; returns those written."""
    from fpvedit.app.taskbar import set_shortcut_app_id

    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", shortcuts_script(name, folder)],
        capture_output=True,
        encoding="utf-8",
        check=True,
        creationflags=0x08000000,  # CREATE_NO_WINDOW
    )
    links = [Path(line) for line in done.stdout.splitlines() if line.strip()]
    for link in links:
        set_shortcut_app_id(link, app_id)
    return links


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Name the app's program file and shortcuts.")
    parser.add_argument("app", choices=VERSIONS)
    name = parser.parse_args(argv).app
    folder = ensure()
    if folder is None:
        print("Windows only, and run with the project's own environment.", file=sys.stderr)
        return 1
    print(folder / f"{name}.exe")
    for link in point_shortcuts(name, folder, f"{name}.App"):
        print(link)
    return 0


if __name__ == "__main__":
    sys.exit(main())
