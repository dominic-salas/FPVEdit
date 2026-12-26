"""The standalone build: the app and its command-line tool side by side, and the check that
the app opens."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import build_windows
import check_build

sys.path.pop(0)


def program(path: Path, kind: int) -> Path:
    """The start of a Windows program file: only what says window (2) or console (3)."""
    head = bytearray(512)
    head[:2] = b"MZ"
    struct.pack_into("<I", head, 60, 128)
    head[128:132] = b"PE\0\0"
    struct.pack_into("<H", head, 128 + 24 + 68, kind)
    path.write_bytes(head)
    return path


@pytest.mark.parametrize("app", build_windows.APPS.values(), ids=lambda app: app.name)
def test_the_command_line_tool_cannot_replace_the_app(app: build_windows.App) -> None:
    """Windows ignores case: fpvedit.exe took the place of FPVEdit.exe up to 1.1.0."""
    assert app.cli is None or app.cli.casefold() != app.name.casefold()


def test_the_command_line_tool_in_the_apps_place_is_refused(tmp_path: Path) -> None:
    program(tmp_path / "FPVEdit.exe", kind=3)
    with pytest.raises(SystemExit, match="command-line program, not the app"):
        check_build.check(tmp_path, "FPVEdit", None)


@pytest.mark.parametrize("code", [1, 2])
def test_an_app_that_opens_no_window_is_refused(
    code: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    program(tmp_path / "FPVEdit.exe", kind=2)
    monkeypatch.setattr(
        check_build, "start", lambda *_: subprocess.CompletedProcess([], code, "", "")
    )
    with pytest.raises(SystemExit, match=f"did not open its window .exit code {code}"):
        check_build.check(tmp_path, "FPVEdit", None)


def start_check(code: str, home: Path, path: str | None = None) -> int:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "HOME": str(home)}
    env.pop("XDG_DATA_HOME", None)
    if path is not None:
        env["PATH"] = path
    line = [sys.executable, "-c", code, "--start-check"]
    return subprocess.run(line, env=env, timeout=120, capture_output=True).returncode


@pytest.mark.integration
@pytest.mark.parametrize("start", ["main", "okfpv"])
def test_the_start_check_opens_the_window(start: str, tmp_path: Path) -> None:
    code = f"import sys; from fpvedit.app import {start}; sys.exit({start}())"
    assert start_check(code, tmp_path) == 0
    if sys.platform != "win32":  # there the folders do not follow HOME
        assert not (tmp_path / ".local").exists() and not (tmp_path / ".config").exists()


def test_the_start_check_fails_without_a_window(tmp_path: Path) -> None:
    hidden = (
        "import sys; from fpvedit.app import main, window; "
        "window.MainWindow.show = lambda self: None; sys.exit(main())"
    )
    assert start_check(hidden, tmp_path) == 1


def test_the_start_check_never_asks_for_ffmpeg(tmp_path: Path) -> None:
    code = "import sys; from fpvedit.app import main; sys.exit(main())"
    assert start_check(code, tmp_path, path="") == 1


def test_the_command_line_tool_does_not_open_as_the_app() -> None:
    from fpvedit.cli import main

    with pytest.raises(SystemExit) as stopped:
        main(["--start-check"])
    assert stopped.value.code == 2
