"""Start a standalone build and check that the app opens its window.

    python scripts/check_build.py dist/FPVEdit --cli fpvedit-cli
    python scripts/check_build.py "C:/path/to/an/installed/okFPV"

The folder is a build or an installed app; its name is the app's unless ``--app`` says so.
Nothing shows on the screen, and the user's own ratings and settings are not opened.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
from pathlib import Path

LIMIT_S = 120  # a first start is slow while a virus scanner reads the new files
WINDOWED = 2  # IMAGE_SUBSYSTEM_WINDOWS_GUI; a console program is 3


def subsystem(program: Path) -> int:
    """Whether Windows starts ``program`` with a console, from its PE header."""
    head = program.read_bytes()[:4096]
    if head[:2] != b"MZ":
        raise SystemExit(f"{program} is not a Windows program")
    pe = struct.unpack_from("<I", head, 60)[0]
    return int(struct.unpack_from("<H", head, pe + 24 + 68)[0])


def start(program: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``program`` out of sight, ended if it does not finish by itself."""
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # only Windows has it
    try:
        return subprocess.run(
            [str(program), *args],
            env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=LIMIT_S,
            creationflags=hidden,
        )
    except subprocess.TimeoutExpired:
        raise SystemExit(f"{program} did not finish within {LIMIT_S} s") from None


def check(folder: Path, name: str, cli: str | None) -> None:
    """Stop with the reason unless ``folder`` holds the app ``name`` and its window opens."""
    app = folder / f"{name}.exe"
    if subsystem(app) != WINDOWED:
        raise SystemExit(f"{app} is a command-line program, not the app")
    # The check's own data folder (Qt's test folder), never the user's.
    data = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "qttest" / name
    try:
        opened = start(app, "--start-check")
        if opened.returncode != 0:
            for log in (data / "logs").glob("*.log"):
                print(log.read_text(encoding="utf-8", errors="replace"))
            raise SystemExit(f"{app} did not open its window (exit code {opened.returncode})")
    finally:
        shutil.rmtree(data, ignore_errors=True)
    print(f"{app.name} opens its window")
    if cli is not None:
        version = start(folder / f"{cli}.exe", "--version")
        if version.returncode != 0 or not version.stdout.startswith(cli):
            raise SystemExit(f"{cli}.exe does not run: {version.stdout}{version.stderr}")
        print(f"{cli}.exe runs: {version.stdout.strip()}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the build, or the installed app's folder")
    parser.add_argument("--app", help="the app's name (default: the folder's name)")
    parser.add_argument("--cli", help="the command-line tool that comes with it, if any")
    args = parser.parse_args()
    check(args.folder, args.app or args.folder.name, args.cli)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
