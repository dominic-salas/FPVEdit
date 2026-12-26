"""Pack the standalone okFPV build into a Microsoft Store package (.msix).

    uv run python scripts/build_windows.py --app okFPV --ffmpeg C:/path/to/ffmpeg/bin
    uv run python scripts/build_store.py --tools "C:/path/with/makeappx and makepri"

``--tools`` is the folder with ``makeappx.exe`` and ``makepri.exe`` from the Windows SDK
(or the Microsoft.Windows.SDK.BuildTools package). Without it only the package's folder is
made, which works on any system. The package is not signed: the Store signs it. See
docs/releasing.md.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from fpvedit import OKFPV_VERSION

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "packaging" / "store" / "AppxManifest.xml"
APP = "okFPV"


def store_version(version: str) -> str:
    """The Store refuses a version that starts with 0 and keeps the fourth number for itself,
    so okFPV 0.1.0 is 1.1.0.0 there. Always adding 1 keeps later versions higher."""
    major, minor, patch = (int(part) for part in version.split("."))
    return f"{major + 1}.{minor}.{patch}.0"


def draw_images(folder: Path) -> str:
    """The package's pictures, from the logo; returns the colour behind them."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    from fpvedit.app.brand import OKFPV, store_pictures
    from fpvedit.app.theme import DARK

    _ = QGuiApplication.instance() or QGuiApplication([])
    store_pictures(OKFPV, folder)
    return DARK.bg


def stage(built: Path, folder: Path) -> str:
    """Lay out the package in ``folder``: the app, its pictures and the manifest."""
    if not (built / f"{APP}.exe").is_file() or not (built / "ffmpeg").is_dir():
        raise SystemExit(f"{built} is not a finished {APP} build with FFmpeg")
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(built, folder)
    background = draw_images(folder / "Assets")
    version = store_version(OKFPV_VERSION)
    text = MANIFEST.read_text(encoding="utf-8")
    text = text.replace('Version="{version}"', f'Version="{version}"')
    text = text.replace('"{background}"', f'"{background}"')
    (folder / "AppxManifest.xml").write_text(text, encoding="utf-8")
    return version


def index_pictures(makepri: Path, package: Path, work: Path) -> None:
    """``resources.pri`` tells Windows which picture fits which size. Only the pictures are
    indexed, and into one file: the tool's own settings would split them by size."""
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(package / "Assets", work / "root" / "Assets")
    config = work / "priconfig.xml"
    _run(makepri, "createconfig", "/cf", config, "/dq", "en-US", "/o")
    tree = ET.parse(config)  # noqa: S314 - just written by makepri
    for split in tree.getroot().findall("packaging"):
        tree.getroot().remove(split)
    tree.write(config, encoding="utf-8", xml_declaration=True)
    _run(
        *(makepri, "new", "/pr", work / "root", "/cf", config),
        *("/mn", package / "AppxManifest.xml", "/of", package / "resources.pri", "/o"),
    )


def _run(*command: str | Path) -> None:
    subprocess.run([str(part) for part in command], check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--built", type=Path, default=ROOT / "dist" / APP, help="the build")
    parser.add_argument("--out", type=Path, default=ROOT / "dist", help="output folder")
    parser.add_argument("--tools", type=Path, help="folder with makeappx.exe and makepri.exe")
    args = parser.parse_args()
    package = ROOT / "build" / "store" / "package"
    version = stage(args.built, package)
    if args.tools is None:
        print(f"Laid out {package} (version {version}); not packed, no --tools given")
        return 0
    index_pictures(args.tools / "makepri.exe", package, package.with_name("pri"))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / f"{APP}-{version}-store.msix"
    _run(args.tools / "makeappx.exe", "pack", "/d", package, "/p", target, "/o")
    with target.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    print(f"Packed {target} ({target.stat().st_size / 1e6:.0f} MB)\nSHA-256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
