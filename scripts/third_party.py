"""What the Windows builds include that others made, and its licences.

    uv run python scripts/third_party.py            # rewrite THIRD_PARTY_LICENSES.md
    uv run python scripts/third_party.py --check    # fail if it is out of date

``scripts/build_windows.py`` puts the same list, with the FFmpeg it really bundles, in the
installation's ``licenses`` folder beside the licence texts.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD_PARTY_LICENSES.md"
FONTS = ROOT / "src" / "fpvedit" / "app" / "fonts"
# Texts the packages don't bring themselves: Qt's (LGPL, which adds to the GPL) and Python's.
LICENCE_TEXTS = ROOT / "packaging" / "licences"
PACKAGES = ("PySide6-Essentials", "shiboken6", "numpy", "opencv-python-headless")
# The FFmpeg build of the current releases, pinned in .github/workflows/release.yml.
FFMPEG_BUILD = "n9.1-60-g6e8d120833"


def licence(package: str) -> str:
    meta = importlib.metadata.metadata(package)
    if expression := meta.get("License-Expression"):
        return str(expression)
    named = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    if named:
        return ", ".join(sorted({c.split(" :: ")[-1] for c in named}))
    return (str(meta.get("License") or "").strip().splitlines() or ["see its licence text"])[0]


def fonts() -> list[str]:
    """The bundled typefaces by name: each has its licence text beside it."""
    stems = sorted(path.name.removesuffix("-OFL.txt") for path in FONTS.glob("*-OFL.txt"))
    return [re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", stem) for stem in stems]


def source_commit(build: str) -> str | None:
    found = re.search(r"-g([0-9a-f]{7,})", build)
    return found.group(1) if found else None


def ffmpeg_notice(build: str, gpl: bool = True) -> list[str]:
    commit = source_commit(build)
    where = f"commit `{commit}` of its Git repository" if commit else "that version"
    terms = (
        "GNU General Public License, version 3 or later: it includes GPL parts such\n"
        "as x264 and x265"
        if gpl
        else "GNU Lesser General Public License"
    )
    return [
        "## FFmpeg",
        "",
        f"The `ffmpeg` folder holds FFmpeg build `{build}`, unchanged. As built it is",
        f"under the {terms}. Its licence text is in the same folder.",
        "",
        "- The app runs FFmpeg as a separate program and does not link to it, so the app's own",
        "  code stays under the MIT licence.",
        f"- Source: https://ffmpeg.org/download.html ({where}).",
        "  The scripts that build it, which name every library inside, are at",
        "  https://github.com/BtbN/FFmpeg-Builds.",
        "- Written offer: for three years after a release, the complete corresponding source of",
        "  the FFmpeg build in it is available on request, at no more than the cost of providing",
        "  it. Ask at https://github.com/dominic-salas/FPVEdit/issues.",
        "",
        "FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project.",
    ]


def notices(build: str | None, gpl: bool = True) -> str:
    """The whole list; ``build`` is the bundled FFmpeg's version, None when there is none."""
    lines = [
        "# Third-party licences",
        "",
        "FPVEdit and okFPV are MIT licensed ([LICENSE](LICENSE)). Their Windows builds include",
        "what is listed here; the licence texts are in the installation's `licenses` folder.",
        "`scripts/third_party.py` writes this file.",
        "",
        "| Component | Version | Licence |",
        "|---|---|---|",
    ]
    for package in PACKAGES:
        version = importlib.metadata.version(package)
        lines.append(f"| {package} | {version} | {licence(package)} |")
    lines += [
        "| Python | | PSF License: `Python-LICENSE.txt` |",
        "| OpenSSL and others in Python | | see `Python-bundled-software-LICENSES.txt` |",
        "| PyInstaller bootloader | | GPL-2.0 with an exception for bundled programs |",
        *(f"| {font} (font) | | SIL Open Font License 1.1 |" for font in fonts()),
        "",
        "## Qt for Python (LGPL-3.0)",
        "",
        "PySide6, shiboken6 and the Qt libraries are used unmodified, as separate library files,",
        "under the LGPL-3.0: `LGPL-3.0.txt`, which adds to `GPL-3.0.txt`.",
        "You may use your own build of them: replace the files in an installed copy, or, for the",
        "Microsoft Store version, whose files Windows protects, build the app from its public",
        "source with `scripts/build_windows.py`. Qt's source: https://download.qt.io.",
        "",
        *(ffmpeg_notice(build, gpl) if build else ["FFmpeg is not included in this build."]),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the file is out of date")
    text = notices(FFMPEG_BUILD)
    if parser.parse_args().check:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT.name} is out of date: run scripts/third_party.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
