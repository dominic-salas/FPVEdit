"""The logos, and what Windows shows for the app: its name, icon and shortcuts."""

from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QBuffer
from PySide6.QtGui import QColor, QGuiApplication, QImage
from PySide6.QtWidgets import QApplication

from fpvedit import OKFPV_VERSION, __version__
from fpvedit.app import brand, ownexe, taskbar
from fpvedit.app.theme import DARK, LIGHT

BRANDS = (brand.OKFPV, brand.FPVEDIT, brand.FLOWFLIGHT, brand.ANAHD)
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


@pytest.fixture(autouse=True)
def app() -> QGuiApplication:
    return QApplication.instance() or QApplication([])  # type: ignore[return-value]


@pytest.mark.parametrize("which", BRANDS, ids=lambda b: b.label)
def test_a_logo_is_a_full_grid_of_known_dots(which: brand.Brand) -> None:
    assert {len(row) for row in which.mark} == {brand.COLUMNS}
    assert len(which.mark) <= brand.COLUMNS
    known = {".", brand.TEXT, brand.MUTED, *brand.STRENGTH}
    assert set("".join(which.mark)) <= known


@pytest.mark.parametrize("which", BRANDS, ids=lambda b: b.label)
@pytest.mark.parametrize("size", brand.SIZES)
def test_the_icon_shows_the_logo_in_its_colour_at_every_size(which: brand.Brand, size: int) -> None:
    image = brand.tile(which, size)
    assert image.width() == image.height() == size
    assert image.pixelColor(0, 0).alpha() < 128  # rounded corner, smoothed
    accent = QColor(which.on_dark).rgb()
    seen = [image.pixelColor(x, y).rgb() for x in range(size) for y in range(size)]
    dots = "".join(which.mark).count("a")
    assert seen.count(accent) >= dots  # no dot of the logo is lost or washed out


def test_okfpv_has_the_red_of_the_theme_and_no_module_shares_it() -> None:
    for palette in (DARK, LIGHT):
        assert brand.OKFPV.colour(palette) == palette.accent
        others = {which.colour(palette).lower() for which in BRANDS if which != brand.OKFPV}
        assert palette.accent not in others


def test_the_logos_differ_even_at_16_pixels() -> None:
    images = [brand.tile(which, 16) for which in BRANDS]
    for index, image in enumerate(images):
        assert all(image != other for other in images[index + 1 :])


def _pictures(ico: bytes) -> dict[int, QImage]:
    _group, images = ownexe.icon_resources(ico)
    return {QImage.fromData(data).width(): QImage.fromData(data) for _n, data in images}


@pytest.mark.parametrize("which", brand.APPS, ids=lambda b: b.label)
def test_the_icon_file_is_what_the_code_draws(which: brand.Brand) -> None:
    pictures = _pictures(brand.icon_path(which).read_bytes())
    assert tuple(sorted(pictures)) == brand.SIZES
    for size, saved in pictures.items():
        drawn = brand.tile(which, size)
        for x in range(size):
            for y in range(size):
                a, b = saved.pixelColor(x, y), drawn.pixelColor(x, y)
                assert abs(a.alpha() - b.alpha()) <= 3, (size, x, y)  # smoothing varies by CPU
                assert a.alpha() < 250 or abs(a.red() - b.red()) <= 3, (size, x, y)


def test_every_product_has_its_icon_file_and_version() -> None:
    from fpvedit.app.window import FPVEDIT, OKFPV

    assert {p.name: p.version for p in (OKFPV, FPVEDIT)} == ownexe.VERSIONS
    for product in (OKFPV, FPVEDIT):
        assert ownexe.icon_file(product.name) == brand.icon_path(product.brand)
        assert product.app_id == f"{product.name}.App"  # the installer's shortcuts say the same


def test_the_logo_beside_the_name_follows_the_theme() -> None:
    mark = brand.Mark(brand.OKFPV, cell=3)
    for palette in (DARK, LIGHT):
        mark.set_palette(palette)
        image = QImage(mark.size(), QImage.Format.Format_ARGB32)
        image.fill(QColor(palette.bg))
        mark.render(image)
        seen = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(5, 20)}
        assert QColor(palette.text).name() in seen
        assert QColor(brand.OKFPV.colour(palette)).name() in seen


def test_the_installer_pictures_come_in_every_scale(tmp_path: Path) -> None:
    brand.wizard_pictures(brand.OKFPV, tmp_path)
    corners = sorted(QImage(str(p)).width() for p in tmp_path.glob("corner-*.bmp"))
    panels = sorted(QImage(str(p)).width() for p in tmp_path.glob("panel-*.bmp"))
    assert corners == [55, 68, 82, 110]
    assert panels == [164, 205, 246, 328]


# --- The program file's name and icon.


def test_the_icon_group_lists_every_image() -> None:
    ico = ownexe.icon_file("okFPV").read_bytes()
    group, images = ownexe.icon_resources(ico)
    assert struct.unpack_from("<HHH", group) == (0, 1, len(brand.SIZES))
    for index, (number, image) in enumerate(images):
        size, listed = struct.unpack_from("<IH", group, 6 + 14 * index + 8)
        assert (size, listed) == (len(image), number)


def test_a_file_that_is_no_icon_is_refused() -> None:
    buffer = QBuffer()
    with pytest.raises(OSError, match="not an icon"):
        ownexe.icon_resources(bytes(buffer.data().data()) + b"\x89PNG\r\n\x1a\n")


def test_the_version_block_measures_itself_and_names_the_app() -> None:
    block = ownexe.version_resource("okFPV", "0.1.0")
    assert struct.unpack_from("<H", block)[0] == len(block)
    assert struct.pack("<I", 0xFEEF04BD) in block
    assert "FileDescription".encode("utf-16-le") in block
    assert "okFPV".encode("utf-16-le") in block


def test_the_standalone_build_names_the_app(tmp_path: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    try:
        import build_windows
    finally:
        sys.path.pop(0)
    text = build_windows.version_file("okFPV", "0.1.0", tmp_path / "v.txt").read_text("utf-8")
    compile(text, "version", "eval")  # PyInstaller evaluates it
    assert "StringStruct('FileDescription', 'okFPV')" in text
    assert "filevers=(0, 1, 0, 0)" in text


def test_started_as_python_the_app_starts_again_under_its_own_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Scripts" / "pythonw.exe"))
    monkeypatch.setattr(ownexe, "ensure", lambda: tmp_path / "apps")
    assert ownexe.hop("okFPV", ["a clip.ts"], started.append)
    assert ownexe.hop("FPVEdit", [], started.append)
    okfpv, fpvedit = started
    assert okfpv == [
        *(str(tmp_path / "apps" / "okFPV.exe"), "-P", "-m", "fpvedit.app"),
        *("--okfpv", "a clip.ts"),
    ]
    assert fpvedit == [str(tmp_path / "apps" / "FPVEdit.exe"), "-P", "-m", "fpvedit.app"]


def test_the_app_carries_on_as_python_when_it_has_no_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def never(_line: list[str]) -> None:
        raise AssertionError("started")

    def cannot(_line: list[str]) -> None:
        raise OSError("blocked")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Scripts" / "pythonw.exe"))
    monkeypatch.setattr(ownexe, "ensure", lambda: None)
    assert not ownexe.hop("okFPV", [], never)
    monkeypatch.setattr(ownexe, "ensure", lambda: tmp_path)
    assert not ownexe.hop("okFPV", [], cannot)
    # Already the copy, a terminal's python.exe, or a standalone build: nothing to do.
    for running in ("apps/okFPV.exe", "Scripts/python.exe", "okFPV/okFPV.exe"):
        monkeypatch.setattr(sys, "executable", str(tmp_path / running))
        assert not ownexe.hop("okFPV", [], never)


def test_only_this_checkouts_shortcuts_are_changed(tmp_path: Path) -> None:
    script = ownexe.shortcuts_script("okFPV", tmp_path / "it's" / "apps")
    launcher = str(tmp_path / "it's" / "Scripts" / "okfpv-app.exe").replace("'", "''")
    assert f"@('{launcher}', $exe) -contains $link.TargetPath" in script
    assert "'-P -m fpvedit.app --okfpv'" in script


def _version_string(path: Path, key: str) -> str:
    library = ctypes.windll.version  # type: ignore[attr-defined,unused-ignore]
    size = library.GetFileVersionInfoSizeW(str(path), None)
    data = ctypes.create_string_buffer(size)
    assert library.GetFileVersionInfoW(str(path), 0, size, data)
    value, length = ctypes.c_wchar_p(), ctypes.c_uint()
    query = f"\\StringFileInfo\\040904B0\\{key}"
    assert library.VerQueryValueW(data, query, ctypes.byref(value), ctypes.byref(length))
    return value.value or ""


@pytest.fixture
def venv(tmp_path: Path) -> Path:
    """A virtual environment folder that borrows the running base interpreter."""
    folder = tmp_path / "venv"
    folder.mkdir()
    (folder / "pyvenv.cfg").write_text(f"home = {sys.base_prefix}\n", encoding="utf-8")
    return folder


@windows_only
def test_the_copies_carry_each_apps_name_and_version(venv: Path) -> None:
    folder = ownexe.ensure(venv)
    assert folder == venv / "apps"
    for name, version in (("okFPV", OKFPV_VERSION), ("FPVEdit", __version__)):
        assert _version_string(folder / f"{name}.exe", "FileDescription") == name
        assert _version_string(folder / f"{name}.exe", "ProductVersion") == version
    made = (folder / "okFPV.exe").stat().st_mtime_ns
    assert ownexe.ensure(venv) == folder
    assert (folder / "okFPV.exe").stat().st_mtime_ns == made  # made once


WORKERS = """
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from fpvedit.app.ownexe import keep_workers
from fpvedit.app.ownexe import runs_as_copy

if __name__ == "__main__":
    keep_workers()
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        worker = pool.submit(runs_as_copy).result(60)
    Path(sys.argv[1]).write_text(f"{runs_as_copy()} {worker}")
"""


@windows_only
def test_the_app_and_its_workers_run_from_the_copy(venv: Path, tmp_path: Path) -> None:
    folder = ownexe.ensure(venv)
    assert folder is not None
    script, result = tmp_path / "workers.py", tmp_path / "result.txt"
    script.write_text(WORKERS, encoding="utf-8")
    source = Path(ownexe.__file__).parents[2]
    subprocess.run(
        [str(folder / "okFPV.exe"), str(script), str(result)],
        check=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(source)},
        creationflags=0x08000000,
    )
    assert result.read_text() == "True True"


@windows_only
def test_a_shortcut_takes_the_windows_app_id(tmp_path: Path) -> None:
    link = tmp_path / "okFPV.lnk"
    make = (
        "$l = (New-Object -ComObject WScript.Shell).CreateShortcut($env:LINK); "
        "$l.TargetPath = 'C:\\Windows\\notepad.exe'; $l.Save()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", make],
        check=True,
        timeout=60,
        env={**os.environ, "LINK": str(link)},
        creationflags=0x08000000,
    )
    assert "okFPV.App".encode("utf-16-le") not in link.read_bytes()
    taskbar.set_shortcut_app_id(link, "okFPV.App")
    assert "okFPV.App".encode("utf-16-le") in link.read_bytes()
