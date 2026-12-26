"""okFPV as a Microsoft Store app: its own folder, and a package Windows can read."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtGui import QDesktopServices, QImage
from PySide6.QtWidgets import QApplication

from fpvedit.app import storeapp, window
from fpvedit.app.anahdpage import AnaHDPage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_store  # noqa: E402
import build_windows  # noqa: E402
import third_party  # noqa: E402

FAMILY = "dvsalas.okFPV_xwnhpd4n0a6b0"
_APP = QApplication.instance() or QApplication([])
_NS = {
    "p": "http://schemas.microsoft.com/appx/manifest/foundation/windows10",
    "uap": "http://schemas.microsoft.com/appx/manifest/uap/windows10",
}


@pytest.fixture
def from_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The app runs as the Store's package; returns the package's own folder."""
    monkeypatch.setattr(storeapp, "package_family", lambda: FAMILY)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    return tmp_path / "Local" / "Packages" / FAMILY


def test_this_process_is_not_a_store_app() -> None:
    assert storeapp.package_family() is None
    assert storeapp.package_folder() is None and storeapp.data_root() is None


def test_a_store_app_keeps_its_data_in_its_own_folder(from_store: Path, tmp_path: Path) -> None:
    assert window.data_folder("okFPV") == from_store / "LocalState" / "okFPV"
    assert window.installed_data_folder("okFPV") == tmp_path / "okFPV"


def test_settings_and_temporary_files_go_there_too(
    from_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEMP", "old")
    monkeypatch.setenv("TMP", "old")
    monkeypatch.setenv("TMPDIR", "")
    monkeypatch.setattr(tempfile, "tempdir", None)
    before = QSettings.defaultFormat()
    try:
        storeapp.settle_in()
        store = QSettings("okFPV", "okFPV")
        used = QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "okFPV", "okFPV")
        assert Path(used.fileName()).is_relative_to(from_store / "LocalState")
        assert store.format() == QSettings.Format.NativeFormat  # the other install's settings
        assert Path(tempfile.gettempdir()) == from_store / "TempState"
    finally:
        QSettings.setDefaultFormat(before)


@pytest.mark.parametrize("installed", [("okFPV", "FPVEdit"), ("FPVEdit",)])
def test_the_first_start_copies_the_nearest_app(
    from_store: Path, tmp_path: Path, installed: tuple[str, ...]
) -> None:
    for name in installed:
        (tmp_path / name).mkdir()
        (tmp_path / name / "my-ratings.jsonl").write_text(name, encoding="utf-8")
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    assert installed[0] in window.carry_over(window.OKFPV, settings)
    copied = from_store / "LocalState" / "okFPV" / "my-ratings.jsonl"
    assert copied.read_text(encoding="utf-8") == installed[0]
    copied.write_text("rated since", encoding="utf-8")
    assert window.carry_over(window.OKFPV, settings) == ""
    assert copied.read_text(encoding="utf-8") == "rated since"


def test_a_store_app_sends_the_pilot_to_anahds_page(
    from_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(str(url)))
    page = AnaHDPage(lambda: [], lambda: "dark", lambda: None, lambda: None)
    monkeypatch.setattr(
        page._getter, "start", lambda: pytest.fail("a Store app must not run an installer")
    )
    page.refresh()
    assert page._action.text() == "Open AnaHD website"
    assert "Install it from its website" in page._status.text()
    page._action.click()
    assert len(opened) == 1 and "dvsalas.com/anahd" in opened[0]


# --- The package.


@pytest.mark.parametrize(
    ("version", "store"), [("0.1.0", "1.1.0.0"), ("0.2.2", "1.2.2.0"), ("1.0.0", "2.0.0.0")]
)
def test_store_versions_are_allowed_and_rise(version: str, store: str) -> None:
    assert build_store.store_version(version) == store


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("store")
    built = folder / "okFPV"
    (built / "ffmpeg").mkdir(parents=True)
    (built / "okFPV.exe").write_bytes(b"MZ")
    build_store.stage(built, folder / "package")
    return folder / "package"


def test_the_manifest_is_filled_in_with_the_reserved_name(package: Path) -> None:
    text = (package / "AppxManifest.xml").read_text(encoding="utf-8")
    assert "{" not in text.split("-->", 1)[1]
    root = ET.fromstring(text)  # noqa: S314 - our own file
    identity = root.find("p:Identity", _NS)
    assert identity is not None and identity.attrib == {
        "Name": "dvsalas.okFPV",
        "Publisher": "CN=908E5A60-D7FD-40FE-AA95-EAD0C95743E1",
        "Version": build_store.store_version(window.OKFPV.version),
        "ProcessorArchitecture": "x64",
    }
    application = root.find(".//p:Application", _NS)
    assert application is not None
    assert (package / application.attrib["Executable"]).is_file()


def test_every_picture_the_manifest_names_exists_at_every_size(package: Path) -> None:
    text = (package / "AppxManifest.xml").read_text(encoding="utf-8")
    names = set(re.findall(r"Assets\\(\w+)\.png", text))
    assert len(names) == 6
    for name in names:
        for scale in (100, 125, 150, 200, 400):
            picture = QImage(str(package / "Assets" / f"{name}.scale-{scale}.png"))
            width, height = (int(n) for n in (re.findall(r"\d+", name) or ["50", "50"])[:2])
            assert abs(picture.width() - width * scale / 100) <= 1
            assert abs(picture.height() - height * scale / 100) <= 1
            seen = {
                picture.pixel(x, y)
                for x in range(0, picture.width(), 2)
                for y in range(0, picture.height(), 2)
            }
            assert len(seen) > 1, f"{name} at {scale}% is empty"
    for size in (16, 24, 32, 48, 256):
        assert (
            package / "Assets" / f"Square44x44Logo.targetsize-{size}_altform-unplated.png"
        ).is_file()


def test_an_unfinished_build_is_not_packed(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_store.stage(tmp_path, tmp_path / "package")


# --- The licences.


def test_the_licence_list_is_current() -> None:
    current = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert current == third_party.notices(third_party.FFMPEG_BUILD), "run scripts/third_party.py"


def test_the_named_ffmpeg_is_the_one_releases_bundle() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert f"ffmpeg-{third_party.FFMPEG_BUILD}-win64-gpl-shared" in workflow


def test_every_bundled_font_has_its_licence() -> None:
    texts = [path.name.removesuffix("-OFL.txt") for path in third_party.FONTS.glob("*-OFL.txt")]
    for font in third_party.FONTS.glob("*.ttf"):
        assert any(font.stem.split("-")[0] == text for text in texts), font.name


def test_a_build_carries_the_texts_of_the_licences_it_names(tmp_path: Path) -> None:
    build_windows.copy_licences("okFPV", tmp_path, ("n9.1", True))
    named = (tmp_path / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    for name, title in (
        ("LGPL-3.0.txt", "GNU LESSER GENERAL PUBLIC LICENSE"),
        ("GPL-3.0.txt", "GNU GENERAL PUBLIC LICENSE"),
        ("Python-LICENSE.txt", "PYTHON SOFTWARE FOUNDATION LICENSE"),
        ("Python-bundled-software-LICENSES.txt", "OpenSSL"),
    ):
        assert title in (tmp_path / name).read_text(encoding="utf-8"), name
        assert name in named, name
