"""The menu's links to GitHub's forms: they name real forms and fields, and give away nothing."""

from __future__ import annotations

import getpass
import platform
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest

from media_fixtures import ffmpeg_available
from test_okfpv import make_window

pytest.importorskip("PySide6")
FORMS = Path(__file__).parents[1] / ".github" / "ISSUE_TEMPLATE"


def text_fields(form: str) -> set[str]:
    """Ids of the form's text fields, the only ones GitHub fills in from a link."""
    text = (FORMS / form).read_text(encoding="utf-8")
    return set(re.findall(r"- type: (?:input|textarea)\n    id: (\w+)", text))


@pytest.fixture
def chosen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Click a menu item with a browser that works or not; what was opened and said."""
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QMessageBox

    def choose(text: str, *, combined: bool, browser: bool = True) -> tuple[list[str], list[str]]:
        opened: list[str] = []
        said: list[str] = []

        def open_url(url: Any) -> bool:
            opened.append(bytes(url.toEncoded().data()).decode())
            return browser

        monkeypatch.setattr(QDesktopServices, "openUrl", open_url)
        monkeypatch.setattr(QMessageBox, "information", lambda *args: said.append(args[2]))
        window = make_window(tmp_path, combined)
        try:
            items = window._menu_button.menu().actions()
            (item,) = [a for a in items if a.text() == text]
            item.trigger()
        finally:
            window.close()
        return opened, said

    return choose


needs_ffmpeg = pytest.mark.skipif(not ffmpeg_available(), reason="needs FFmpeg")


@needs_ffmpeg
@pytest.mark.parametrize("combined", [True, False])
def test_report_a_bug_opens_the_form_with_only_the_versions(
    chosen: Callable[..., Any], combined: bool
) -> None:
    from fpvedit import OKFPV_VERSION, __version__

    (url,), said = chosen("Report a bug…", combined=combined)
    parts = urlsplit(url)
    fields = {key: values[0] for key, values in parse_qs(parts.query).items()}
    page = f"{parts.scheme}://{parts.netloc}{parts.path}"
    assert page == "https://github.com/dominic-salas/FPVEdit/issues/new"
    form = fields.pop("template")
    assert set(fields) == {"version", "system"} <= text_fields(form)
    assert fields["version"] == (f"okFPV {OKFPV_VERSION}" if combined else f"FPVEdit {__version__}")
    assert fields["system"]
    for private in (str(Path.home()), platform.node(), f"/{getpass.getuser()}"):
        assert private not in "".join(fields.values())
    assert said == []


@needs_ffmpeg
def test_request_a_feature_opens_its_form(chosen: Callable[..., Any]) -> None:
    (url,), _ = chosen("Request a feature…", combined=True)
    assert parse_qs(urlsplit(url).query) == {"template": ["feature_request.yml"]}
    assert (FORMS / "feature_request.yml").is_file()


@needs_ffmpeg
def test_without_a_browser_the_address_is_shown(chosen: Callable[..., Any]) -> None:
    _, said = chosen("Report a bug…", combined=True, browser=False)
    assert len(said) == 1
    assert "https://github.com/dominic-salas/FPVEdit/issues/new" in said[0]


@pytest.mark.parametrize("form", ["bug_report.yml", "feature_request.yml"])
def test_the_forms_cover_every_app(form: str) -> None:
    text = (FORMS / form).read_text(encoding="utf-8")
    for app in ("okFPV", "FPVEdit", "FlowFlight"):
        assert f"        - {app}\n" in text


def test_the_readme_links_both_forms() -> None:
    readme = (FORMS.parents[1] / "README.md").read_text(encoding="utf-8")
    for form in ("bug_report.yml", "feature_request.yml"):
        assert f"/issues/new?template={form})" in readme
