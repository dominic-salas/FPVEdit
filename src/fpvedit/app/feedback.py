"""Links to the GitHub forms for bugs and requests. The app only opens the page in the
browser; the pilot reads it there, and nothing is sent until they submit it."""

from __future__ import annotations

from urllib.parse import quote, urlencode

from PySide6.QtCore import QSysInfo

NEW_ISSUE = "https://github.com/dominic-salas/FPVEdit/issues/new"


def bug_url(app: str, version: str) -> str:
    """The bug form with the app's version and the system's name filled in, nothing else.
    The names are ids in ``.github/ISSUE_TEMPLATE/bug_report.yml``; GitHub fills in text
    fields from a link, but not lists."""
    fields = {
        "template": "bug_report.yml",
        "version": f"{app} {version}",
        "system": QSysInfo.prettyProductName(),
    }
    return f"{NEW_ISSUE}?{urlencode(fields, quote_via=quote)}"


def request_url() -> str:
    return f"{NEW_ISSUE}?template=feature_request.yml"
