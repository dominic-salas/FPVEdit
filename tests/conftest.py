from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

# Make the fixture generator importable as a plain module from the tests directory.
sys.path.insert(0, str(Path(__file__).parent))

# Windows the tests open are never drawn on the screen, whichever file is run on its own.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


import pytest


@pytest.fixture(autouse=True)
def _no_image_model(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never load the image or gravity model unless marked ``model`` (they download
    weights and use the GPU); those steps then behave as if the ml extra were missing."""
    if request.node.get_closest_marker("model") is None:
        from fpvedit import attitude, scenery

        monkeypatch.setattr(scenery, "available", lambda: False)
        monkeypatch.setattr(attitude, "available", lambda: False)


@pytest.fixture(autouse=True)
def _private_data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never read or write the pilot's own ratings, measurements and scores."""
    try:
        from fpvedit.app import window
    except ImportError:  # Qt is optional: nothing to protect without the app
        return

    monkeypatch.setattr(window, "installed_data_folder", lambda name: tmp_path / name)


def pytest_sessionstart(session: pytest.Session) -> None:
    """On CI (GitHub sets ``CI``), a missing FFmpeg or Qt is a broken runner, not a reason
    to skip: the integration tests would skip and the run would still look green."""
    from media_fixtures import ffmpeg_available

    if os.environ.get("CI"):
        missing = [
            name
            for name, present in (
                ("FFmpeg", ffmpeg_available()),
                ("PySide6", importlib.util.find_spec("PySide6") is not None),
            )
            if not present
        ]
        if missing:
            pytest.exit(f"CI is missing {', '.join(missing)}; tests would skip", returncode=1)


@pytest.fixture(autouse=True)
def _no_real_anahd(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test starts the AnaHD installed on the machine."""
    if importlib.util.find_spec("PySide6") is not None:
        monkeypatch.setattr("fpvedit.app.anahdpage.find_anahd", lambda *_: None)
