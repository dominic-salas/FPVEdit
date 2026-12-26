"""The licence texts that a Windows build carries."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_windows  # noqa: E402


def test_a_build_carries_the_texts_of_the_licences_it_names(tmp_path: Path) -> None:
    build_windows.copy_licences("okFPV", tmp_path, "GPL")
    named = (tmp_path / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    for name, title in (
        ("LGPL-3.0.txt", "GNU LESSER GENERAL PUBLIC LICENSE"),
        ("GPL-3.0.txt", "GNU GENERAL PUBLIC LICENSE"),
        ("Python-LICENSE.txt", "PYTHON SOFTWARE FOUNDATION LICENSE"),
        ("Python-bundled-software-LICENSES.txt", "OpenSSL"),
    ):
        assert title in (tmp_path / name).read_text(encoding="utf-8"), name
        assert name in named, name
