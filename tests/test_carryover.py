"""okFPV's first start copies FPVEdit's ratings, scores and settings, and never changes them."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings

from fpvedit.app import window
from fpvedit.app.carryover import bring_data, bring_settings
from fpvedit.app.settings import AppSettings


def fpvedit_data(folder: Path) -> Path:
    (folder / "streak sounds").mkdir(parents=True)
    (folder / "streak sounds" / "1.wav").write_bytes(b"sound")
    (folder / "measurements").mkdir()
    (folder / "measurements" / "big.npz").write_bytes(b"x")
    (folder / "logs").mkdir()
    for name in ("my-ratings.jsonl", "my-edits.jsonl", "my-names.jsonl"):
        (folder / name).write_text(f'{{"key": "{name}"}}\n', encoding="utf-8")
    with closing(sqlite3.connect(folder / "flights.sqlite")) as db, db:
        db.execute("CREATE TABLE flights (name TEXT)")
        db.execute("INSERT INTO flights VALUES ('a.ts')")
    return folder


def digests(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def ini(path: Path) -> QSettings:
    return QSettings(str(path), QSettings.Format.IniFormat)


def test_ratings_scores_and_sounds_are_copied_and_the_originals_kept(tmp_path: Path) -> None:
    source, target = fpvedit_data(tmp_path / "FPVEdit"), tmp_path / "okFPV"
    before = digests(source)
    with closing(sqlite3.connect(source / "flights.sqlite")):  # FPVEdit is open meanwhile
        assert bring_data(source, target)
    assert digests(source) == before
    copied = digests(target)
    for name in ("my-ratings.jsonl", "my-edits.jsonl", "my-names.jsonl"):
        assert copied[name] == before[name]
    assert (target / "streak sounds" / "1.wav").read_bytes() == b"sound"
    with closing(sqlite3.connect(target / "flights.sqlite")) as db:
        assert db.execute("SELECT name FROM flights").fetchall() == [("a.ts",)]
    assert not (target / "measurements").exists() and not (target / "logs").exists()


def test_only_the_first_start_copies(tmp_path: Path) -> None:
    source, target = fpvedit_data(tmp_path / "FPVEdit"), tmp_path / "okFPV"
    assert bring_data(source, target)
    (target / "my-ratings.jsonl").write_text("rated in okFPV\n", encoding="utf-8")
    assert not bring_data(source, target)
    assert (target / "my-ratings.jsonl").read_text(encoding="utf-8") == "rated in okFPV\n"


def test_without_fpvedit_there_is_nothing_to_copy(tmp_path: Path) -> None:
    assert not bring_data(tmp_path / "FPVEdit", tmp_path / "okFPV")
    assert list(tmp_path.iterdir()) == []


def test_a_failed_copy_leaves_nothing_half_done(tmp_path: Path) -> None:
    source, target = fpvedit_data(tmp_path / "FPVEdit"), tmp_path / "okFPV"
    (source / "flights.sqlite").write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        bring_data(source, target)
    assert [path.name for path in tmp_path.iterdir()] == ["FPVEdit"]


def test_settings_are_copied_once(tmp_path: Path) -> None:
    old, new = ini(tmp_path / "old.ini"), ini(tmp_path / "new.ini")
    old.setValue("window/theme", "light")
    old.setValue("review/min_stars", 4)
    assert bring_settings(old, new, tmp_path)
    assert new.value("window/theme") == "light" and int(str(new.value("review/min_stars"))) == 4
    new.setValue("window/theme", "dark")
    assert not bring_settings(old, new, tmp_path)
    assert new.value("window/theme") == "dark" and old.value("window/theme") == "light"


def test_montages_go_to_okfpvs_own_folder_unless_the_pilot_chose_one(tmp_path: Path) -> None:
    videos = tmp_path / "Videos" / "FPVEdit"
    for number, (chosen, kept) in enumerate(
        ((videos, None), (tmp_path / "mine", tmp_path / "mine"))
    ):
        old, new = ini(tmp_path / f"old{number}.ini"), ini(tmp_path / f"new{number}.ini")
        AppSettings(old).output_folder = chosen
        AppSettings(old).theme = "light"
        assert bring_settings(old, new, videos)
        assert AppSettings(new).output_folder == kept and AppSettings(new).theme == "light"
        assert AppSettings(old).output_folder == chosen


def test_okfpv_and_fpvedit_keep_separate_data(tmp_path: Path) -> None:
    fpvedit_data(tmp_path / "FPVEdit")  # the tests' private data folder
    settings = ini(tmp_path / "s.ini")
    assert window.carry_over(window.FPVEDIT, settings) == ""
    assert not (tmp_path / "okFPV").exists()
    assert "copied" in window.carry_over(window.OKFPV, settings)
    assert window.cache_folder("okFPV") == tmp_path / "okFPV" / "measurements"
    assert window.videos_folder("okFPV").name == "okFPV"
    history = window.open_history("okFPV")
    assert history is not None
    history.close()


def test_a_copy_that_fails_does_not_stop_okfpv(tmp_path: Path) -> None:
    fpvedit_data(tmp_path / "FPVEdit")
    (tmp_path / "FPVEdit" / "flights.sqlite").write_bytes(b"not a database" * 100)
    assert "could not copy" in window.carry_over(window.OKFPV, ini(tmp_path / "s.ini"))
