"""okFPV's first start: bring over what the pilot already has in FPVEdit.

The two apps are installed side by side and each keeps its own ratings, scores and settings,
so neither can damage the other's. Someone moving from FPVEdit should not start from nothing,
though: the first time okFPV runs, it copies them. FPVEdit's own files and settings are only
read. Saved measurements are not copied, because they can be large and are made again when a
recording is added.
"""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from PySide6.QtCore import QSettings

from fpvedit.app.myratings import EDITS_FILE, RATINGS_FILE
from fpvedit.app.settings import OUTPUT_FOLDER
from fpvedit.history import HISTORY_FILE
from fpvedit.learned import NAMES_FILE
from fpvedit.streak import STREAK_FOLDER

ANSWERS = (RATINGS_FILE, EDITS_FILE, NAMES_FILE)


def bring_data(source: Path, target: Path) -> bool:
    """Copy the ratings, edits, names, flight scores and combo sounds in ``source`` to
    ``target``, unless ``target`` exists already. The copy is made beside it and renamed
    once complete, so an interrupted one is started again. Returns whether it copied."""
    if target.exists() or not source.is_dir():
        return False
    partial = target.with_name(f"{target.name}.partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        for name in ANSWERS:
            if (source / name).is_file():
                shutil.copy2(source / name, partial / name)
        if (source / HISTORY_FILE).is_file():
            _copy_database(source / HISTORY_FILE, partial / HISTORY_FILE)
        if (source / STREAK_FOLDER).is_dir():
            shutil.copytree(source / STREAK_FOLDER, partial / STREAK_FOLDER)
        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return True


def _copy_database(source: Path, target: Path) -> None:
    """A consistent copy even while FPVEdit has the database open."""
    with (
        closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True)) as old,
        closing(sqlite3.connect(target)) as new,
    ):
        old.backup(new)


def bring_settings(source: QSettings, target: QSettings, videos: Path) -> bool:
    """Copy every setting in ``source``, unless ``target`` has some already. The montage
    folder is copied only if the pilot chose one: ``videos``, where FPVEdit saves by default,
    is left out, so that okFPV uses its own."""
    source.setFallbacksEnabled(False)
    if target.allKeys() or not source.allKeys():
        return False
    for key in source.allKeys():
        value = source.value(key)
        if key == OUTPUT_FOLDER and value and Path(str(value)) == videos:
            continue
        target.setValue(key, value)
    return True
