"""The pilot's own star ratings of shots, kept so the rating can learn their taste.

Pressing 1-5 while a shot plays (or clicking the stars in the shot panel) appends one line
of JSON to ``my-ratings.jsonl`` in the app's data folder: the recording, the shot's times,
their stars, and the app's own rating with its parts and reasons, so the two can be compared
later. Nothing leaves the computer. A later rating of the same shot replaces the earlier one
when the file is read, and an undo is a line with 0 stars (the file is only appended to).

Exporting a montage appends what the edit said about its shots to ``my-edits.jsonl`` beside
it (`model.ShotList.outcome`: removed, exported as it was, trimmed, added, marked), in the
same form. The taste learns from those more weakly (`taste.EDITS`); a shot's own stars
always win over what an edit said about it.

"Right name?" answers in the shot panel go to ``my-names.jsonl``: the trick at a time in a
recording, the name the app gave it, the turn it measured and the pilot's answer ("yes",
"no" or the right name). They are kept apart from the edits, which hold one entry per shot.
They measure how often the names are right, the pilot's own name is shown instead of the
app's, and the app learns from them to name the pilot's other turns (`learned.py`).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fpvedit.app.clips import clip_key
from fpvedit.learned import NAMES_FILE, LearnedNames, from_answers
from fpvedit.montage import Shot
from fpvedit.rating import Quality
from fpvedit.taste import EDITS, RatedShot

RATINGS_FILE = "my-ratings.jsonl"
EDITS_FILE = "my-edits.jsonl"


def shot_key(path: Path, shot: Shot) -> str:
    return f"{clip_key(path)}|{shot.start:.2f}|{shot.end:.2f}"


def moment_key(path: Path, time: float) -> str:
    return f"{clip_key(path)}|{time:.2f}"


class MyRatings:
    def __init__(self, file: Path | None) -> None:
        self.file = file
        self.edits_file = file.with_name(EDITS_FILE) if file is not None else None
        self.names_file = file.with_name(NAMES_FILE) if file is not None else None
        self._names: dict[str, dict[str, Any]] = {}  # the latest answer for each trick
        self._learned: LearnedNames | None = None  # worked out from ``_names`` when needed
        self._stars: dict[str, int] = {}
        self._entries: dict[str, dict[str, Any]] = {}  # the latest rating of each shot
        self._edits: dict[str, dict[str, Any]] = {}  # the latest edit of each shot
        for entry in _read(file):
            try:
                stars = int(entry["stars"])
                if stars == 0:  # an undone rating
                    self._stars.pop(str(entry["key"]), None)
                    self._entries.pop(str(entry["key"]), None)
                else:
                    self._stars[str(entry["key"])] = stars
                    self._entries[str(entry["key"])] = entry
            except (ValueError, KeyError, TypeError):
                continue  # a damaged line; the others still count
        for entry in _read(self.edits_file):
            if isinstance(entry.get("key"), str):
                self._edits[entry["key"]] = entry
        for entry in _read(self.names_file):
            if isinstance(entry.get("key"), str) and isinstance(entry.get("answer"), str):
                if entry["answer"]:
                    self._names[entry["key"]] = entry
                else:  # a taken-back answer
                    self._names.pop(entry["key"], None)

    @property
    def count(self) -> int:
        return len(self._stars)

    @property
    def edit_count(self) -> int:
        """Shots an edit has said something about (trims are only kept)."""
        return sum(1 for e in self._edits.values() if e.get("edit") in EDITS)

    def stars(self, path: Path, shot: Shot) -> int | None:
        return self._stars.get(shot_key(path, shot))

    def rate(self, path: Path, shot: Shot, stars: int) -> None:
        """Remember ``stars`` (1-5) for ``shot`` of the recording at ``path``."""
        if not 1 <= stars <= 5:
            raise ValueError("stars are 1 to 5")
        entry = {**_describe(path, shot), "stars": stars}
        entry["rated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._stars[entry["key"]] = stars
        self._entries[entry["key"]] = entry
        _append(self.file, [entry])

    def unrate(self, path: Path, shot: Shot, why: str = "undone") -> None:
        """Forget the rating of ``shot`` (appends an undo line; nothing is deleted)."""
        key = shot_key(path, shot)
        self.unrate_key(key, why)

    def unrate_key(self, key: str, why: str = "undone") -> None:
        self._stars.pop(key, None)
        self._entries.pop(key, None)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        _append(self.file, [{"key": key, "stars": 0, "why": why, "rated_at": stamp}])

    def note_edits(self, outcome: list[tuple[Path, Shot, str]]) -> None:
        """Remember what an exported montage's edit said: (recording, shot, what happened).

        Keeping a shot again says less than adding or removing it did before, so an
        "exported" never replaces an earlier edit of the same shot.
        """
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        entries = []
        for path, shot, what in outcome:
            entry = {**_describe(path, shot), "edit": what, "edited_at": stamp}
            earlier = self._edits.get(entry["key"], {}).get("edit")
            if what == "exported" and earlier in EDITS and earlier != "exported":
                continue
            self._edits[entry["key"]] = entry
            entries.append(entry)
        _append(self.edits_file, entries)

    def note_name(
        self,
        path: Path,
        time: float,
        shown: str,
        answer: str,
        turn: tuple[float, float, float] | None = None,
        *,
        quad_axes: bool = False,
    ) -> None:
        """Remember the pilot's answer to "right name?" for the trick at ``time`` (seconds)
        of the recording at ``path``: "yes", "no" or the right name, with the ``turn`` it
        was about (net degrees: pitch, yaw, roll; ``quad_axes``: how they were measured) so
        the app can learn from it."""
        entry: dict[str, Any] = {
            "key": moment_key(path, time),
            "recording": str(path),
            "time": round(time, 2),
            "shown": shown,
            "answer": answer,
            "named_at": time_stamp(),
        }
        if turn is not None:
            entry["turn"] = [round(v, 1) for v in turn]
            if quad_axes:
                entry["quad_axes"] = True
        self._names[entry["key"]] = entry
        self._learned = None
        _append(self.names_file, [entry])

    def forget_name(self, path: Path, time: float) -> None:
        """Take back the answer for the trick at ``time`` (the file is only appended to)."""
        entry = {"key": moment_key(path, time), "answer": "", "named_at": time_stamp()}
        self._names.pop(entry["key"], None)
        self._learned = None
        _append(self.names_file, [entry])

    def answer(self, path: Path, time: float) -> str | None:
        """The pilot's answer for the trick at ``time``, if they gave one."""
        entry = self._names.get(moment_key(path, time))
        return str(entry["answer"]) if entry is not None else None

    def name(
        self, path: Path, time: float, shown: str, turn: tuple[float, float, float] | None = None
    ) -> str:
        """The trick's name: the pilot's own when they gave one, else what their answers
        about similar turns taught (`learned.py`), else ``shown``."""
        answer = self.answer(path, time)
        if answer not in (None, "yes", "no"):
            return str(answer)
        if answer is not None:
            return shown
        return self.learned().name(shown, turn)

    def learned(self) -> LearnedNames:
        """What the pilot's "right name?" answers taught so far."""
        if self._learned is None:
            self._learned = from_answers(self._names.values())
        return self._learned

    def names_right(self) -> tuple[int, int]:
        """How many answered names were right ("yes"), of how many answered."""
        answers = [e["answer"] for e in self._names.values()]
        return sum(1 for a in answers if a == "yes"), len(answers)

    def rated_shots(self) -> list[RatedShot]:
        """Every rating that recorded the app's own rating of the shot, then what the edits
        said about the shots without a rating, to learn from."""
        edits = [
            {**e, "stars": EDITS[e["edit"]][0], "weight": EDITS[e["edit"]][1]}
            for key, e in self._edits.items()
            if key not in self._entries and e.get("edit") in EDITS
        ]
        rated = []
        for entry in [*self._entries.values(), *edits]:
            parts = entry.get("app_parts")
            if not isinstance(parts, dict):
                continue
            try:
                quality = Quality(
                    float(parts["trick"]),
                    float(parts["clean"]),
                    float(parts["impressive"]),
                    float(parts["watchable"]),
                    tuple(str(r) for r in parts.get("reasons") or ()),
                    None if parts.get("indoorness") is None else float(parts["indoorness"]),
                    picture=(
                        tuple(float(v) for v in parts["picture"])
                        if isinstance(parts.get("picture"), list)
                        else None
                    ),
                )
                start = float(entry["start"])
                duration = float(entry["end"]) - start
                tricks = tuple(str(t) for t in entry.get("tricks") or ())
                recording = Path(str(entry["recording"])) if entry.get("recording") else None
                stars, weight = int(entry["stars"]), float(entry.get("weight", 1.0))
                rated.append(RatedShot(quality, tricks, duration, stars, recording, start, weight))
            except (KeyError, TypeError, ValueError):
                continue
        return rated

    def clear(self) -> None:
        """Forget every rating, edit and name: the files are deleted (nothing else is kept)."""
        self._stars.clear()
        self._entries.clear()
        self._edits.clear()
        self._names.clear()
        for file in (self.file, self.edits_file, self.names_file):
            if file is not None:
                file.unlink(missing_ok=True)


def time_stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _describe(path: Path, shot: Shot) -> dict[str, Any]:
    quality = shot.quality
    return {
        "key": shot_key(path, shot),
        "recording": str(path),
        "start": round(shot.start, 2),
        "end": round(shot.end, 2),
        "app_stars": quality.stars if quality is not None else None,
        "app_parts": asdict(quality) if quality is not None else None,
        "tricks": [m.name for m in shot.moments],
    }


def _read(file: Path | None) -> list[dict[str, Any]]:
    if file is None or not file.is_file():
        return []
    entries = []
    for line in file.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue  # a damaged line; the others still count
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def _append(file: Path | None, entries: list[dict[str, Any]]) -> None:
    if file is None or not entries:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
