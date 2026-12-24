"""The montage being edited in the app: its shots in playing order, and the edits on them.

No Qt here, so the editing rules are tested like the rest of the engine. Shots from one
clip never overlap (each moment is shown once); any other order or length is the user's
choice, since they are the editor. Every edit can be undone.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from pathlib import Path

from fpvedit.lines import Line, LinesConfig, pick_lines
from fpvedit.montage import CutMap, Shot, shot_at, strength
from fpvedit.pipeline import Clip, lines_as_shots

MIN_SHOT_S = 1.0  # a trim never makes a shot shorter than this


def lines_montage(clips: Sequence[Clip], config: LinesConfig) -> tuple[tuple[Line, ...], ShotList]:
    """The picked lines of already analysed clips, as an editable list of whole shots.

    Nothing is analysed again: the lines were found with the clips. The other lines of
    the clips are the candidates a swap or an added line chooses from."""
    found = [line for clip in clips for line in clip.lines]
    modified: dict[int, float] = {}
    for clip in clips:
        try:
            modified[clip.index] = clip.info.path.stat().st_mtime
        except OSError:
            continue  # the file moved: its copies cannot be told apart by age
    picked = pick_lines(found, config, modified)
    durations = {clip.index: clip.analysed_duration for clip in clips}
    return picked, ShotList(lines_as_shots(picked), lines_as_shots(found), durations)


def overlaps(a: Shot, b: Shot) -> bool:
    return a.clip == b.clip and a.start < b.end and b.start < a.end


class ShotList:
    def __init__(
        self,
        shots: Sequence[Shot],
        candidates: Sequence[Shot],
        durations: dict[int, float],
        cuts: dict[int, CutMap] | None = None,
    ) -> None:
        """``durations`` gives each clip's analysed length, which trims stay inside;
        ``cuts`` what a shot marked by hand in each clip needs (`mark`)."""
        self._shots = tuple(shots)
        self._saved = tuple(shots)  # as it was made or last exported
        self._proposed = tuple(shots)  # what the app picked, to compare the edit against
        self._candidates = tuple(candidates)
        self._durations = dict(durations)
        self._cuts = dict(cuts or {})
        self._marked: set[Shot] = set()  # built by the pilot with `mark`
        self._history: list[tuple[Shot, ...]] = []
        moments = {(s.clip, m) for s in (*shots, *candidates) for m in s.moments}
        self._moments = sorted(moments, key=lambda cm: (cm[0], cm[1].time))

    def can_mark(self, clip: int) -> bool:
        return clip in self._cuts

    def clip_duration(self, clip: int) -> float:
        return self._durations.get(clip, 0.0)

    def mark(self, clip: int, time: float) -> int:
        """Build a shot of ``clip`` around ``time`` (seconds into the recording), in the
        room between that clip's other shots, and add it; returns its position.

        Raises ValueError when the clip cannot be marked in or there is no room there.
        """
        cuts = self._cuts.get(clip)
        if cuts is None:
            raise ValueError("that clip has no analysis to build a shot from")
        same = [s for s in self._shots if s.clip == clip]
        if any(s.start <= time < s.end for s in same):
            raise ValueError("that moment is already in the montage")
        low = max([0.0, *(s.end for s in same if s.end <= time)])
        high = min([self._durations.get(clip, time), *(s.start for s in same if s.start > time)])
        found = [m for c, m in self._moments if c == clip]
        shot = shot_at(clip, time, cuts, found, (low, high))
        if shot is None:
            raise ValueError("there is no room for a shot there")
        self._marked.add(shot)
        return self.add(shot)

    @property
    def shots(self) -> tuple[Shot, ...]:
        return self._shots

    @property
    def duration(self) -> float:
        return sum(shot.duration for shot in self._shots)

    @property
    def edited(self) -> bool:
        """Whether the pilot changed it since it was made or last exported."""
        return self._shots != self._saved

    def note_saved(self) -> None:
        self._saved = self._shots

    @property
    def can_undo(self) -> bool:
        return bool(self._history)

    def undo(self) -> None:
        if self._history:
            self._shots = self._history.pop()

    def _set(self, shots: Iterable[Shot]) -> None:
        new = tuple(shots)
        if new != self._shots:
            self._history.append(self._shots)
            self._shots = new

    def remove(self, index: int) -> None:
        self._set(s for i, s in enumerate(self._shots) if i != index)

    def move(self, index: int, to: int) -> None:
        """Move the shot at ``index`` so it ends up at position ``to``."""
        shots = list(self._shots)
        shot = shots.pop(index)
        shots.insert(max(0, min(to, len(shots))), shot)
        self._set(shots)

    def trim(self, index: int, *, start: float = 0.0, end: float = 0.0) -> None:
        """Move the shot's start and end by these many seconds (negative is earlier).

        The ends stop at the clip's ends and at the neighbouring shots of the same clip; a
        trim that would leave less than `MIN_SHOT_S` does nothing.
        """
        shot = self._shots[index]
        others = [s for i, s in enumerate(self._shots) if i != index and s.clip == shot.clip]
        low = max([0.0, *(s.end for s in others if s.end <= shot.start)])
        clip_end = self._durations.get(shot.clip, shot.end)
        high = min([clip_end, *(s.start for s in others if s.start >= shot.end)])
        new_start = max(low, shot.start + start)
        new_end = min(high, shot.end + end)
        if new_end - new_start >= MIN_SHOT_S:
            moments = tuple(
                m for c, m in self._moments if c == shot.clip and new_start <= m.time < new_end
            )
            retimed = dataclasses.replace(shot, start=new_start, end=new_end, moments=moments)
            self._replace_at(index, retimed)

    def replace(self, index: int, candidate: Shot) -> None:
        """Swap the shot at ``index`` for ``candidate`` (it must fit beside the others)."""
        if any(overlaps(candidate, s) for i, s in enumerate(self._shots) if i != index):
            raise ValueError("that shot overlaps another shot of the same clip")
        self._replace_at(index, candidate)

    def add(self, candidate: Shot) -> int:
        """Add ``candidate`` after the shots that come before it in clip and time order;
        returns its position."""
        if any(overlaps(candidate, s) for s in self._shots):
            raise ValueError("that shot overlaps another shot of the same clip")
        key = (candidate.clip, candidate.start)
        position = sum(1 for s in self._shots if (s.clip, s.start) < key)
        shots = list(self._shots)
        shots.insert(position, candidate)
        self._set(shots)
        return position

    def _replace_at(self, index: int, shot: Shot) -> None:
        self._set(shot if i == index else s for i, s in enumerate(self._shots))

    def alternatives(self, index: int | None = None, limit: int = 12) -> list[Shot]:
        """Candidates that fit beside the current shots, without near-copies: the pilot's
        predicted stars first (`taste.py`, learned from their ratings and edits), then
        what the shot shows.

        With ``index``: those from the same clip as that shot, which could replace it.
        Without: those from every clip, which could be added.
        """
        current = self._shots[index] if index is not None else None
        kept = [s for i, s in enumerate(self._shots) if i != index]
        pool = [
            c
            for c in self._candidates
            if (current is None or c.clip == current.clip)
            and c != current
            and not any(overlaps(c, s) for s in kept)
            and (current is None or not _mostly_same(c, current))
        ]
        chosen: list[Shot] = []
        for candidate in sorted(pool, key=lambda c: (-_stars(c), -strength(c), c.clip, c.start)):
            if any(overlaps(candidate, c) for c in chosen):
                continue  # candidates overlap each other a lot; show each moment once
            chosen.append(candidate)
            if len(chosen) == limit:
                break
        return chosen

    def outcome(self) -> list[tuple[Shot, str]]:
        """What the edit says about each shot: the app's picks that were "removed" (or
        swapped out), kept as they were ("exported"), or only "trimmed" (with their new
        times), the shots "added" from the candidates and those "marked" by hand.

        Read when the montage is exported, so an undone edit says nothing.
        """
        final = set(self._shots)
        kept = [s for s in self._proposed if s in final]
        gone = [s for s in self._proposed if s not in final]
        result = [(s, "exported") for s in kept]
        for shot in self._shots:
            if shot in self._proposed:
                continue
            was = next((s for s in gone if _mostly_same(s, shot) and _same_moments(s, shot)), None)
            if was is not None:
                gone.remove(was)
                result.append((shot, "trimmed"))
            else:
                result.append((shot, "marked" if shot in self._marked else "added"))
        result.extend((s, "removed") for s in gone)
        return result


@dataclasses.dataclass
class FlightImport:
    """Recordings added on the FlowFlight page, until each has its score."""

    batch: int  # they are one import in the history
    waiting: list[Path] = dataclasses.field(default_factory=list)
    added: set[Path] = dataclasses.field(default_factory=set)
    scored: int = 0  # new in the history
    unreadable: list[str] = dataclasses.field(default_factory=list)
    unusable: list[str] = dataclasses.field(default_factory=list)  # read, but no flying in it
    unsaved: list[str] = dataclasses.field(default_factory=list)  # not in the history

    @property
    def total(self) -> int:
        return len(self.added)

    def add(self, paths: Sequence[Path]) -> None:
        new = [path for path in paths if path not in self.waiting]
        self.waiting += new
        self.added.update(new)
        for path in new:  # it may work this time
            for names in (self.unreadable, self.unusable, self.unsaved):
                if path.name in names:
                    names.remove(path.name)

    def drop(self, path: Path) -> None:
        """``path`` was taken off the list before it was read."""
        self.waiting.remove(path)
        self.added.discard(path)

    def text(self) -> str:
        """How far it is, and the recordings that got no score."""
        parts = []
        if self.waiting:
            parts.append(f"Reading {self.total - len(self.waiting) + 1} of {self.total}")
        if self.unreadable:
            parts.append(f"Could not read {', '.join(self.unreadable)}.")
        if self.unusable:
            parts.append(f"No flying found in {', '.join(self.unusable)}.")
        if self.unsaved:
            parts.append(
                f"Could not save the score of {', '.join(self.unsaved)}. "
                "Menu, Open the log folder has the details."
            )
        if not parts and self.total and not self.scored:
            parts.append("Already scored.")
        return "   ".join(parts)


def _stars(shot: Shot) -> float:
    if shot.quality is None:
        return 3.0
    return shot.quality.taste if shot.quality.taste is not None else float(shot.quality.stars)


def _same_moments(a: Shot, b: Shot) -> bool:
    """Whether a trim of one could have made the other (a trim only drops moments)."""
    return set(a.moments) <= set(b.moments) or set(b.moments) <= set(a.moments)


def _mostly_same(a: Shot, b: Shot) -> bool:
    shared = min(a.end, b.end) - max(a.start, b.start)
    return a.clip == b.clip and shared > 0.5 * min(a.duration, b.duration)


def shot_starts(shots: Sequence[Shot]) -> list[float]:
    """Where each shot starts on the montage's own timeline (seconds from its start)."""
    starts: list[float] = []
    total = 0.0
    for shot in shots:
        starts.append(total)
        total += shot.duration
    return starts


def locate(shots: Sequence[Shot], seconds: float) -> tuple[int, float]:
    """The shot playing ``seconds`` into the montage and the matching time in its clip.

    Times before the start give the first shot's start; times at or after the end give
    the last shot's end. Raises ValueError for an empty montage.
    """
    if not shots:
        raise ValueError("the montage has no shots")
    for index, start in enumerate(shot_starts(shots)):
        shot = shots[index]
        if seconds < start + shot.duration:
            return index, shot.start + max(0.0, seconds - start)
    return len(shots) - 1, shots[-1].end


def montage_time(shots: Sequence[Shot], index: int, clip_seconds: float) -> float:
    """``clip_seconds`` in shot ``index`` as seconds into the montage."""
    shot = shots[index]
    offset = min(max(clip_seconds, shot.start), shot.end) - shot.start
    return shot_starts(shots)[index] + offset


def drop_position(dragged: int, gap: int) -> int:
    """`ShotList.move` target for a shot at ``dragged`` dropped into ``gap`` (0 = before
    the first shot, n = after the last)."""
    return gap if gap <= dragged else gap - 1


def rating(shot: Shot, montage: Sequence[Shot]) -> int:
    """1-5 stars for ``shot``: its own rating (`rating.py`) when it has one; otherwise
    where its strength falls among the shots of ``montage`` (one shot alone gets 3)."""
    if shot.quality is not None:
        return shot.quality.stars
    others = [strength(s) for s in montage if s != shot]
    if not others:
        return 3
    value = strength(shot)
    below = sum(1 for o in others if o < value) + 0.5 * sum(1 for o in others if o == value)
    return min(5, 1 + int(5 * below / len(others)))
