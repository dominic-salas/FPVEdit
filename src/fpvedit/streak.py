"""Combo sounds: each trick of a combo lands with a sound one step up from the trick before
it, and once the top step is reached every further trick plays the top step again.

The sounds are the user's own files in a folder (`streak_sounds`), played in the order of
the number each file name starts with; without any, the app plays its own (`chiptune.py`).
They are mixed over the recording's own sound, which stays as it is underneath.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from fpvedit.combo import ComboRun
from fpvedit.media import Tools, run_tool
from fpvedit.render import AUDIO_RATE

STREAK_FOLDER = "streak sounds"  # the user's own, in the app's data folder
BUILT_IN_FOLDER = "built-in sounds"  # the app's, beside it
SOUND_TYPES = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
CUE_GAIN = 0.9  # each sound's volume over the recording's


def streak_sounds(folder: Path | None) -> tuple[Path, ...]:
    """The sound files in ``folder``, lowest step first: ordered by the number each name
    starts with ("1.wav", "2 double.wav", ...), files without one after them by name."""
    if folder is None or not folder.is_dir():
        return ()

    def order(path: Path) -> tuple[int, str]:
        number = re.match(r"\d+", path.stem)
        return (int(number.group()) if number else 1 << 30, path.name.lower())

    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SOUND_TYPES]
    return tuple(sorted(files, key=order))


def cue_times(
    parts: Sequence[tuple[ComboRun, float, float]], steps: int
) -> list[tuple[float, int]]:
    """(seconds into the video, step) for each trick that lands in a video made of
    ``parts`` (the flight's combos, start, end on its timeline) played one after another:
    a combo's first trick plays step 0, the next step 1, up to the top step (``steps``-1),
    which then repeats."""
    if steps <= 0:
        return []
    cues = []
    offset = 0.0
    for run, low, high in parts:
        for combo in run.combos:
            for k, trick in enumerate(combo.tricks):
                if low <= trick.end < high:
                    cues.append((trick.end - low + offset, min(k, steps - 1)))
        offset += high - low
    return sorted(cues)


def cue_graph(cues: Sequence[tuple[float, int]], used: Sequence[int]) -> str:
    """Filter graph mixing input 1 + i (the sound of step ``used[i]``) at each cue's time
    over input 0, keeping input 0's length; the result is ``[a]``."""
    labels: list[str] = []
    chains = []
    for i, step in enumerate(used):
        times = [at for at, s in cues if s == step]
        outs = [f"[q{i}_{k}]" for k in range(len(times))]
        chains.append(
            f"[{1 + i}:a]aformat=sample_rates={AUDIO_RATE}:channel_layouts=stereo,"
            f"volume={CUE_GAIN},asplit={len(times)}{''.join(outs)}"
            if len(times) > 1
            else f"[{1 + i}:a]aformat=sample_rates={AUDIO_RATE}:channel_layouts=stereo,"
            f"volume={CUE_GAIN}{outs[0]}"
        )
        for k, at in enumerate(times):
            delay = round(at * 1000)
            chains.append(f"{outs[k]}adelay={delay}:all=1[d{i}_{k}]")
            labels.append(f"[d{i}_{k}]")
    count = 1 + len(labels)
    chains.append(
        f"[0:a]{''.join(labels)}amix=inputs={count}:duration=first:normalize=0,"
        f"alimiter=limit=0.95,aformat=sample_fmts=s16:sample_rates={AUDIO_RATE}"
        f":channel_layouts=stereo[a]"
    )
    return ";".join(chains)


def mix_cues(
    tools: Tools,
    sound: Path,
    cues: Sequence[tuple[float, int]],
    sounds: Sequence[Path],
    destination: Path,
) -> Path:
    """``sound`` with the step sounds mixed in at ``cues`` (`cue_times`), written to
    ``destination`` as PCM WAV; returns ``sound`` itself when there is nothing to mix."""
    if not cues or not sounds:
        return sound
    used = sorted({step for _, step in cues})
    script = destination.with_suffix(".cues.txt")
    script.write_text(cue_graph(cues, used), encoding="utf-8")
    args = [tools.ffmpeg, "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(sound)]
    for step in used:
        args += ["-i", str(sounds[step])]
    args += [
        *(tools.filter_script_option, str(script)),
        *("-map", "[a]", "-c:a", "pcm_s16le", str(destination)),
    ]
    run_tool(args, action="mixing the combo sounds")
    return destination
