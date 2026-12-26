"""Combo sounds: one step up per trick in a combo, the top step repeating."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from fpvedit.combo import COMBO_VERSION, Combo, ComboRun, Trick
from fpvedit.media import find_tools
from fpvedit.streak import cue_graph, cue_times, mix_cues, streak_sounds


def combo(*ends: float) -> Combo:
    tricks = tuple(Trick(end - 0.5, end, "roll", 1.0, True, 250) for end in ends)
    return Combo(tricks, 250 * len(ends), "OK!", "x")


def test_each_trick_steps_up_and_the_top_step_repeats() -> None:
    run = ComboRun(COMBO_VERSION, (combo(2, 3, 4, 5, 6), combo(20)))
    assert cue_times([(run, 0.0, 30.0)], 3) == [(2, 0), (3, 1), (4, 2), (5, 2), (6, 2), (20, 0)]


def test_cues_follow_the_cut_and_skip_what_is_left_out() -> None:
    run = ComboRun(COMBO_VERSION, (combo(2, 3, 12),))
    # Segments 0-2.5 and 10-15: the trick at 3 s is cut out, 12 s lands 2.5 + 2 s in.
    assert cue_times([(run, 0.0, 2.5), (run, 10.0, 15.0)], 8) == [(2, 0), (4.5, 2)]
    assert cue_times([(run, 0.0, 30.0)], 0) == []


def test_sounds_are_ordered_by_the_number_they_start_with(tmp_path: Path) -> None:
    for name in ("10 top.wav", "2.wav", "1 first.mp3", "notes.txt", "extra.wav"):
        (tmp_path / name).write_bytes(b"")
    names = [p.name for p in streak_sounds(tmp_path)]
    assert names == ["1 first.mp3", "2.wav", "10 top.wav", "extra.wav"]
    assert streak_sounds(tmp_path / "missing") == ()
    assert streak_sounds(None) == ()


def test_the_graph_plays_each_step_at_its_times() -> None:
    graph = cue_graph([(1.0, 0), (2.5, 1), (4.0, 1)], [0, 1])
    assert "adelay=1000:all=1" in graph and graph.count("adelay=") == 3
    assert "asplit=2" in graph
    assert "amix=inputs=4:duration=first" in graph


def _tone(path: Path, seconds: float, freq: float, rate: int = 48000) -> None:
    t = np.arange(round(seconds * rate)) / rate
    samples = (np.sin(2 * np.pi * freq * t) * 12000 * (freq > 0)).astype(np.int16)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.repeat(samples, 2).tobytes())


def test_mixing_adds_the_sound_where_the_trick_lands(tmp_path: Path) -> None:
    try:
        tools = find_tools()
    except Exception:
        pytest.skip("FFmpeg is not installed")
    base, step = tmp_path / "base.wav", tmp_path / "1.wav"
    _tone(base, 3.0, 0)
    _tone(step, 0.2, 880)
    out = mix_cues(tools, base, [(1.5, 0)], [step], tmp_path / "mixed.wav")
    with wave.open(str(out)) as mixed:
        rate = mixed.getframerate()
        data = np.frombuffer(mixed.readframes(mixed.getnframes()), dtype=np.int16)
    loud = np.abs(data.reshape(-1, 2)[:, 0].astype(float))
    assert len(loud) == 3 * rate  # the recording's length is kept
    assert loud[:rate].max() < 100  # silent before the cue
    assert loud[round(1.55 * rate) : round(1.65 * rate)].max() > 5000
    assert mix_cues(tools, base, [], [step], tmp_path / "none.wav") == base


def test_the_flowflight_page_says_what_the_sounds_do_or_where_they_go() -> None:
    pytest.importorskip("PySide6")
    from fpvedit.app.pilotpage import describe_sounds

    folder = Path("data") / "streak sounds"
    some = describe_sounds(8, folder)
    assert "your 8 sounds, then the last one repeats" in some and str(folder) not in some
    assert "lands with your sound." in describe_sounds(1, folder)
    none = describe_sounds(0, folder)
    assert none.startswith("No combo sounds yet") and none.endswith(str(folder))
    assert describe_sounds(0, None) == ""
