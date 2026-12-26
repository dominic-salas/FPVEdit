"""Combo sounds: one step up per trick in a combo, the top step repeating."""

from __future__ import annotations

import wave
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from fpvedit.chiptune import built_in_sounds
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


def test_the_flowflight_page_says_whose_sounds_play() -> None:
    pytest.importorskip("PySide6")
    from fpvedit.app.pilotpage import describe_sounds

    folder = Path("data") / "streak sounds"
    assert describe_sounds(True, 0, folder).endswith(str(folder))  # the app's; yours go here
    some = describe_sounds(True, 8, folder)
    assert "the next of your 8 sounds, and the last one repeats" in some
    assert "with your sound." in describe_sounds(True, 1, folder)
    assert describe_sounds(False, 8, folder).startswith("Combo sounds are off.")


def test_the_built_in_sounds_climb_a_semitone_a_step(tmp_path: Path) -> None:
    files = built_in_sounds(tmp_path)
    assert files == streak_sounds(files[0].parent) and len(files) == 8
    sounds = [_read(file) for file in files]
    for sound in sounds:
        assert 0.4 < np.abs(sound).max() < 0.5  # loud, never clipped
    rings = [_strongest(sound, 650, 1000) for sound in sounds[:6]]
    for low, high in pairwise(rings):
        assert 12 * np.log2(high / low) == pytest.approx(1, abs=0.1)
    # The last two are runs of three and five hits.
    assert len(sounds[7]) > len(sounds[6]) > len(sounds[0])


def test_the_built_in_sounds_stay_in_tune_until_they_fade(tmp_path: Path) -> None:
    for step, file in enumerate(built_in_sounds(tmp_path)[:6]):
        sound, higher = _read(file), 2 ** (step / 12)
        for at in (0.12, 0.2, 0.28):
            start = round(at / higher * 48000)
            for part, low, high in ((0.25, 140, 220), (0.5, 280, 440), (1, 600, 850)):
                heard = _strongest(sound[start - 4000 :], low * higher, high * higher)
                off = 12 * np.log2(heard / (717 * higher * part))
                assert abs(off) < 0.25, (file.name, at, part)


def test_the_built_in_sounds_are_made_once_and_repaired(tmp_path: Path) -> None:
    files = built_in_sounds(tmp_path)
    before = [file.read_bytes() for file in files]
    written = files[0].stat().st_mtime_ns
    assert built_in_sounds(tmp_path) == files and files[0].stat().st_mtime_ns == written
    files[3].unlink()
    assert [file.read_bytes() for file in built_in_sounds(tmp_path)] == before
    assert [p.name for p in tmp_path.iterdir()] == [files[0].parent.name]  # nothing left over


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as file:
        both = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16).reshape(-1, 2)
    assert (both[:, 0] == both[:, 1]).all()
    return both[:, 0] / 32768


def _strongest(sound: np.ndarray, low: float, high: float) -> float:
    """The loudest pitch between ``low`` and ``high`` Hz while the sound rings."""
    part = sound[4000:7000] * np.hanning(3000)
    pitches = np.fft.rfftfreq(1 << 16, 1 / 48000)
    loud = np.abs(np.fft.rfft(part, 1 << 16)) * ((pitches > low) & (pitches < high))
    return float(pitches[loud.argmax()])
