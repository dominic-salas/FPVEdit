"""The combo sounds that come with the app (`streak.py`), made from nothing but arithmetic, so
no sound file ships with it.

Every sound is one hit, built the way an 8-bit console would: a stepped triangle wave dropping
in pitch for the kick, two pulse waves two octaves apart for the ring, and shift-register
noise, with volumes and pitches that move in steps. The first six sounds play it a semitone
higher each time, the seventh is three hits and the eighth is five.
"""

from __future__ import annotations

import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

RATE = 48000
OVER = 8  # the waves are drawn this many times finer, so their edges do not whistle
VERSION = 1  # raise it when the sounds change, so saved copies are made again
LENGTH = 0.448  # seconds of the lowest hit; higher ones are shorter by their pitch
KICK_FRAME, RING_FRAME = 1 / 240, 1 / 60  # how often volume and pitch step, in seconds
LEVELS = 15  # a 4-bit volume

Curve = tuple[tuple[float, float], ...]  # (seconds, value) with straight lines between
Samples = NDArray[np.float64]

KICK_PITCH: Curve = ((0.028, 440), (0.042, 430), (0.050, 235), (0.056, 107), (0.085, 107))
KICK_PITCH += ((0.095, 150), (0.45, 140))
KICK: Curve = ((0.028, 0), (0.033, 0.6), (0.042, 0.8), (0.054, 1), (0.066, 0.85), (0.080, 0.45))
KICK += ((0.095, 0.45), (0.11, 0.18), (0.30, 0.15), (0.40, 0.02), (0.448, 0))
RING_PITCH: Curve = ((0, 717), (0.165, 712), (0.20, 670), (0.23, 612), (0.27, 584), (0.45, 580))
RING: Curve = ((0.028, 0), (0.036, 1), (0.05, 0.6), (0.08, 0.8), (0.16, 1), (0.20, 0.7))
RING += ((0.25, 0.5), (0.30, 0.2), (0.36, 0.12), (0.42, 0.04), (0.448, 0))
TOP: Curve = ((0.028, 0), (0.036, 0.6), (0.05, 0.4), (0.075, 0.9), (0.17, 1), (0.20, 0.45))
TOP += ((0.23, 0.9), (0.25, 0.55), (0.28, 0.2), (0.32, 0), (0.448, 0))
NOISE: Curve = ((0.028, 0), (0.034, 1), (0.06, 0.7), (0.18, 0.8), (0.30, 0.2), (0.448, 0))
RUMBLE: Curve = ((0.028, 0), (0.034, 1), (0.06, 0.7), (0.30, 0.5), (0.42, 0.1), (0.448, 0))
KICK_GAIN, RING_GAIN, TOP_GAIN, NOISE_GAIN, RUMBLE_GAIN = 0.36, 0.055, 0.035, 0.028, 0.036
RING_DUTY = 0.125
NOISE_CLOCK, RUMBLE_CLOCK = 9600, 2000  # how often the noise can change, in Hz
SOFTEN = 6100  # Hz, above which the sound fades like a small speaker

# The hits of each sound: (seconds in, semitones up, volume).
HITS: tuple[tuple[tuple[float, int, float], ...], ...] = (
    *(((0.0, step, 1.0),) for step in range(6)),
    ((0.0, 0, 1.0), (0.100, 3, 0.95), (0.316, 5, 0.9)),
    ((0.0, 0, 1.0), (0.099, 0, 1.0), (0.321, 3, 0.95), (0.529, 4, 0.9), (0.745, 5, 0.9)),
)


def stepped(
    curve: Curve, times: Samples, levels: int | None = None, frame: float = KICK_FRAME
) -> Samples:
    """``curve`` held still between frames, and with ``levels`` rounded to that many."""
    at = np.floor(times / frame) * frame
    xs, ys = zip(*curve, strict=True)
    values = np.asarray(np.interp(at, xs, ys), dtype=np.float64)
    return np.asarray(np.round(values * levels) / levels) if levels else values


def pulse(phase: Samples, duty: float) -> Samples:
    return np.asarray(np.where(phase % 1 < duty, 1.0, -1.0) - (2 * duty - 1))


def triangle(phase: Samples) -> Samples:
    """A triangle drawn in 16 levels, like the consoles' bass voice."""
    return np.asarray(np.round((1 - 4 * np.abs(phase % 1 - 0.5)) * 7.5) / 7.5)


def shift_noise(count: int) -> Samples:
    """``count`` bits of a 15-bit feedback shift register, as -1 and 1."""
    register, bits = 1, np.empty(count)
    for k in range(count):
        feedback = (register ^ (register >> 1)) & 1
        register = (register >> 1) | (feedback << 14)
        bits[k] = 1.0 if register & 1 else -1.0
    return bits


def hit(semitones: int) -> Samples:
    """One hit, ``semitones`` above the lowest: higher and shorter together, like a tape
    played faster."""
    speed = 2 ** (semitones / 12)
    count = int(LENGTH / speed * RATE)
    fine = RATE * OVER
    times = np.arange(count * OVER) / fine * speed

    def phase(curve: Curve, octaves: int = 0, frame: float = KICK_FRAME) -> Samples:
        turned = np.cumsum(stepped(curve, times, frame=frame))
        return np.asarray(turned * speed * 2**octaves / fine)

    ring, top = phase(RING_PITCH, 0, RING_FRAME), phase(RING_PITCH, 2, RING_FRAME)

    def noise(clock: float) -> Samples:
        bits = shift_noise(int(times[-1] * clock) + 1)
        return np.asarray(bits[(times * clock).astype(int)])

    drawn = (
        KICK_GAIN * stepped(KICK, times, LEVELS) * triangle(phase(KICK_PITCH))
        + RING_GAIN * stepped(RING, times, LEVELS) * pulse(ring, RING_DUTY)
        + TOP_GAIN * stepped(TOP, times, LEVELS) * pulse(top, 0.5)
        + NOISE_GAIN * stepped(NOISE, times, LEVELS) * noise(NOISE_CLOCK)
        + RUMBLE_GAIN * stepped(RUMBLE, times, LEVELS) * noise(RUMBLE_CLOCK)
    )
    return coarser(drawn, count)


def coarser(drawn: Samples, count: int) -> Samples:
    """``drawn`` at the output rate, without what lies above it."""
    spectrum = np.fft.rfft(drawn)[: count // 2 + 1]
    pitches = np.fft.rfftfreq(count, 1 / RATE)
    return np.asarray(np.fft.irfft(spectrum / (1 + (pitches / SOFTEN) ** 4), count) / OVER)


def sound(hits: tuple[tuple[float, int, float], ...]) -> Samples:
    parts = [(round(at * RATE), hit(semitones) * volume) for at, semitones, volume in hits]
    mixed = np.zeros(max(start + len(part) for start, part in parts))
    for start, part in parts:
        mixed[start : start + len(part)] += part
    return mixed


def write(path: Path, samples: Samples) -> None:
    """``samples`` on both sides: FFmpeg would play a one-channel file 3 dB quieter."""
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((np.repeat(np.clip(samples, -1, 1), 2) * 32767).astype("<i2").tobytes())


def built_in_sounds(folder: Path) -> tuple[Path, ...]:
    """The app's own combo sounds, lowest step first, written inside ``folder`` the first
    time they are needed."""
    made = folder / f"version {VERSION}"
    files = tuple(made / f"{number}.wav" for number in range(1, len(HITS) + 1))
    if not all(file.is_file() for file in files):
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as work:
            for file, hits in zip(files, HITS, strict=True):
                write(Path(work) / file.name, sound(hits))
            shutil.copytree(work, made, dirs_exist_ok=True)
    return files
