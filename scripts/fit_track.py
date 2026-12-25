"""Find the `TrackConfig` numbers that bring the picture's track nearest the gyro's.

Recordings with a gyro log are read twice: from the log, and from the picture as if there
were no log. The numbers are judged by how far the two are apart, never by the names of
tricks, so fitting them cannot learn a pilot's answers. Usage, from a Python prompt:

    fit([(picture view, gyro track), ...])  # of one recording each, on one clock
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.typing import NDArray

from fpvedit.trickreader.cameras import View
from fpvedit.trickreader.track import Track, TrackConfig, _matrices, _orientations

FloatArray = NDArray[np.float64]
Pair = tuple[View, Track]

GRID: dict[str, list[float]] = {
    "strays_share": [0.03, 0.05, 0.07, 0.1, 0.15],
    "short_share": [0.05, 0.08, 0.12, 0.2],
    "short_unsure": [0.3, 0.6, 1.2],
    "strays": [6.0, 12.0, 20.0],
    "strays_unsure": [25.0, 50.0, 80.0],
    "upside_down": [0.0, 0.5, 1.0, 2.0],
    "upside_down_calm": [1.0, 3.0, 6.0],
    "calm_rate": [75.0, 150.0],
    "on_its_side": [0.0, 1.0, 2.0],
    "steep": [0.4, 0.5, 0.6],
    "straight_cost": [0.0, 0.5, 1.5],
    "skip_cost": [1.5, 3.0, 5.0],
    "skip_calm": [3.0, 8.0],
    "least_uncertainty": [4.0, 6.0, 9.0],
    "unlevelled": [0.0, 1.0, 3.0],
    "skip_ground": [0.5, 1.0, 2.0, 4.0],
    "blur_confidence": [0.15, 0.3],
}
BUSY = 150.0  # deg/s over a second: only turning is judged
OVER_S = 0.5  # the turning is compared over so long
WORST = 90.0  # deg: further off counts no more
UNKNOWN = 60.0  # deg: what an unknown "up" counts as


def _angles(cosines: FloatArray) -> FloatArray:
    return np.asarray(np.minimum(np.degrees(np.arccos(np.clip(cosines, -1, 1))), WORST))


def judge(pair: Pair, changes: dict[str, float]) -> tuple[float, float, float, float]:
    """While the quad turned: the mean angle between the two ups and between the two
    turnings (deg), and the share of the time up was unknown and was over 45 degrees off."""
    view, gyro = pair
    config = dataclasses.replace(TrackConfig(), **changes)  # type: ignore[arg-type]
    track = view.track(config)
    count = min(len(track), round((gyro.stop - track.start) * track.rate_hz) - 1)
    own = np.arange(0, count, max(1, round(track.rate_hz / 20)))
    when = track.start + own / track.rate_hz
    true = np.clip(((when - gyro.start) * gyro.rate_hz).astype(int), 0, len(gyro) - 1)
    second = round(gyro.rate_hz)
    speed = np.convolve(np.linalg.norm(gyro.rates, axis=1), np.ones(second) / second, "same")
    busy = speed[true] > BUSY
    own, true = own[busy], true[busy]
    off = _angles(np.sum(track.up[own] * gyro.up[true], axis=1))
    unknown = np.isnan(off)
    off[unknown] = UNKNOWN
    read, flown = (_matrices(_orientations(one.rates, one.rate_hz)) for one in (track, gyro))
    here, there = round(OVER_S * track.rate_hz), round(OVER_S * gyro.rate_hz)
    inside = (own + here < len(read)) & (true + there < len(flown))
    own, true = own[inside], true[inside]
    turned = np.einsum("nji,njk->nik", read[own], read[own + here])
    truly = np.einsum("nji,njk->nik", flown[true], flown[true + there])
    apart = _angles((np.einsum("nij,nij->n", turned, truly) - 1) / 2)
    wrong = float(np.mean(off > 45))
    return float(off.mean()), float(apart.mean()), float(unknown.mean()), wrong


_pairs: list[Pair] = []


def _start(pairs: Sequence[Pair]) -> None:
    _pairs.extend(pairs)


def _judged(job: tuple[int, dict[str, float]]) -> tuple[float, float, float, float]:
    return judge(_pairs[job[0]], job[1])


def fit(pairs: Sequence[Pair], workers: int = 6, rounds: int = 2) -> dict[str, float]:
    """The changes to `TrackConfig` found one number at a time, printed as they are found."""
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(pairs,)) as pool:

        def costs(tries: Sequence[dict[str, float]]) -> tuple[FloatArray, FloatArray]:
            jobs = [(i, changes) for changes in tries for i in range(len(pairs))]
            found = np.array(list(pool.map(_judged, jobs))).reshape(len(tries), len(pairs), 4)
            return found[:, :, :2].sum(axis=2).mean(axis=1), found

        best: dict[str, float] = {}
        first, found = costs([best])
        least = float(first[0])
        print(f"as it is: {least:.2f}  {found[0].round(2).tolist()}", flush=True)
        for _ in range(rounds):
            moved = False
            for name, values in GRID.items():
                tries = [{**best, name: value} for value in values]
                cost, found = costs(tries)
                pick = int(np.argmin(cost))
                row = "  ".join(f"{v:g}: {c:.2f}" for v, c in zip(values, cost, strict=True))
                print(f"{name:18s}{row}", flush=True)
                if cost[pick] < least - 0.02:
                    best, least, moved = tries[pick], float(cost[pick]), True
                    print(f"  -> {values[pick]:g}  {found[pick].round(2).tolist()}", flush=True)
            if not moved:
                break
    print(best)
    return best
