"""Turns measured on a pilot's flights, with the names that pilot gave them.

Each block is one named moment: the name wanted, then its turns as the reader measured them:
start (s from the name's time), length, pitch/yaw/roll (deg), up (cosine of the tilt from
level) at the start, middle and end, the least up, the axis' and the camera's elevation, the
peak rate and how far it went about the world's vertical.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from fpvedit.trickreader import decode
from fpvedit.trickreader.strokes import Stroke
from fpvedit.trickreader.track import Track

FLOWN = """
picture|yaw spin|2026-11-30 1:57.55, camera down at the street, never past its side
+0.07 1.72s 77/61/328 up .3>.2>.6 low .0 el 81 look -39 pk 333 sp -340
picture|yaw spin|2026-12-01 2:17.89
-0.04 1.60s 78/-176/-284 up .8>.4>.9 low -.2 el 49 look -32 pk 368 sp 268
picture|yaw spin|2026-11-30 2:04.39, up not known for its first half
-1.05 1.58s -50/138/294 up nan>nan>.9 low nan el nan look nan pk 338 sp nan
+0.53 0.92s 27/135/186 up .9>.7>.8 low .3 el 73 look -30 pk 382 sp -215
gyro|yaw spin|2026-12-08 2:23, "probably mostly roll stick"
-1.41 1.90s 91/-63/-391 up .8>.5>.6 low -.6 el 57 look -36 pk 373 sp 339
gyro|yaw spin|2026-12-08 1:32
-1.20 0.33s -61/-2/-9 up .9>.7>.5 low .5 el 35 look -10 pk 272 sp 37
-0.87 0.61s -22/41/-395 up .5>.3>.6 low -.8 el 46 look -40 pk 881 sp 295
gyro|yaw spin|2026-12-02 3:14.91, in three parts
-0.51 1.19s -24/-217/-77 up .7>.7>1.0 low .7 el 62 look -7 pk 362 sp 213
+0.68 0.36s -35/-70/-59 up 1.0>.9>.4 low .4 el 45 look 9 pk 343 sp 71
+1.04 0.51s 15/-29/-60 up .4>.2>.3 low .2 el 77 look -45 pk 221 sp 65
gyro|back flip|2026-12-08 2:12, eased in and out
-1.68 2.24s 293/-2/5 up .8>.1>.8 low -.8 el 28 look -43 pk 551 sp -135
picture|back flip|2026-12-02 0:23.97, after three quarters of a spin
-0.05 0.42s -16/-125/-50 up .9>.9>.9 low .9 el 81 look -14 pk 436 sp 134
+0.37 0.35s -2/-135/-32 up .9>1.0>1.0 low .9 el 79 look 10 pk 550 sp 138
+1.36 0.25s 68/1/0 up .5>.3>-.6 low -.6 el 15 look 71 pk 759 sp 19
+1.61 0.27s 138/-8/8 up -.6>-.6>-.1 low -.9 el 17 look -10 pk 869 sp 37
+1.87 0.43s 98/-11/-6 up -.1>.4>.9 low -.1 el 17 look -48 pk 715 sp 25
picture|power loop|2026-11-30 1:47.17
-0.40 0.53s 64/-2/3 up .5>.8>1.0 low .5 el 3 look -10 pk 258 sp 2
+0.14 1.69s 328/6/5 up 1.0>-.3>.6 low -1.0 el 8 look -24 pk 279 sp 41
picture|tornado dive|2026-11-30 1:20.53
-0.25 1.37s -4/-117/-297 up .9>.5>.7 low -.3 el 50 look -30 pk 360 sp 266
picture|tornado dive|2026-11-30 2:26.03
-0.22 1.79s -12/-143/-421 up .8>.5>.7 low -.3 el 60 look -38 pk 299 sp 401
picture|tornado dive|2026-12-01 3:23.22, tilted into
-0.75 0.60s 10/39/103 up .8>.8>.4 low .4 el 56 look -21 pk 458 sp -95
-0.15 1.90s 77/117/344 up .3>.4>.7 low -.2 el 64 look -46 pk 300 sp -358
gyro|tornado dive|2026-12-08 2:50
+0.45 1.74s 55/13/306 up .5>.1>-.2 low -.4 el 64 look -48 pk 276 sp -289
picture|corkscrew|2026-11-29 1:00.37
-0.26 0.73s -30/85/-332 up 1.0>.6>.6 low -1.0 el 15 look -19 pk 1169 sp 156
+0.47 1.33s 10/119/-385 up .6>.1>.5 low -.9 el 44 look -40 pk 621 sp 290
picture|corkscrew|2026-12-03 2:47.91
-1.15 1.60s 20/-18/-229 up .7>.9>-1.0 low -1.0 el 10 look 6 pk 842 sp 11
+0.45 1.24s 3/8/-202 up -1.0>.5>.9 low -1.0 el 11 look -6 pk 314 sp 30
cut|yaw spin, juicy flick|2026-12-02 2:59.26 and 3:01.31
-2.27 2.13s -20/-259/-369 up .5>.6>.7 low .4 el 78 look -22 pk 410 sp 439
-0.14 1.37s 132/7/275 up .7>-.1>.5 low -.9 el 25 look -33 pk 704 sp -82
+1.22 0.63s 10/8/76 up .5>.7>.6 low .5 el 42 look -12 pk 190 sp -46
picture|roll|2026-11-30 1:34.86
-0.20 1.22s -5/104/373 up 1.0>.8>.9 low -.8 el 28 look -6 pk 922 sp -179
cut|roll, roll|2026-12-03 1:42.09 and 1:43.37, named one by one
+0.11 1.09s -1/-103/297 up .6>.7>1.0 low -.9 el 11 look 12 pk 865 sp 79
+1.19 0.74s 4/-24/343 up 1.0>.8>1.0 low -1.0 el 6 look 10 pk 888 sp -33
gyro|roll, roll|2026-12-03 1:42.09, the half turn after them
+0.11 1.09s -1/-103/297 up .6>.7>1.0 low -.9 el 11 look 12 pk 865 sp 79
+1.19 0.74s 4/-24/343 up 1.0>.8>1.0 low -1.0 el 6 look 10 pk 888 sp -33
+2.08 0.95s 0/20/143 up 1.0>.5>.4 low .2 el 11 look 5 pk 400 sp 20
picture|back flip|2026-12-08 2:19, a half roll and a pull that goes on into a back flip
-1.03 0.94s 0/0/143 up 1.0>.2>-.7 low -.7 el 5 look 0 pk 350 sp 0
-0.09 0.83s 46/10/33 up -.7>-.7>-.3 low -.7 el 20 look 0 pk 150 sp 0
+0.74 0.78s 80/0/0 up -.3>.3>1.0 low -.3 el 5 look 0 pk 250 sp 0
+1.52 0.90s 365/-3/19 up 1.0>.0>1.0 low -1.0 el 5 look 0 pk 857 sp 0
picture|split-S|2026-11-30 1:40.12
+0.08 0.90s 23/-36/-213 up .8>-.1>-.1 low -.3 el 62 look -55 pk 423 sp 187
+0.98 0.75s 91/1/10 up -.1>.6>1.0 low -.1 el 2 look -11 pk 155 sp 8
picture|split-S|2026-11-30 2:16.02
-0.13 0.93s 16/45/-203 up .8>-.2>-.9 low -.9 el 32 look -25 pk 290 sp 112
+0.80 0.77s 87/17/-66 up -.8>.5>.7 low -.8 el 21 look -32 pk 363 sp 36
picture|split-S reverse|2026-11-30 1:04.91
+0.00 0.57s -6/46/-178 up 1.0>-.5>-.9 low -.9 el 9 look 8 pk 528 sp -12
+0.57 0.45s -119/-11/-67 up -.9>-.3>.9 low -.9 el 3 look 35 pk 540 sp 13
picture|split-S reverse|2026-11-30 1:36.55
-0.10 0.60s 24/15/-214 up .6>.7>-1.0 low -1.0 el 29 look -10 pk 765 sp 100
+0.50 0.92s -188/3/-105 up -1.0>-.2>1.0 low -1.0 el 4 look 34 pk 277 sp 24
+1.41 0.40s -64/-8/-51 up 1.0>.8>.3 low .3 el 16 look -6 pk 241 sp 24
+1.81 0.92s 7/-33/-138 up .2>-.1>.5 low -.4 el 56 look -56 pk 256 sp 104
gyro|split-S reverse|2026-12-03 1:29.12, forwards first
-0.07 0.38s -155/1/-19 up .9>.2>-.9 low -.9 el 15 look -39 pk 744 sp 46
+0.31 0.75s -49/6/-168 up -.9>.3>.9 low -.9 el 13 look 8 pk 364 sp 38
+1.06 0.68s -245/5/-20 up .9>-.1>-.2 low -1.0 el 10 look -4 pk 800 sp -44
picture|moonwalk, tornado dive|2026-12-03 1:39.19 and 1:40.19
-0.58 1.13s 279/5/-4 up .8>.8>-.7 low -1.0 el 6 look -2 pk 1029 sp 57
+0.55 0.50s -58/0/0 up -.7>-1.0>-1.0 low -1.0 el 2 look -31 pk 319 sp -5
+1.05 0.39s -71/-206/57 up -1.0>-.4>-.4 low -1.0 el 43 look -19 pk 927 sp -157
+1.44 0.24s -4/-34/71 up -.4>-.5>-.4 low -.5 el 87 look -77 pk 506 sp -78
+1.69 0.57s 31/-13/199 up -.4>-.1>.4 low -.4 el 65 look -71 pk 633 sp -192
gyro|corkscrew|2026-12-03 2:47.91, the same by the gyro
-0.88 1.31s 5/20/-208 up .7>.8>-1.0 low -1.0 el 8 look 3 pk 883 sp 40
+0.43 1.35s 5/30/-209 up -1.0>.5>.9 low -1.0 el 14 look -6 pk 315 sp 65
gyro|Vanny roll|2026-12-03 3:33.72, half a front flip into rolls flown backwards
-0.22 0.47s -109/0/-15 up .8>.7>-.6 low -.6 el 32 look -20 pk 474 sp 63
+0.24 0.52s -28/31/-147 up -.6>.2>.5 low -.6 el 51 look -40 pk 372 sp 117
+0.77 1.03s 5/87/-302 up .5>-.2>.6 low -1.0 el 29 look -35 pk 416 sp 167
+1.80 0.16s 3/0/-42 up .6>.8>1.0 low .6 el 14 look 10 pk 1414 sp 7
+1.96 0.09s 45/0/-35 up 1.0>.9>.7 low .7 el 3 look 46 pk 1732 sp -1
gyro|back flip|2026-12-03 3:39.50, leaning into the turn after it
+0.39 0.83s 273/0/50 up .8>-.3>.1 low -.8 el 29 look -56 pk 859 sp -146
+1.22 1.68s 68/0/261 up .2>.1>.4 low -.3 el 79 look -59 pk 374 sp -261
picture||2026-11-30 1:47.14, 293 degrees at the ground
-1.32 0.90s 73/4/151 up -.2>-.2>.4 low -.5 el 57 look -54 pk 258 sp -133
-0.42 1.62s 63/-29/-285 up .5>.1>-.1 low -.3 el 71 look -42 pk 365 sp 288
+1.77 2.97s 75/-78/-295 up .1>.3>.6 low .1 el 78 look -35 pk 344 sp 311
picture||2026-11-30 2:05.91, slower than any spin or dive
-0.94 2.20s 84/7/-307 up .8>.3>.5 low -.5 el 62 look -35 pk 243 sp 275
picture||2026-11-30 2:20.37
-1.40 1.25s 35/35/132 up .5>.5>.2 low .1 el 71 look -27 pk 154 sp -136
-0.15 1.60s -14/36/-278 up .2>.0>.2 low -.3 el 81 look -62 pk 439 sp 277
picture||2026-12-01 2:20.06
-0.50 0.95s 149/-227/-35 up .9>1.0>1.0 low .6 el 62 look 0 pk 1225 sp 236
picture||2026-11-30 0:51.99
-0.15 1.47s 60/109/232 up .7>.5>.6 low .1 el 79 look -24 pk 373 sp -265
+1.31 1.62s 14/83/112 up .6>.5>.6 low .4 el 81 look -20 pk 184 sp -135
picture|yaw spin|2026-11-30 1:57.55, slow, seen by both cameras
-1.05 2.92s 0/80/400 up .7>.4>.5 low -.02 el 72 look -26 pk 368 sp -392
picture|back flip|2026-12-02 0:38.39, after a turn that does not come all the way round
-0.22 0.85s 0/-275/0 up nan>nan>1 low nan el nan look nan pk 630 sp nan
+0.63 0.13s 45/-24/-14 up 1>.9>.5 low .5 el 20 look 10 pk 500 sp 0
+0.77 0.53s 266/0/0 up .5>.4>.9 low -.9 el 9 look 0 pk 1025 sp 0
picture||2026-11-30 2:12.32, a dive after a half roll, still nose down after it
-0.52 0.70s -64/-35/-60 up 1.0>1.0>.4 low .4 el 30 look 23 pk 347 sp 57
+0.18 0.53s -4/23/-145 up .4>-.5>-.6 low -.6 el 58 look -72 pk 466 sp 129
+0.71 1.00s 72/16/-16 up -.6>.0>.5 low -.6 el 17 look -50 pk 99 sp 21
+1.71 2.50s 58/84/93 up .5>.8>.8 low .5 el 57 look 11 pk 103 sp -113
picture|corkscrew|2026-11-29 1:00.37 again, measured better: past a whole roll and right over
+0.11 1.74s -31/91/-510 up .1>.0>.6 low -.7 el 45 look -53 pk 639 sp 400
picture|juicy flick|2026-12-01 2:06.66, the half roll and the half yaw in one
-0.97 0.95s -168/-14/25 up .8>-.6>-.8 low -1.0 el 10 look -24 pk 639 sp 0
-0.02 0.87s 7/-111/149 up -.8>.0>.9 low -.8 el 30 look 5 pk 401 sp 0
picture|back flip, tornado dive|2026-11-30 1:20.53, nearly straight down
-1.27 0.93s 290/26/10 up 1.0>-.2>.5 low -1.0 el 5 look -50 pk 1094 sp 0
-0.15 1.20s 6/7/-257 up .5>.1>.3 low -.4 el 60 look -54 pk 272 sp 200
picture||2026-12-02 0:16.42, no trick: as much yaw as roll, the same way
+0.25 0.45s -10/197/203 up .8>.6>1.0 low .3 el 40 look -10 pk 1367 sp -190
+0.70 0.33s -1/25/100 up 1.0>.5>-.1 low -.1 el 10 look 15 pk 538 sp 0
+1.03 0.25s 1/11/91 up -.1>-.6>-1.0 low -1.0 el 10 look -17 pk 603 sp 0
+1.28 0.65s 80/-7/110 up -1.0>.0>.8 low -1.0 el 10 look 2 pk 654 sp 0
picture||2026-12-03 0:57.31, a turn and a lean into a dive
+0.01 0.59s 28/140/88 up .8>.7>.7 low .7 el 78 look -26 pk 681 sp -163
+0.89 0.78s 7/1/91 up .1>-.1>-.1 low -.2 el 76 look -80 pk 244 sp -86
+2.21 0.84s 58/8/-34 up .4>.8>.9 low .4 el 13 look -25 pk 138 sp 20
"""

# How hard the props pushed (g), where the gyro's log says; "cut": with the throttle down.
PUSH = {"gyro": 1.5, "cut": 0.8, "picture": math.nan}
TURN = re.compile(
    r"([+-][\d.]+) ([\d.]+)s (\S+)/(\S+)/(\S+) up (\S+)>(\S+)>(\S+) low (\S+)"
    r" el (\S+) look (\S+) pk (\S+) sp (\S+)"
)


def _turn(line: str, push: float) -> Stroke:
    found = TURN.fullmatch(line)
    assert found is not None, line
    start, seconds, pitch, yaw, roll, up, mid, end, low, elevation, look, peak, spin = (
        float(value) for value in found.groups()
    )
    vector = np.array([pitch, yaw, roll])
    size = float(np.linalg.norm(vector))
    axis = vector / size
    return Stroke(
        start=start,
        end=start + seconds,
        axis=(float(axis[0]), float(axis[1]), float(axis[2])),
        degrees=size,
        rate=size / seconds,
        peak=peak,
        push=push,
        up_start=up,
        up_end=end,
        up_mid=mid,
        side=0.0,
        nose=look,
        look=look,
        axis_elevation=elevation,
        sure=0.8,
        spin=spin,
        up_low=low,
    )


def _moments() -> list[tuple[str, str, str, list[str]]]:
    found: list[tuple[str, str, str, list[str]]] = []
    for line in FLOWN.strip().splitlines():
        if "|" in line:
            source, names, about = line.split("|")
            found.append((source, names, about, []))
        else:
            found[-1][3].append(line)
    return found


@pytest.mark.parametrize(
    ("source", "names", "about", "lines"), _moments(), ids=[m[2] for m in _moments()]
)
def test_a_flown_moment_gets_the_pilots_name(
    source: str, names: str, about: str, lines: list[str]
) -> None:
    turns = [_turn(line, PUSH[source]) for line in lines]
    nothing = np.full((1, 3), np.nan)
    track = Track(
        60.0,
        -9.0,
        nothing,
        nothing,
        nothing[:, 0],
        np.ones(1),
        "picture" if source == "picture" else "gyro",
    )
    read = decode(turns, track)
    assert ", ".join(trick.name for trick in read.tricks) == names, [t.steps for t in read.tricks]
