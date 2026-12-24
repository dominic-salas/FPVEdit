"""The tricks the reader knows, each written as the steps a pilot flies.

The steps follow the Tricktionary as a pilot described them (`docs/tricks.md`): a rubix
cube is a half flip, a full roll while inverted and the other half flip; a rodeo flip
pitches up 180, yaws 90, rolls 360, yaws 90 the same way and pitches up 180; a makita
flip is a yaw spin with the quad on its side. A step is one turn about one of the quad's
axes (or two at once, for a laser flip), with how far it turns, which way, how hard the
props push and where its axis points; a pause step is a held moment between turns.

Tricks defined by where the quad goes rather than how it turns (wall rides, taps,
skids, rewinds, gaps, dives, hucks) are not here: a turning record cannot see them. Orbits
are read apart (`circles`).

Tolerances are the loosest a trick allows; the reader tightens them for tricks worth more
points (`decode.strictness`), so an elaborate trick needs every step to fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

INF = math.inf


@dataclass(frozen=True)
class Step:
    """One step of a trick.

    ``axis``: "pitch", "roll", "yaw", two at once ("pitch+roll", "pitch+yaw",
    "roll+yaw"), "lens" (about the way the camera faces, whatever its tilt), "spin" (about
    the world's vertical, whichever sticks flew it; needs gravity), or "pause"
    (no turn: a held moment, its length in ``seconds``).
    ``sign``: "back"/"front" for a pitch; "same N"/"opposite N" to match the direction
    of step N (from 1) about the same axis; "alt" the opposite of the step before.
    ``push``: "low" (snapped round, or with the throttle cut: a flip) or "high" (pushed
    round steadily: a loop); when
    the push is unknown, a "high" step counts as punched if it took at least ``slow`` s.
    ``where``: "vertical" (the turn's axis near vertical: a flat spin), "level" (axis near
    level: a loop in a vertical plane), "side" (that, with the quad on its side),
    "nose-up"/"nose-down" (the
    camera well above/below the horizon), "nose-level" (neither), "not nose-up",
    "rolled" (it went upside down and did not spin about the vertical), "inverted" (flown
    upside down); for a pause, "inverted" or "upright". Needs gravity unless ``soft`` (then an
    unknown attitude passes).
    """

    axis: str
    degrees: float = 0.0
    tol: float = 70.0
    sign: str = "any"
    push: str = "any"
    slow: float = INF
    where: str = "any"
    soft: bool = False
    seconds: tuple[float, float] = (0.0, INF)
    more: bool = False  # any angle past ``degrees`` fits too (several turns of a spin)
    min_rate: float = 0.0  # deg/s over the step: slower turning is cruising, not a trick
    max_rate: float = INF  # deg/s at its fastest
    min_peak: float = 0.0  # deg/s: its fastest is at least this
    # A half turn that took the quad over is judged by where it went more than by its
    # degrees: it went over if the cosine of its tilt changed sign and by this much, and
    # then its degrees may be off by ``stray``.
    over_by: float = 1.3
    stray: float = 90.0


@dataclass(frozen=True)
class TrickDef:
    name: str
    steps: tuple[Step, ...]
    clean: bool = True  # starts and ends about upright (when gravity is known)
    gap_s: float = 0.4  # longest gap between turns inside the trick, pauses aside
    drops: bool = False  # ends lower than it started (when the height is known)


def _rocking(
    name: str, middle: Step, low: int, high: int, edge: Step | None = None, gap_s: float = 0.4
) -> list[TrickDef]:
    """A trick that rocks back and forth: ``middle`` turns, each the other way from the
    last, ``low`` to ``high`` of them; with ``edge``, a smaller turn out of level first
    and back to level last (a rock from level only goes half as far)."""
    out = []
    for count in range(low, high + 1):
        steps = [replace(middle, sign="alt")] * count
        if edge is not None:
            steps = [edge, *steps, replace(edge, sign="alt")]
        steps[0] = replace(steps[0], sign="any")
        out.append(TrickDef(name, tuple(steps), gap_s=gap_s))
    return out


PAUSE_INVERTED = Step("pause", where="inverted", seconds=(0.25, 2.5))

TRICKS: tuple[TrickDef, ...] = (
    # Single turns.
    TrickDef(
        "back flip",
        (Step("pitch", 360, 75, sign="back", push="low", min_rate=100, seconds=(0.0, 2.6)),),
    ),
    TrickDef(
        "front flip",
        (Step("pitch", 360, 75, sign="front", push="low", min_rate=100, seconds=(0.0, 2.6)),),
    ),
    TrickDef("double back flip", (Step("pitch", 720, 90, sign="back", push="low", min_rate=150),)),
    TrickDef(
        "double front flip", (Step("pitch", 720, 90, sign="front", push="low", min_rate=150),)
    ),
    TrickDef(
        "roll",
        (
            Step(
                "roll",
                360,
                75,
                push="low",
                min_rate=100,
                seconds=(0.0, 2.6),
                where="nose-level",
                soft=True,
            ),
        ),
    ),
    TrickDef(
        "double roll",
        (Step("roll", 720, 90, push="low", min_rate=150, where="nose-level", soft=True),),
    ),
    TrickDef(
        "barrel roll",
        (
            Step(
                "roll", 360, 75, push="high", slow=1.2, min_rate=200, where="nose-level", soft=True
            ),
        ),
    ),
    TrickDef(
        "corkscrew",
        (
            Step(
                "roll",
                720,
                90,
                push="high",
                slow=1.2,
                more=True,
                min_rate=200,
                where="nose-level",
                soft=True,
            ),
        ),
    ),
    # Seen to go right over and round, they may be as lazy as they like.
    TrickDef(
        "barrel roll", (Step("roll", 360, 75, push="high", slow=2.2, min_rate=100, where="rolled"),)
    ),
    TrickDef(
        "corkscrew",
        (Step("roll", 720, 90, push="high", slow=2.2, more=True, min_rate=100, where="rolled"),),
    ),
    # Three turns or more without a stop are a corkscrew however fast.
    TrickDef("corkscrew", (Step("roll", 1080, 90, more=True, min_rate=220),)),
    TrickDef("yaw spin", (Step("yaw", 360, 80, where="vertical", min_rate=150, more=True),)),
    # Without gravity, slow yaw may be an orbit or a carve: only a quick one is a spin.
    TrickDef(
        "yaw spin",
        (Step("yaw", 360, 80, where="vertical", soft=True, min_rate=250, more=True),),
    ),
    # Looking down at the ground, a spin is mostly roll stick. It never takes the quad over.
    # A steady slow one is a tornado dive; one looking up is a trippy spin.
    TrickDef("yaw spin", (Step("spin", 360, 80, where="not nose-up", min_rate=165, min_peak=360),)),
    # A roll with yaw in it, the camera's horizon going right round.
    TrickDef(
        "roll",
        (Step("lens", 360, 75, where="rolled", push="low", min_rate=150, seconds=(0.0, 2.6)),),
    ),
    # Two axes at once.
    TrickDef("laser flip", (Step("pitch+roll", 360, 75, min_rate=250),)),
    TrickDef("inverted yaw spin", (Step("pitch+yaw", 360, 75, sign="back", min_rate=250),)),
    # Where the quad faces.
    TrickDef("makita flip", (Step("yaw", 360, 80, where="side", min_rate=150),), clean=False),
    TrickDef(
        "trippy spin",
        (Step("lens", 360, 90, more=True, where="nose-up", seconds=(1.3, INF), max_rate=550),),
        clean=False,
    ),
    TrickDef(
        "tornado dive",
        (Step("lens", 360, 90, more=True, where="nose-down", seconds=(1.2, INF), max_rate=550),),
        clean=False,
    ),
    # Loops: a full pitch with the props pushing.
    TrickDef(
        "power loop",
        (Step("pitch", 360, 80, sign="back", push="high", slow=1.1, where="level", soft=True),),
    ),
    TrickDef(
        "Matty flip",
        (Step("pitch", 360, 80, sign="front", push="high", slow=1.1, where="level", soft=True),),
    ),
    TrickDef(
        "double flip Matty",
        (
            Step("pitch", 360, 70, sign="front", push="low"),
            Step("pitch", 360, 80, sign="front", push="high", slow=0.9),
        ),
    ),
    TrickDef(
        "roll Matty flip",
        (Step("roll", 360, 70), Step("pitch", 360, 80, sign="front", push="high", slow=0.9)),
    ),
    TrickDef(
        "moonwalk",
        (
            Step("pitch", 180, 50, sign="back"),
            replace(PAUSE_INVERTED, seconds=(0.4, 3.0)),
            Step("pitch", 180, 50, sign="same 1", push="high", slow=0.5),
        ),
    ),
    # Steps in order.
    TrickDef(
        "look back",
        (
            Step("pitch", 180, 50, sign="front"),
            PAUSE_INVERTED,
            Step("pitch", 180, 50, sign="same 1"),
        ),
    ),
    TrickDef(
        "Rubix cube",
        (Step("pitch", 180, 50), Step("roll", 360, 70), Step("pitch", 180, 50, sign="same 1")),
    ),
    TrickDef(
        "sick flip",
        (
            Step("pitch", 180, 50),
            Step("roll", 180, 50),
            Step("pause", seconds=(0.15, 2.0)),
            Step("roll", 180, 50, sign="same 2"),
            Step("pitch", 180, 50, sign="same 1"),
        ),
    ),
    TrickDef(
        "inverted yaw spin",
        (
            Step("pitch", 180, 50),
            Step("yaw", 360, 80, more=True),
            Step("pitch", 180, 50),
        ),
    ),
    TrickDef(  # rolled out of instead of pitched
        "inverted yaw spin",
        (
            Step("pitch", 180, 55),
            Step("yaw", 360, 80, more=True),
            Step("roll", 180, 55),
        ),
    ),
    # Seen to be upside down through the spin, however it got there and out of it.
    TrickDef("inverted yaw spin", (Step("yaw", 360, 80, where="inverted", min_rate=150),), False),
    TrickDef(
        "inverted yaw spin",
        (
            Step("pitch", 180, 55, over_by=0.8, stray=100.0),
            Step("yaw", 360, 80, more=True, where="inverted"),
        ),
        clean=False,
    ),
    TrickDef(
        "wacky roll",
        (
            Step("pitch", 90, 45, sign="back"),
            Step("roll", 360, 70),
            Step("pitch", 90, 45, sign="opposite 1"),
        ),
    ),
    TrickDef(
        "hurricane flip",
        (Step("roll", 360, 70), Step("roll+yaw", 510, 110, sign="same 1")),
    ),
    TrickDef(
        "rodeo flip",
        (
            Step("pitch", 180, 55, sign="back"),
            Step("yaw", 90, 45),
            Step("roll", 360, 75),
            Step("yaw", 90, 45, sign="same 2"),
            Step("pitch", 180, 55, sign="same 1"),
        ),
    ),
    TrickDef(
        "split-S",
        # Flown loosely, the half roll may stop on its side and the pull start there, and a
        # quad already nose down needs only a short pull. Losing height settles it.
        (
            Step("roll", 180, 50, over_by=0.8),
            Step("pitch", 180, 55, sign="back", over_by=0.8, stray=130.0),
        ),
        drops=True,
    ),
    TrickDef(
        "split-S reverse",
        (Step("roll", 180, 50), Step("pitch", 180, 55, sign="front")),
    ),
    TrickDef(
        "Immelmann",
        (Step("pitch", 180, 55, sign="back", push="high", slow=0.5), Step("roll", 180, 50)),
    ),
    TrickDef(
        "juicy flick",
        (Step("pitch", 180, 55), Step("roll", 180, 50), Step("yaw", 180, 55)),
    ),
    TrickDef(
        "juicy flick",
        (Step("pitch", 180, 55), Step("roll", 180, 50), Step("spin", 180, 90)),
    ),
    TrickDef(
        "Vanny roll",
        (Step("yaw", 180, 70), Step("lens", 360, 75, more=True, where="nose-level", soft=True)),
    ),
    TrickDef(
        "knife edge front flip",
        (Step("roll", 90, 35), Step("pitch", 360, 70, sign="front")),
        clean=False,
    ),
    TrickDef(
        "knife edge back flip",
        (Step("roll", 90, 35), Step("pitch", 360, 70, sign="back")),
        clean=False,
    ),
    # Rocking back and forth.
    *_rocking("tic-toc", Step("roll", 110, 50), 1, 6, edge=Step("roll", 60, 35), gap_s=1.5),
    *_rocking("tic-toc", Step("roll", 110, 50, min_rate=130), 4, 8, gap_s=1.5),  # already rocking
    *_rocking("flippy-floppy", Step("roll", 180, 50, min_rate=230), 2, 6, gap_s=0.6),
)


def by_name() -> dict[str, list[TrickDef]]:
    """Every trick's definitions (some tricks have more than one way to fly them)."""
    out: dict[str, list[TrickDef]] = {}
    for trick in TRICKS:
        out.setdefault(trick.name, []).append(trick)
    return out
