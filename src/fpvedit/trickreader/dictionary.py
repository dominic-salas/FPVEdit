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
STEADY = 365.0  # deg/s: a spin at the ground that peaks under this is a tornado dive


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
    round steadily: a loop); when the push is unknown, a "high" step counts as punched if
    it took at least ``slow`` s.
    ``where`` (needs gravity, unless ``soft``: then an unknown attitude passes):
    - of the turn: "vertical" (its axis near vertical: a flat spin), "level" (its axis near
      level: a loop in a vertical plane), "looped" (that, right over the top), "side" (that,
      with the quad on its side), "rolled" (it went upside down and did not spin about the
      vertical), "upright" (never tipped past its side), "hardly tipped" (nor near it),
      "inverted" (flown upside down);
    - "unseen": which way was up is not known;
    - of the camera: "nose-up"/"nose-down" (well above/below the horizon), "nose-level"
      (neither), "not nose-up", "straight down", "steep" (nearly that);
    - of a pause: "inverted" or "upright".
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
    exact: bool = False  # ``tol`` holds as it is, however easy the trick or poor the picture
    min_rate: float = 0.0  # deg/s over the step: slower turning is cruising, not a trick
    max_mean: float = INF  # deg/s over the step
    max_rate: float = INF  # deg/s at its fastest
    min_peak: float = 0.0  # deg/s: its fastest is at least this
    # A half turn that took the quad over is judged by where it went more than by its
    # degrees: it went over if the cosine of its tilt changed sign and by this much, and
    # then its degrees may be off by ``stray``.
    over_by: float = 1.3
    stray: float = 90.0
    pause_s: float = INF  # its parts pause no longer than this between them


@dataclass(frozen=True)
class TrickDef:
    name: str
    steps: tuple[Step, ...]
    clean: bool = True  # starts and ends about upright (when gravity is known)
    gap_s: float = 0.4  # longest gap between turns inside the trick, pauses aside
    drops: bool = False  # ends lower than it started (when the height is known)
    height_known: bool = False  # ... and it must be
    # ... by the altitude on screen: a gyro log's own guess at it errs with the nose down.
    height_read: bool = False
    # Which way the quad flies out: "same" as it came, or "back" (when up is known). It
    # tells a roll from a half roll and a pull, however the turns between were read. "any" is
    # neither; left empty, the trick's name says (see TRICKS).
    heading: str = ""
    level_start: bool = False  # starts about level, not out of a steep carve
    level_end: bool = False  # ends about level, not in a dive
    alone: bool = False  # no other turn runs into it or straight out of it
    max_s: float = INF
    backwards: bool = False  # flown tail first: what the camera sees draws away
    # It flies out of its last turn: no other turn the same way runs straight on from it.
    flies_out: bool = False
    pitches: float = 0.0  # all its turns together pitch it at least this far (deg)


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


FLICK_S = 4.0  # a flick with a lazy turn seconds after it is no longer one
PAUSE_INVERTED = Step("pause", where="inverted", seconds=(0.25, 2.5))

_WRITTEN: tuple[TrickDef, ...] = (
    # Single turns.
    TrickDef(
        "back flip",
        (Step("pitch", 360, 75, sign="back", push="low", min_rate=100, seconds=(0.0, 2.6)),),
    ),
    TrickDef(
        "front flip",
        (Step("pitch", 360, 75, sign="front", push="low", min_rate=100, seconds=(0.0, 2.6)),),
    ),
    TrickDef(
        "double back flip",
        (Step("pitch", 720, 120, exact=True, sign="back", push="low", min_rate=150),),
    ),
    TrickDef(
        "double front flip",
        (Step("pitch", 720, 120, exact=True, sign="front", push="low", min_rate=150),),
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
        (
            Step(
                "roll",
                720,
                120,
                exact=True,
                push="low",
                min_rate=150,
                where="nose-level",
                soft=True,
            ),
        ),
    ),
    TrickDef(
        "barrel roll",
        (
            Step(
                "roll",
                360,
                55,
                push="high",
                slow=2.0,
                min_rate=200,
                where="nose-level",
                soft=True,
                exact=True,
            ),
        ),
    ),
    # Seen to go right over and round, it may be as lazy as it likes.
    TrickDef(
        "barrel roll",
        (Step("roll", 360, 55, push="high", slow=2.0, min_rate=100, where="rolled", exact=True),),
    ),
    # A corkscrew is anything past one barrel roll, however it was come into. A pilot's on
    # 2026-11-29 and 2026-12-03 turned 750 degrees and 417.
    TrickDef(
        "corkscrew",
        (
            Step(
                "roll",
                600,
                190,
                push="high",
                slow=1.2,
                more=True,
                exact=True,
                min_rate=200,
                where="rolled",
                soft=True,
            ),
        ),
        clean=False,
    ),
    TrickDef(
        "corkscrew",
        (
            Step(
                "roll",
                600,
                190,
                push="high",
                slow=1.2,
                more=True,
                exact=True,
                min_rate=100,
                where="rolled",
            ),
        ),
        clean=False,
    ),
    # Drawn out this long, it is one without a push too, as a pilot's on 2026-12-03 was.
    TrickDef(
        "corkscrew",
        (
            Step(
                "roll",
                600,
                190,
                more=True,
                exact=True,
                min_rate=100,
                where="rolled",
                seconds=(2.2, INF),
            ),
        ),
        clean=False,
    ),
    # Three turns or more without a stop are a corkscrew however fast.
    TrickDef(
        "corkscrew",
        (Step("roll", 1080, 90, more=True, min_rate=220, where="rolled", soft=True),),
    ),
    # A spin has to come about all the way round: a pilot called turns of 240-293 degrees
    # no trick, or named what came after them, and spins of 300 and more yaw spins.
    TrickDef(
        "yaw spin",
        (Step("yaw", 360, 65, where="vertical", min_rate=150, more=True, exact=True),),
    ),
    # Without gravity, slow yaw may be an orbit or a carve: only a quick one is a spin.
    TrickDef(
        "yaw spin",
        (Step("yaw", 360, 65, where="unseen", min_rate=250, more=True, exact=True),),
    ),
    # Looking down at the ground, a spin is mostly roll stick. A steady slow one is a tornado
    # dive (a pilot's six peaked at 276-360 deg/s) unless it never tipped past its side;
    # one looking up is a trippy spin.
    TrickDef(
        "yaw spin",
        (
            Step(
                "spin",
                360,
                60,
                where="not nose-up",
                min_rate=165,
                min_peak=STEADY,
                more=True,
                exact=True,
            ),
        ),
    ),
    TrickDef(
        "yaw spin", (Step("spin", 360, 60, where="upright", min_rate=135, more=True, exact=True),)
    ),
    TrickDef(  # ... as lazy as this only if it hardly tipped
        "yaw spin",
        (Step("spin", 360, 60, where="hardly tipped", min_rate=105, more=True, exact=True),),
    ),
    # A roll with yaw in it, the camera's horizon going right round.
    TrickDef(
        "roll",
        (Step("lens", 360, 75, where="rolled", push="low", min_rate=140, seconds=(0.0, 2.6)),),
    ),
    # Two axes at once.
    TrickDef("laser flip", (Step("pitch+roll", 360, 75, min_rate=300),)),
    # Lazily, over something: pitch, half roll and half yaw run together. Two of a pilot's
    # read 305 degrees in 1.4 s and 261 in 1.6.
    TrickDef(
        "juicy flick",
        (Step("pitch+roll", 290, 60, sign="back", min_rate=140, max_mean=300),),
    ),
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
        (
            Step(
                "lens",
                360,
                60,
                more=True,
                exact=True,
                where="nose-down",
                seconds=(1.2, 3.0),
                min_rate=165,
                max_rate=STEADY,
            ),
        ),
        clean=False,
        drops=True,
        height_read=True,
    ),
    # Going on for longer, it is an orbit unless it is seen to lose height or spins fast.
    TrickDef(
        "tornado dive",
        (Step("lens", 360, 90, more=True, where="nose-down", seconds=(3.0, INF), max_rate=550),),
        clean=False,
        drops=True,
        height_known=True,
    ),
    TrickDef(
        "tornado dive",
        (Step("lens", 720, 120, exact=True, more=True, where="nose-down", min_rate=250),),
        clean=False,
        drops=True,
        height_read=True,
    ),
    TrickDef(  # diving at the ground, it may spin as fast as it likes
        "tornado dive",
        (Step("lens", 360, 130, where="straight down", min_rate=150),),
        clean=False,
    ),
    TrickDef(  # ... and slower with the nose nearly there, though it stops a little short
        "tornado dive",
        (
            Step(
                "lens",
                300,
                50,
                exact=True,
                where="steep",
                seconds=(1.0, 3.0),
                min_rate=165,
                max_rate=STEADY,
            ),
        ),
        clean=False,
        drops=True,
        height_read=True,
    ),
    # Loops: a full pitch with the props pushing.
    TrickDef(
        "power loop",
        (Step("pitch", 360, 80, sign="back", push="high", slow=1.1, where="level", soft=True),),
    ),
    TrickDef(  # ... that came out of the top into a dive
        "power loop",
        (Step("pitch", 260, 45, sign="back", push="high", slow=1.4, where="looped"),),
        clean=False,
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
    TrickDef(  # ... and spun or rolled out of, which is a trick of its own
        "moonwalk",
        (
            Step("pitch", 180, 50, sign="back", stray=110.0),
            replace(PAUSE_INVERTED, seconds=(0.45, 3.0)),
        ),
        clean=False,
        heading="any",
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
        (
            Step("pitch", 180, 50),
            # Stopping halfway round, upright, makes it a sick flip.
            Step("roll", 360, 70, pause_s=0.2),
            Step("pitch", 180, 50, sign="same 1"),
        ),
    ),
    # ... flown as one move, the other half of the flip on top of the roll.
    TrickDef(
        "Rubix cube",
        (Step("pitch", 180, 50), Step("roll", 360, 70, pause_s=0.2, exact=True)),
        pitches=270,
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
        # A pilot's half roll and pull that went straight on into a back flip was "a half
        # roll only", and another no trick.
        flies_out=True,
        drops=True,
        level_start=True,
        level_end=True,
        max_s=4.1,
    ),
    TrickDef(
        "split-S reverse",
        (Step("roll", 180, 50), Step("pitch", 180, 55, sign="front")),
    ),
    # The other way about, as a pilot named one on 2026-12-03. With more turns joined on it is
    # a part of a longer trick, such as a Rubix cube.
    TrickDef(
        "split-S reverse",
        (Step("pitch", 180, 55, sign="front"), Step("roll", 180, 50)),
        alone=True,
    ),
    TrickDef(  # it rolls upright at the top of the half loop, not seconds later
        "Immelmann",
        (Step("pitch", 180, 55, sign="back", push="high", slow=0.5), Step("roll", 180, 50)),
        max_s=3.5,
    ),
    TrickDef(
        "juicy flick",
        (Step("pitch", 180, 55), Step("roll", 180, 50), Step("yaw", 180, 55)),
        max_s=FLICK_S,
    ),
    TrickDef(
        "juicy flick",
        (Step("pitch", 180, 55), Step("roll", 180, 50), Step("spin", 180, 90)),
        max_s=FLICK_S,
    ),
    # The half roll and the half yaw in one, as a pilot flew it on 2026-12-01.
    TrickDef(
        "juicy flick",
        (Step("pitch", 180, 55), Step("roll+yaw", 200, 60, over_by=0.8)),
        level_start=True,
        level_end=True,
        heading="any",
        max_s=FLICK_S,
    ),
    TrickDef(
        "Vanny roll",
        (Step("yaw", 180, 70), Step("lens", 360, 75, more=True, where="nose-level", soft=True)),
    ),
    TrickDef(
        "Vanny roll",
        (
            Step("pitch", 120, 60),
            Step("roll", 600, 190, more=True, exact=True, where="rolled", min_rate=100),
        ),
        clean=False,
        backwards=True,
    ),
    # Half a flip faces the quad backwards too, as a pilot flew into one on 2026-12-03.
    TrickDef(
        "Vanny roll",
        (
            Step("pitch", 180, 55, stray=130.0),
            Step("roll", 600, 190, more=True, exact=True, where="rolled"),
        ),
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
    *_rocking(
        "tic-toc", Step("roll", 95, 55, min_rate=100), 1, 6, edge=Step("roll", 60, 35), gap_s=1.5
    ),
    *_rocking("tic-toc", Step("roll", 110, 50, min_rate=130), 4, 8, gap_s=1.5),  # already rocking
    *_rocking("flippy-floppy", Step("roll", 180, 50, min_rate=230), 2, 6, gap_s=0.6),
)


_SAME = (
    *("back flip", "front flip", "double back flip", "double front flip", "roll", "double roll"),
    *("barrel roll", "laser flip", "power loop", "Matty flip", "Rubix cube"),
    *("sick flip", "wacky roll", "look back", "moonwalk", "juicy flick"),
)
_BACK = ("split-S", "split-S reverse", "Immelmann")
TRICKS: tuple[TrickDef, ...] = tuple(
    replace(trick, heading="same" if trick.name in _SAME else "back")
    if not trick.heading and trick.name in (*_SAME, *_BACK)
    else trick
    for trick in _WRITTEN
)


def by_name() -> dict[str, list[TrickDef]]:
    """Every trick's definitions (some tricks have more than one way to fly them)."""
    out: dict[str, list[TrickDef]] = {}
    for trick in TRICKS:
        out.setdefault(trick.name, []).append(trick)
    return out
