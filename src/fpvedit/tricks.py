"""Names for the fast turns the montage finds, from which way the camera turned.

The camera is fixed to the quad, tilted up, so a turn of the quad shows up in the
camera's own rotation rates (`motion.py`: pitch, yaw, roll): a flip is pitch, a roll is
roll, and because of the up-tilt a roll also shows some yaw *in the same direction*,
while a yaw spin shows some roll *in the opposite direction*. Angles come from optical
flow through a fisheye model with
an assumed field of view and lose some of the fastest frames to motion blur, so a full
360-degree flip measures about 200-280 degrees; the thresholds below allow for that.

These are descriptions of the rotation, not a trained recogniser: the names are what
the turn looks like. A turn whose axes mix, or that the motion fit could not follow
through the blur, stays a plain "flip". Power loops are found by their shape (a slow
full pitch turn away from any flip).

When gravity measured a turn (`attitude.py`), `name_measured` names it from the quad's own
axes and its real angle instead: whole turns by count ("double back flip"), part turns by
how far they went ("half roll", "3/4 front flip").

The names follow a trick dictionary of 93 freestyle tricks, each measured with these
signals (`docs/tricks.md`). Besides single turns, the signals tell apart:

- combos, one turn about two axes at once: a flip with a roll (laser flip) and a back
  flip with a yaw spin (inverted yaw spin). With gravity, a turn on all three axes at
  once is a rodeo flip. A hurricane flip (a roll, then a roll with a yaw spin) and a
  slow rubix cube (half flip, roll, half flip) span more than one turn and are not named;
- a makita flip: a yaw spin flown with the quad on its side (perpendicular to the
  ground). Only gravity can see the quad is on its side (`attitude.side_yaw`), so without
  it a makita flip reads as a yaw spin or a flip;
- a corkscrew: three or more rolls in a row;
- a tic-toc: three or more quarter turns rocking back and forth on one axis;
- a trippy spin: a reverse orbit, the quad circling a tree or a pillar with its top to
  it, so the camera looks up and the picture spins slowly and steadily about the lens
  with nothing coming closer (`trippy_frames`). The same spin looking down is a tornado
  dive, and looking about level it is a roll or a corkscrew over the ground. Only gravity
  tells them apart (`attitude.spin_look`), so without it no spin is named either.

Tricks defined by where the quad goes rather than how it turns (plain dives, wall rides,
taps, perches, skids, gaps, orbits) are not named.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fpvedit.attitude import Attitude, AttitudeConfig, Turn, fast_turns

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TrickConfig:
    dominant: float = 2.0  # one axis turned at least this many times more than the others
    lateral_partner: float = 0.25  # yaw/roll below this share of the other counts as zero
    double_deg: float = 420.0  # measured turn of a double flip or roll (a single is ~200-300)
    min_confidence: float = 0.45  # mean motion-fit confidence needed to name the axis
    loop_deg: float = 250.0  # pitch over `loop_s` for a power loop ...
    loop_s: float = 2.5
    loop_fast_deg: float = 180.0  # ... while no single second turns this far (not a flip)
    measured_dominant: float = 1.5  # with the up-tilt taken out, the axes separate better
    # A combo: the second axis turned at least `combo_deg` and the first less than
    # `combo_ratio` times as far (the dictionary's combos measured 1.05-3.0, its single
    # flips and rolls 3.9 and more).
    combo_deg: float = 120.0
    combo_ratio: float = 3.5
    # A makita flip: the quad yawed at least this far (true degrees) while on its side.
    makita_side_deg: float = 270.0
    # A rodeo flip: one turn on pitch, roll and yaw at once, each at least this share of the
    # largest (with gravity, on the quad's own axes).
    rodeo_share: float = 0.45
    # A sideways turn with yaw and roll the same way is a roll only while yaw stays under
    # this share of roll: the pilot's yaw spins measured 0.74 and up, the rolls (and the
    # Tricktionary's) 0.66 and under, bar one at 0.79.
    roll_yaw_share: float = 0.72
    corkscrew_deg: float = 700.0  # measured roll of three rolls in a row (a single ~250)
    corkscrew_whole: int = 3  # ... or about this many rolls by gravity
    # A tic-toc: at least `tic_toc_count` turns on one axis, each `tic_toc_deg` and
    # rocking the other way from the last, at most `tic_toc_gap_s` apart.
    tic_toc_deg: tuple[float, float] = (50.0, 160.0)
    tic_toc_gap_s: float = 1.5
    tic_toc_count: int = 3
    tic_toc_against: float = 0.5  # cosine: a rock back points within 60 deg of the last's reverse
    # A trippy spin: over `trippy_window_s`, the lens axis turned `trippy_deg` or more,
    # `trippy_share` times more than each other axis, steadily (at least
    # `trippy_steady_rate` in `trippy_steady` of the frames, a median rate at most
    # `trippy_max_rate`), with almost no approach (median |divergence| below
    # `trippy_approach`) and a sure motion fit.
    trippy_window_s: float = 2.5
    trippy_deg: float = 300
    trippy_share: float = 1.5
    trippy_steady: float = 0.6
    trippy_steady_rate: float = 40.0
    trippy_max_rate: float = 300.0
    trippy_approach: float = 0.8
    trippy_confidence: float = 0.6
    # A split-S: a fast half turn sideways (roll or yaw, `split_half_deg` to
    # `split_half_max` measured, mostly sideways), then over the next `split_after_s` a
    # pitch of `split_pitch_deg` to `split_pitch_max` (more is a flip of its own) while
    # diving at something (median |divergence| `split_approach` or more).
    split_half_deg: float = 100.0
    split_half_max: float = 230.0  # a whole roll measures 250 or more
    split_after_s: float = 1.2
    split_pitch_deg: float = 50.0
    split_pitch_max: float = 170.0
    split_approach: float = 1.5
    # A half turn mostly about yaw (under `half_yaw_max` measured, yaw at least
    # `half_yaw_share` of roll) is turning round, not a trick: the pilot's labels marked
    # 16 of 20 such turns "not a trick", and 2 real tricks measured like them.
    half_yaw_max: float = 185.0
    half_yaw_share: float = 0.6


# Names of a pattern found over several turns or a slow one, not of a single fast turn:
# gravity measuring one of its turns does not rename it.
TRIPPY = "trippy spin"
TORNADO = "tornado dive"
# Turn names a slow spin about the lens can show before gravity says what it was.
SPIN_PARTS = frozenset({"roll", "double roll", "yaw spin", "flip", "spin"})
REVERSE_S = "split-S reverse"
PATTERNS = frozenset({"power loop", "tic-toc", TRIPPY})

# A flip and a roll in one turn is a laser flip (a rubix cube flown so fast the flip and
# roll run together); a hurricane flip is a roll, then a roll with a yaw spin, and is not a
# single turn's name.
LASER = "laser flip"
RODEO = "rodeo flip"
COMBOS = {
    ("back flip", "roll"): LASER,
    ("front flip", "roll"): LASER,
    ("back flip", "yaw spin"): "inverted yaw spin",
}
MAKITA = "makita flip"


def _lateral_kind(yaw: float, roll: float, config: TrickConfig) -> str:
    """Whether a sideways turn is a roll or a yaw spin, from the camera's yaw and roll."""
    small = min(abs(yaw), abs(roll)) < config.lateral_partner * max(abs(yaw), abs(roll))
    # Without a partner axis the larger one decides; with one, the same direction is the
    # up-tilt seen in a roll, the opposite direction a yaw spin.
    # A roll seen through the tilted camera leaks yaw the same way, but well under the
    # roll; turning yaw about as much as roll is a yaw spin.
    is_roll = (
        abs(roll) >= abs(yaw)
        if small
        else (yaw > 0) == (roll > 0) and abs(yaw) < config.roll_yaw_share * abs(roll)
    )
    return "roll" if is_roll else "yaw spin"


def _combo(first: float, second: float, kinds: tuple[str, str], config: TrickConfig) -> str | None:
    """The combo name for a turn of ``first`` and ``second`` degrees about two axes, if it
    is one (``kinds``: the larger axis's name, then the smaller's)."""
    name = COMBOS.get(kinds) or COMBOS.get((kinds[1], kinds[0]))
    if name is None or second < config.combo_deg or first >= config.combo_ratio * second:
        return None
    return name


def name_turn(pitch: float, yaw: float, roll: float, config: TrickConfig | None = None) -> str:
    """Name one fast turn from the net degrees it turned on each camera axis."""
    config = config or TrickConfig()
    lateral = float(np.hypot(yaw, roll))
    flip = "back flip" if pitch > 0 else "front flip"
    side = _lateral_kind(yaw, roll, config)
    if abs(pitch) >= lateral:
        combo = _combo(abs(pitch), lateral, (flip, side), config)
    else:
        combo = _combo(lateral, abs(pitch), (side, flip), config)
    if combo is not None:
        return combo
    if abs(pitch) >= config.dominant * lateral:
        return f"double {flip}" if abs(pitch) >= config.double_deg else flip
    if lateral >= config.dominant * abs(pitch):
        if side == "yaw spin":
            return side
        if lateral >= config.corkscrew_deg:
            return "corkscrew"
        return "double roll" if lateral >= config.double_deg else "roll"
    return "flip"  # pitch and a sideways turn together: the axis is unclear


def _turn_span(rotation: FloatArray, index: int, fps: float) -> tuple[int, int, int, int]:
    """(low, high) of the second around the turn peaking at ``index``, widened to cover
    the whole fast turn, and (start, end) of that fast turn (the second itself when the
    peak is outside any)."""
    half = max(1, round(0.5 * fps))
    low, high = max(0, index - half), index + half
    start, end = low, high
    for a, b in fast_turns(rotation, fps):
        if a <= index < b:
            low, high, start, end = min(low, a), max(high, b), a, b
            break
    return low, high, start, end


def turn_degrees(rotation: FloatArray, index: int, fps: float) -> tuple[float, float, float]:
    """Net degrees (pitch, yaw, roll) of the fast turn peaking at frame ``index``."""
    _, _, start, end = _turn_span(rotation, index, fps)
    pitch, yaw, roll = (rotation[start:end].sum(axis=0) / fps).tolist()
    return float(pitch), float(yaw), float(roll)


def name_fast_turn(
    rotation: FloatArray,
    confidence: FloatArray,
    index: int,
    fps: float,
    config: TrickConfig | None = None,
) -> str:
    """Name the turn peaking at frame ``index`` of ``rotation`` (deg/s: pitch, yaw, roll).

    The whole fast turn around ``index`` is named, and only it, so a combo or a corkscrew
    that lasts two seconds gets one name and a turn just before or after does not mix in.
    A peak outside any fast turn is named from the second around it. When the motion fit
    was unsure through most of the turn (blur), or the axes mix, the name stays a plain
    "flip".
    """
    config = config or TrickConfig()
    low, high, _, _ = _turn_span(rotation, index, fps)
    # The fit is judged over the second around the turn too: the fastest frames blur.
    if float(np.mean(confidence[low:high])) < config.min_confidence:
        return "flip"
    return name_turn(*turn_degrees(rotation, index, fps), config)


def split_s_frames(
    rotation: FloatArray, divergence: FloatArray, fps: float, config: TrickConfig | None = None
) -> list[tuple[int, int, str]]:
    """Frame spans [start, end) and names of split-Ss: a fast half turn sideways, then
    within `split_after_s` a pitch (fast or slow) through the half loop, diving down under
    something: "split-S" when it pulls back, "split-S reverse" when it pushes forward."""
    config = config or TrickConfig()
    after = max(1, round(config.split_after_s * fps))
    found = []
    for a, b in fast_turns(rotation, fps):
        pitch, yaw, roll = rotation[a:b].sum(axis=0) / fps
        side = float(np.hypot(yaw, roll))
        if not (config.split_half_deg <= side <= config.split_half_max and side >= 2 * abs(pitch)):
            continue
        dive = float(rotation[b : b + after, 0].sum()) / fps
        approach = float(np.median(np.abs(divergence[a : b + after])))
        if config.split_pitch_deg <= abs(dive) <= config.split_pitch_max and (
            approach >= config.split_approach
        ):
            found.append((a, min(len(rotation), b + after), "split-S" if dive > 0 else REVERSE_S))
    return found


def half_yaw(turn: Sequence[float], config: TrickConfig | None = None) -> bool:
    """Whether a fast turn is only a half turn mostly about yaw: turning round, not a trick."""
    config = config or TrickConfig()
    pitch, yaw, roll = turn
    side = float(np.hypot(yaw, roll))
    return (
        float(np.linalg.norm(turn)) < config.half_yaw_max
        and abs(pitch) < 0.5 * side
        and abs(yaw) >= config.half_yaw_share * abs(roll)
    )


def tic_toc_frames(
    rotation: FloatArray, fps: float, config: TrickConfig | None = None
) -> list[tuple[int, int]]:
    """Frame spans [start, end) of tic-tocs: quarter turns rocking back and forth on one
    axis (`TrickConfig`), from the first turn's start to the last one's end."""
    config = config or TrickConfig()
    low, high = config.tic_toc_deg
    turns = []
    rocking = AttitudeConfig(min_turn_deg=low)  # the usual fast turns need 90 degrees
    for start, end in fast_turns(rotation, fps, rocking):
        net = rotation[start:end].sum(axis=0) / fps
        axis = int(np.argmax(np.abs(net)))
        if low <= abs(net[axis]) <= high:
            direction = net / float(np.linalg.norm(net))
            turns.append((start, end, axis, bool(net[axis] > 0), direction))
    found: list[tuple[int, int]] = []
    run: list[tuple[int, int, int, bool, FloatArray]] = []
    for turn in turns:
        # Rocking back: the same axis the other way, or (a rock that mixes in some of a
        # second axis, as the gyro shows) a turn pointing mostly against the last one.
        back = (turn[2] == run[-1][2] and turn[3] != run[-1][3]) if run else False
        against = bool(run) and float(turn[4] @ run[-1][4]) <= -config.tic_toc_against
        rocks = (
            bool(run) and (back or against) and (turn[0] - run[-1][1]) / fps <= config.tic_toc_gap_s
        )
        if not rocks:
            if len(run) >= config.tic_toc_count:
                found.append((run[0][0], run[-1][1]))
            run = []
        run.append(turn)
    if len(run) >= config.tic_toc_count:
        found.append((run[0][0], run[-1][1]))
    return found


def spin_name(look: str | None) -> str | None:
    """The name of a slow lens spin by where the camera looked (`attitude.spin_look`)."""
    return {"up": TRIPPY, "down": TORNADO}.get(look or "")


def trippy_frames(
    rotation: FloatArray,
    confidence: FloatArray,
    divergence: FloatArray,
    fps: float,
    config: TrickConfig | None = None,
) -> NDArray[np.bool_]:
    """Per frame: whether it is inside a slow, steady spin about the lens (`TrickConfig`):
    a trippy spin or a tornado dive once gravity says where the camera looked
    (`attitude.spin_look`), else neither."""
    config = config or TrickConfig()
    count = len(rotation)
    width = max(2, round(config.trippy_window_s * fps))
    result = np.zeros(count, dtype=bool)
    if count < width:
        return result
    windows = np.lib.stride_tricks.sliding_window_view
    net = windows(rotation, width, axis=0).sum(axis=2) / fps  # (count - width + 1, 3)
    lens = np.abs(net[:, 2])
    others = np.maximum(np.abs(net[:, 0]), np.abs(net[:, 1]))
    rate = np.abs(rotation[:, 2])
    steady = windows(rate >= config.trippy_steady_rate, width).mean(axis=1)
    typical = np.median(windows(rate, width), axis=1)
    approach = np.median(windows(np.abs(divergence), width), axis=1)
    sure = windows(confidence, width).mean(axis=1)
    spinning = (
        (lens >= config.trippy_deg)
        & (lens >= config.trippy_share * others)
        & (steady >= config.trippy_steady)
        & (typical <= config.trippy_max_rate)
        & (approach < config.trippy_approach)
        & (sure >= config.trippy_confidence)
    )
    for start in np.flatnonzero(spinning):
        result[start : start + width] = True
    return result


def power_loop_frames(
    rotation: FloatArray, usable: NDArray[np.bool_], fps: float, config: TrickConfig | None = None
) -> FloatArray:
    """Per frame: net pitch over the `loop_s` around it where that is a slow full turn
    (no second within it turns `loop_fast_deg`), else 0. Peaks are power loops."""
    config = config or TrickConfig()
    count = len(rotation)
    width = max(1, round(config.loop_s * fps))
    second = max(1, round(fps))
    total = np.concatenate([[0.0], np.cumsum(rotation[:, 0])])
    magnitude = np.concatenate([[0.0], np.cumsum(np.linalg.norm(rotation, axis=1))])
    indices = np.arange(count)
    lows = np.maximum(0, indices - width // 2)
    highs = np.minimum(count, indices + width // 2)
    net = np.abs(total[highs] - total[lows]) / fps
    starts = np.arange(count)
    per_second = (magnitude[np.minimum(count, starts + second)] - magnitude[starts]) / fps
    blocked = np.concatenate([[0], np.cumsum(~usable)])
    result = np.zeros(count)
    for index in np.flatnonzero(net >= config.loop_deg):
        low, high = int(lows[index]), int(highs[index])
        if blocked[high] - blocked[low] > 0:
            continue
        if float(per_second[low : max(low + 1, high - second)].max()) < config.loop_fast_deg:
            result[index] = net[index]
    return result


COUNTS = {1: "", 2: "double ", 3: "triple "}
PARTS = {1: "quarter ", 2: "half ", 3: "3/4 "}
FRACTIONS = {1: "1/4", 2: "1/2", 3: "3/4"}


def name_measured(turn: Turn, attitude: Attitude, config: TrickConfig | None = None) -> str:
    """Name a turn that gravity checked, from the quad's axes and its measured angle."""
    config = config or TrickConfig()
    if turn.side_yaw >= config.makita_side_deg:
        return MAKITA  # yawed on its side, whatever the roll in and out of it
    pitch, yaw, roll = attitude.body_axis(turn)
    flip = "back flip" if pitch > 0 else "front flip"
    sizes = sorted(((abs(pitch), flip), (abs(yaw), "yaw spin"), (abs(roll), "roll")), reverse=True)
    (top, kind), (second, partner), (third, _) = sizes
    if third >= config.rodeo_share * top and third * turn.flow_deg >= config.combo_deg:
        return RODEO  # pitch, roll and yaw all at once
    combo = _combo(top * turn.flow_deg, second * turn.flow_deg, (kind, partner), config)
    if combo is not None:
        return combo
    if top < config.measured_dominant * second:
        kind = "flip"  # the axes mix: the kind is unclear
    if kind == "roll" and turn.degrees >= (config.corkscrew_whole - 0.25) * 360:
        return "corkscrew"
    if turn.whole:
        return f"{COUNTS.get(turn.whole, f'{turn.whole}x ')}{kind}"
    quarters = round(turn.degrees / 90)
    if quarters % 4 == 0:
        return kind  # nearly whole, but gravity did not quite agree
    whole, part = divmod(quarters, 4)
    return f"{whole} {FRACTIONS[part]} {kind}s" if whole else f"{PARTS[part]}{kind}"
