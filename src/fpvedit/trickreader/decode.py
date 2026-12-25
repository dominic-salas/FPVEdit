"""The whole flight explained as a chain of tricks.

After the flight every stroke is known, so the reader does not name turns one at a time:
it finds the one chain of tricks (and unexplained turning) that explains all the strokes
best, the way speech recognition picks a sentence rather than word by word.

- A trick explains a run of strokes when each of its steps fits (`dictionary.Step`): the
  axis, how far, which way, the push, where the axis points, and the pauses between.
- Turning that no trick explains costs `unexplained` per whole turn. So a half flip, a
  roll and a half flip become a rubix cube rather than a roll with two loose half flips,
  and a roll and a roll back become one trick when the dictionary has one that fits.
- A trick costs how loosely its steps fit. Tolerances tighten as a trick's points go up
  (`strictness`), so flailing cannot land an elaborate trick: every step must fit.
- A trick must start and end about upright when gravity says where up was ("clean").
- There is no bonus for longer tricks: when a big trick fits no better than smaller ones
  together, the smaller sure tricks win.

Strokes smaller than `slop_deg` are wobble: inside a trick they are skipped at a small
cost, and outside one they cost little.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from fpvedit.trickreader.dictionary import TRICKS, Step, TrickDef
from fpvedit.trickreader.strokes import Stroke
from fpvedit.trickreader.track import UP_BODY, Track

PROFILES = {
    "pitch": (0,),
    "yaw": (1,),
    "roll": (2,),
    "pitch+roll": (0, 2),
    "pitch+yaw": (0, 1),
    "roll+yaw": (2, 1),
    "lens": (2, 2),  # handled apart in `_axis_misfit`
    "spin": (1,),  # handled apart in `_turned`
}


@dataclass(frozen=True)
class DecodeConfig:
    unexplained: float = 1.0  # cost per whole turn no trick explains
    trick_cost: float = 0.04  # per trick: settles ties for a double over two singles
    slop_deg: float = 35.0  # strokes under this are wobble
    slop_cost: float = 0.1  # per wobble stroke skipped inside a trick
    join_gap_s: float = 0.45  # strokes of one step may pause this long between them
    join_cos: float = 0.7  # ... and must turn within about 45 degrees of the step's axis
    both_cos: float = 0.85  # ... closer when it turns about two axes at once
    axis_tol: float = 30.0  # deg a pure axis may stray (before strictness)
    picture_axis_tol: float = 38.0  # the same, on the picture's noisier turning
    picture_slack: float = 1.35  # degrees may stray this much more on the picture's turning
    mix_min: float = 0.4  # each axis of a two-axis step carries at least this share
    # A flip is punched into and then snapped round with the throttle cut: real ones peaked
    # at 750-1170 deg/s with 4 g just before and 0.2-1 g over the top. A loop is pushed
    # round: slower, with the props still pulling. So the peak rate tells them apart first.
    # s: a roll, and a flip on the pitch axis, whose push is unknown is done by now unless
    # it was snapped; a slower pitch is a loop.
    flip_s: float = 2.4
    pitch_flip_s: float = 1.1
    # Before how long it took, the way flown tells (`Track.carried`): a quad flies on the way
    # it went while it flips (under the first), and a loop takes its way round with it.
    kept_way: float = -0.2
    turned_way: float = 0.15
    # deg/s: a turn that peaks over the first is snapped whatever the push, if it averages
    # the second. Several turns have to keep it up: a corkscrew peaks at 780-1170 and
    # averages 290-360.
    snap_rate: float = 550.0
    snap_mean: float = 220.0
    # A turn on the pitch axis is snapped from here, however it eased in and out: a pilot's
    # power loops peaked at 260-280, his flips at 550 and more.
    snap_pitch: float = 500.0
    snap_through: float = 450.0
    core: float = 0.8  # a turn's time is taken over this share of it, leaving slow ends out
    push_low: float = 1.2  # a low push is at most this (g; 1 is a hover)
    push_high: float = 1.2  # a high push is at least this
    # Cosine from level at a clean trick's start and end. Fast flight leans 60 degrees and
    # the gravity estimate strays another 15.
    clean_upright: float = -0.25
    clean_reach_s: float = 0.3  # ... or this close before and after it
    max_strokes: int = 14  # longest run of strokes one trick may explain
    max_seconds: float = 8.0
    vertical_deg: float = 50.0  # axis elevation of a flat spin
    side_cos: float = 0.55  # |cosine from level| at the ends of a spin on its side
    level_deg: float = 40.0  # axis elevation of a spin on its side
    # By where the camera faced: fast flight alone pitches the nose 40-60 degrees down.
    # Up must clear the gravity estimate's own error (about 14 degrees): a spin read at 12
    # up on 2026-12-08 was looking down in the picture.
    look_up_deg: float = 20.0
    look_down_deg: float = -40.0
    spin_down_deg: float = -28.0  # ... and a dive's spin, from
    dive_low: float = -0.9  # cosine from level: looking at the ground it never goes right over
    straight_down_deg: float = -65.0
    steep_deg: float = -50.0  # ... and nearly so
    look_level_up_deg: float = 25.0
    # The share of a turn that went about the world's vertical. Above this it was a spin, not
    # a roll: looking down at the ground, a spin is flown mostly on the roll stick. Spins a
    # pilot named on 2026-12-08 read 0.74-0.96, his rolls 0.2 and less.
    spin_share: float = 0.65
    rolled_share: float = 0.4  # ... and a single roll seen as one is under this
    # A spin that is to stay upright may still tip this far past its side (sine) when it turns
    # slower than this (deg/s): any faster, and it is a tornado dive.
    upright_slow: tuple[float, float] = (-0.2, 165.0)
    hardly_tipped: float = 0.35  # ... and one this upright is no more than leant
    spin_upright: float = -0.2  # a spin more upside down than this is an inverted one
    inverted: float = -0.3  # cosine from level: a turn flown upside down is under this
    rolled_low: float = -0.3  # a roll about the lens must at least get this far over
    # Past this many degrees in a row and this far over, it is a corkscrew wherever the camera
    # looked: a spin at the ground stays the right way up, or goes round once.
    tumbled: tuple[float, float] = (450.0, -0.6)
    looped_low: float = -0.8  # a loop goes right over the top
    over_tol: float = 1.8  # a half turn that turned the quad over may stray this much more
    same_heading: float = 120.0  # deg: a trick that flies out the way it came is under this
    back_heading: float = 80.0  # ... and one that turns back over this
    # Cosine from level a trick that starts level has at least. Half rolls into a split-S
    # started at 0.55-0.8; a pilot called the same out of a carve, at 0.4-0.5, no trick.
    level_start: float = 0.53
    level_end: float = 0.6  # ... and one that ends level
    # A flip snapped from upright (over the first) right over (to the second) may stop this
    # many degrees short, leaning into the next turn: a pilot's back flip read 278.
    clean_flip: float = 0.5
    over_low: float = -0.6
    short_flip: float = 90.0
    roll_pitch: float = 0.38  # share of pitch in a roll: with more it is a flick
    rolls_pitch: float = 0.55  # ... and in any part of several rolls in a row
    # ... and of yaw the same way. A camera's tilt, taken out wrong, leaves less.
    roll_yaw: float = 0.5
    # The slowest of several rolls in a row turns at least this much as fast as the fastest.
    dawdles: float = 0.4
    # Two turns of at least ``whole`` degrees with a dip between are two tricks, unless they
    # keep up this share of their peak rate through it. A pilot's two rolls in a row kept 0.41.
    whole: float = 250.0
    level_between: float = 0.9  # cosine from level between rolls that are not a corkscrew
    joined: float = 0.5
    # A half turn (deg) this soon (s) after another is a part of the same trick.
    half: tuple[float, float] = (130.0, 220.0)
    joined_s: float = 0.1
    runs_on: float = 180.0  # ... and a turn of this much straight after goes on with it
    receding: float = -1.0  # 1/s: what the camera sees shrinks this fast, flown tail first
    drop_m: float = 0.5  # a trick that drops loses at least this much height
    # Without the height, what slides by tells it (`Track.flown`): of its way it flew this
    # share downwards, or at least this share upwards and it did not drop.
    flown_down: float = 0.15
    flown_up: float = -0.05
    # A slow spin at the ground is a tornado dive to a pilot unless it plainly climbs.
    flown_climb: float = 0.4
    pause_upright: float = 0.5  # |cosine from level| through a held pause
    trim_deg: float = 75.0  # a turn upside down under this only trims a pause there
    step_weight: float = 0.5  # cost of a step at its tolerance limits is up to 1


@dataclass(frozen=True)
class Read:
    """One trick read from the flight."""

    name: str
    start: float
    end: float
    strokes: tuple[int, ...]  # indices into the flight's strokes
    fit: float  # 0-1, how well the steps fit (1 exactly)
    steps: tuple[str, ...] = ()  # what each step turned, for checking


@dataclass(frozen=True)
class Reading:
    tricks: tuple[Read, ...]
    strokes: tuple[Stroke, ...]
    unexplained: tuple[int, ...] = field(default_factory=tuple)  # big strokes left unnamed


def default_points(name: str) -> int:
    from fpvedit.combo import trick_points

    return trick_points(name)


def strictness(points: int) -> float:
    """How far a trick's tolerances are kept: 1.1 for a 100-point flip, down to 0.7 for
    the riskiest, most elaborate tricks (450 points and more)."""
    return float(np.clip(1.15 - points / 1000.0, 0.7, 1.1))


# Fitting one trick ----------------------------------------------------------------------


@dataclass(frozen=True)
class _Group:
    first: int
    last: int  # inclusive
    vector: np.ndarray
    start: float
    end: float
    push: float
    elevation: float
    look: float
    rate: float
    peak: float
    up_start: float
    up_end: float
    spin: float  # deg about the world's vertical; NaN unknown
    share: float  # ... of all it turned, 0-1
    up_mid: float
    up_low: float
    push_over: float
    up_most: float  # largest |cosine from level| where its strokes meet and end
    seconds: float  # how long it took, slow ends left out

    @property
    def mean_rate(self) -> float:
        return float(np.linalg.norm(self.vector)) / max(self.seconds, 1e-6)


def _core_seconds(strokes: Sequence[Stroke], share: float) -> float:
    """How long the middle ``share`` of the turning took, scaled up to all of it."""
    times, turned = [strokes[0].start], [0.0]
    for stroke in strokes:
        times += [stroke.start, stroke.end]
        turned += [turned[-1], turned[-1] + stroke.degrees]
    ends = np.array([(1.0 - share) / 2.0, (1.0 + share) / 2.0]) * turned[-1]
    low, high = np.interp(ends, turned, times)
    return float(high - low) / share


def _group(strokes: Sequence[Stroke], first: int, last: int, core: float) -> _Group:
    chosen = strokes[first : last + 1]
    vector = np.sum([s.vector for s in chosen], axis=0)
    weights = np.array([s.duration for s in chosen])
    pushes = np.array([s.push for s in chosen])
    known = np.isfinite(pushes)
    push = (
        float(np.average(pushes[known], weights=weights[known] + 1e-9)) if known.any() else math.nan
    )

    def middle(values: list[float]) -> float:
        finite = [v for v in values if math.isfinite(v)]
        return float(np.median(finite)) if finite else math.nan

    big = [s for s in chosen if s.degrees >= 45] or list(chosen)
    duration = chosen[-1].end - chosen[0].start
    # Where up was lost for a part of it, the rest of the same turn speaks for it.
    seen = [s for s in chosen if math.isfinite(s.spin)]
    shown = sum(s.degrees for s in seen)
    total = sum(s.degrees for s in chosen)
    spin = float(sum(s.spin for s in seen)) * total / shown if shown >= 0.4 * total else math.nan
    return _Group(
        first,
        last,
        vector,
        chosen[0].start,
        chosen[-1].end,
        push,
        middle([s.axis_elevation for s in big]),
        middle([s.look for s in big]),
        float(np.linalg.norm(vector)) / max(duration, 1e-6),
        max(s.peak for s in chosen),
        chosen[0].up_start,
        chosen[-1].up_end,
        spin,
        abs(spin) / max(total, 1e-6),
        middle([s.up_mid for s in big]),
        min((s.up_low for s in chosen if math.isfinite(s.up_low)), default=math.nan),
        middle([s.push_over for s in chosen]),
        max(
            (abs(v) for s in chosen for v in (s.up_start, s.up_end) if math.isfinite(v)),
            default=math.nan,
        ),
        _core_seconds(chosen, core),
    )


def _axis_misfit(axis: np.ndarray, profile: tuple[int, ...], config: DecodeConfig) -> float | None:
    """Degrees ``axis`` strays from the step's axes, or None when it is the wrong kind."""
    if profile == PROFILES["lens"]:
        # Roll with the opposite yaw, by the camera's tilt: anywhere from 0 to 60 degrees.
        tilt = np.clip(np.arctan2(-axis[1] * np.sign(axis[2]), abs(axis[2])), 0, math.pi / 3)
        along = abs(axis[2]) * math.cos(tilt) - axis[1] * np.sign(axis[2]) * math.sin(tilt)
        return math.degrees(math.acos(float(np.clip(along, -1, 1))))
    size = np.abs(axis)
    if len(profile) == 1:
        return math.degrees(math.acos(float(np.clip(size[profile[0]], -1, 1))))
    a, b = profile
    if min(size[a], size[b]) < config.mix_min:
        return None
    other = 3 - a - b
    return math.degrees(math.asin(float(np.clip(size[other], 0, 1))))


def _snapped(step: Step, group: _Group, config: DecodeConfig) -> bool:
    if step.degrees > 500:
        return group.mean_rate >= config.snap_through
    if step.axis == "pitch" and group.peak >= config.snap_pitch:
        return True
    return group.peak >= config.snap_rate and group.mean_rate >= config.snap_mean


def _push_ok(step: Step, group: _Group, carried: float, config: DecodeConfig) -> bool:
    if step.push == "any":
        return True
    snapped = _snapped(step, group, config)
    duration = group.seconds
    if not math.isfinite(group.push) and step.axis == "pitch" and not snapped:
        if carried <= config.kept_way:
            return step.push == "low"
        if carried >= config.turned_way:
            return step.push == "high"
    if not math.isfinite(group.push):
        slow = duration >= step.slow and not snapped
        limit = config.pitch_flip_s if step.axis == "pitch" else config.flip_s
        return slow if step.push == "high" else snapped or duration < limit
    if step.push == "low":
        # Punched into and cut over the top is a flip too, however slowly it went round.
        cut = step.axis == "pitch" and group.push_over <= config.push_low
        return snapped or cut or group.push <= config.push_low
    return not snapped and group.push >= config.push_high


def _turned_over(step: Step, group: _Group) -> bool:
    """Whether it went from upright to upside down, or back, as far as ``step`` asks."""
    change = abs(group.up_start - group.up_end)
    return group.up_start * group.up_end < 0 and change >= step.over_by


def _angle_tolerance(
    step: Step, group: _Group, over: float, picture: bool, tol: float, config: DecodeConfig
) -> float:
    """How far (deg) the step's turn may be off. Where gravity shows what the turn did, that
    counts for more than its degrees: a quad leaning into fast flight takes 130 or 230 of
    them to go from upright to upside down."""
    if not (math.isfinite(group.up_start) and math.isfinite(group.up_end)):
        return tol
    if _turned_over(step, group) and step.degrees == 180 and step.axis in ("pitch", "roll"):
        return max(tol, step.stray * (config.picture_slack if picture else 1.0))
    # The flow loses degrees in a snapped turn; upright before and after, it went round
    # (unless it turned about the vertical, which leaves it upright however far it goes).
    round_again = min(group.up_start, group.up_end) >= 0.5 and group.peak >= 550.0
    round_again &= step.axis in ("pitch", "roll", "pitch+roll", "lens")
    if picture and step.degrees == 360 and over < 0 and round_again:
        return max(tol, 165.0)
    if step.axis == "pitch" and step.degrees == 360 and _snapped_over(group, config):
        return max(tol, config.short_flip)
    return tol


def _snapped_over(group: _Group, config: DecodeConfig) -> bool:
    """Whether it was snapped from upright right over: a flip, though it may end in a lean."""
    snapped = group.peak >= config.snap_rate and group.up_start >= config.clean_flip
    return snapped and group.up_low <= config.over_low


def _tumbled(group: _Group, config: DecodeConfig) -> bool:
    turned, low = config.tumbled
    round_ = float(np.linalg.norm(group.vector)) >= turned and group.up_low <= low
    # Looking straight down it is a dive at the ground, looking up a trippy spin.
    return round_ and not (
        group.look <= config.straight_down_deg or group.look >= config.look_up_deg
    )


def _where_ok(step: Step, group: _Group, config: DecodeConfig) -> bool:
    if step.where == "any":
        return True
    if step.where == "unseen":
        return not math.isfinite(group.elevation)
    if step.where == "upright":
        low, slower = config.upright_slow
        low = low if group.mean_rate < slower else 0.0
        return group.up_low >= low and not group.look >= config.look_up_deg
    if step.where == "hardly tipped":
        return group.up_low >= config.hardly_tipped and not group.look >= config.look_up_deg
    if step.where in ("straight down", "steep"):
        steep = step.where == "steep"
        return group.look <= (config.steep_deg if steep else config.straight_down_deg)
    if step.where == "rolled":
        if not (math.isfinite(group.share) and math.isfinite(group.up_low)):
            return step.soft
        most = config.spin_share if step.degrees > 500 else config.rolled_share
        if step.degrees > 500 and _tumbled(group, config):
            return True
        return group.share <= most and group.up_low <= config.rolled_low
    # Only looking down: with the camera up, a roll goes partly about the vertical too.
    if step.where == "nose-level" and group.share > config.spin_share and not group.look > 0:
        return False
    if step.where == "looped":
        return group.elevation <= config.level_deg and group.up_low <= config.looped_low
    if step.where == "inverted":
        return group.up_mid <= config.inverted
    if step.where == "not nose-up":
        return not (group.look >= config.look_up_deg or _tumbled(group, config))
    value = group.look if step.where.startswith("nose") else group.elevation
    if not math.isfinite(value):
        return step.soft
    checks = {
        "side": value <= config.level_deg and not group.up_most > config.side_cos,
        "vertical": value >= config.vertical_deg and not group.up_mid <= config.inverted,
        "level": value <= config.level_deg,
        "nose-up": value >= config.look_up_deg,
        "nose-down": value <= config.spin_down_deg and not group.up_low <= config.dive_low,
        # A snapped roll is a roll wherever the camera faced.
        "nose-level": group.peak >= config.snap_rate
        or config.look_down_deg < value < config.look_level_up_deg,
    }
    return bool(checks[step.where])


def _sign_ok(step: Step, vector: np.ndarray, done: Sequence[tuple[Step, np.ndarray]]) -> bool:
    if step.sign == "any":
        return True
    main = PROFILES[step.axis][0]
    if step.sign in ("back", "front"):
        return bool(vector[0] > 0) == (step.sign == "back")
    if step.sign == "alt":
        if not done:
            return True
        return bool(np.sign(vector[main]) == -np.sign(done[-1][1][main]))
    word, number = step.sign.split()
    earlier = done[int(number) - 1][1]
    same = bool(np.sign(vector[main]) == np.sign(earlier[main]))
    return same if word == "same" else not same


def _pause_attitude(track: Track | None, start: float, end: float) -> float:
    if track is None:
        return math.nan
    a, b = track.index(start), track.index(end)
    up = track.up[max(0, a) : max(a + 1, b)] @ UP_BODY
    finite = up[np.isfinite(up)]
    return float(np.median(finite)) if len(finite) else math.nan


def _size(stroke: Stroke) -> float:
    return stroke.degrees


def _spins_along(stroke: Stroke, group: _Group, axis: np.ndarray) -> bool:
    """Whether ``stroke`` is a part of the group's spin about the vertical."""
    if not math.isfinite(stroke.spin):
        return float(np.dot(stroke.axis, axis)) >= 0.8
    return stroke.spin * math.copysign(1.0, group.spin) >= 0.6 * stroke.degrees


def _one_axis(
    step: Step, members: Sequence[Stroke], group: _Group, axis: np.ndarray, config: DecodeConfig
) -> bool:
    """Whether every part of a pitch or a roll is mostly one, and a whole one is not two."""
    main = PROFILES[step.axis][0]
    if any(int(np.argmax(np.abs(m.axis))) != main for m in members):
        return False
    if step.degrees >= 700 and not step.more and group.mean_rate < config.joined * group.peak:
        return sum(m.degrees >= config.whole for m in members) < 2
    if step.axis != "roll":
        return True
    # Rolls in a row with a pitch as big as a roll among them are another trick.
    if step.degrees > 500 and any(abs(m.axis[0]) > config.rolls_pitch for m in members):
        return False
    # Rolls in a row keep rolling: leaning back slowly after a spin is no part of it.
    if step.degrees > 500 and min(m.rate for m in members) < config.dawdles * max(
        m.rate for m in members
    ):
        return False
    # A whole roll that came out level and slowed down there is over: what follows is another.
    if step.degrees > 500 and group.mean_rate < config.joined * group.peak:
        whole = [m.degrees >= config.whole for m in members]
        level = [m.up_start >= config.level_between for m in members]
        if any((whole[k - 1] or whole[k]) and level[k] for k in range(1, len(members))):
            return False
    return not _flicked(step, members, axis, config)


def _flicked(step: Step, members: Sequence[Stroke], axis: np.ndarray, config: DecodeConfig) -> bool:
    """Whether a single roll has so much pitch, or yaw the same way, that it is a flick."""
    pitched = max(abs(axis[0]), abs(max(members, key=_size).axis[0]))
    yawed = float(axis[1] * np.sign(axis[2])) > config.roll_yaw
    return step.degrees == 360 and (pitched > config.roll_pitch or yawed)


class _Fitter:
    def __init__(
        self,
        strokes: Sequence[Stroke],
        track: Track | None,
        config: DecodeConfig,
        points: Callable[[str], int],
    ) -> None:
        self.strokes = strokes
        self.track = track
        self.config = config
        self.points = points
        self._carried: dict[tuple[int, int], float] = {}
        picture = track is not None and track.source == "picture"
        self.picture = picture
        self.slack = config.picture_slack if picture else 1.0
        self.axis_tol = (
            config.picture_axis_tol
            if track is not None and track.source == "picture"
            else config.axis_tol
        )

    def small(self, index: int) -> bool:
        return self.strokes[index].degrees < self.config.slop_deg

    def carried(self, first: int, last: int) -> float:
        """Whether the quad's way turned with it through these strokes (`Track.carried`)."""
        if self.track is None:
            return math.nan
        if (first, last) not in self._carried:
            start, end = self.strokes[first].start, self.strokes[last].end
            self._carried[first, last] = self.track.carried(start, end)
        return self._carried[first, last]

    def fit(self, trick: TrickDef, first: int) -> list[tuple[float, int, tuple[str, ...]]]:
        """Every way ``trick`` explains strokes ``first``..: (cost, last stroke, steps)."""
        if self.small(first):
            return []
        scale = strictness(self.points(trick.name))
        results: list[tuple[float, int, tuple[str, ...]]] = []
        self._step(trick, 0, first, first - 1, 0.0, [], (), scale, results)
        best: dict[int, tuple[float, int, tuple[str, ...]]] = {}
        for item in results:
            if item[1] not in best or item[0] < best[item[1]][0]:
                best[item[1]] = item
        return list(best.values())

    def _step(
        self,
        trick: TrickDef,
        number: int,
        next_index: int,
        last: int,
        cost: float,
        done: list[tuple[Step, np.ndarray]],
        words: tuple[str, ...],
        scale: float,
        out: list[tuple[float, int, tuple[str, ...]]],
    ) -> None:
        config, strokes = self.config, self.strokes
        if number == len(trick.steps):
            out.append((cost, last, words))
            return
        step = trick.steps[number]
        if step.axis == "pause":
            self._pause(trick, number, next_index, last, cost, done, words, scale, out)
            return
        # Wobble may sit between steps.
        skipped = 0
        start = next_index
        while start < len(strokes) and self.small(start) and number > 0:
            start += 1
            skipped += 1
        if start >= len(strokes):
            return
        if number > 0 and last >= 0:
            gap = strokes[start].start - strokes[last].end
            if gap > trick.gap_s:
                return
        for end in range(start, min(len(strokes), start + 4)):
            if end > start:
                gap = strokes[end].start - strokes[end - 1].end
                if gap > min(config.join_gap_s, step.pause_s):
                    break
            group = _group(strokes, start, end, config.core)
            size = float(np.linalg.norm(group.vector))
            if size <= 0:
                continue
            axis = group.vector / size
            members = [strokes[k] for k in range(start, end + 1) if not self.small(k)]
            if step.axis == "spin":
                if not (
                    all(_spins_along(m, group, axis) for m in members)
                    and group.share >= config.spin_share
                    # Turning mostly on pitch is a flip, unless it never tipped it over.
                    and (abs(axis[0]) <= 0.5 or group.up_low >= 0.0)
                    and group.up_mid >= config.spin_upright
                    and not group.up_start < config.spin_upright
                ):
                    continue
                axis_err = (1.0 - group.share) / (1.0 - config.spin_share)
            else:
                # Two axes at once is not one and then the other.
                least = config.both_cos if "+" in step.axis else config.join_cos
                if any(float(np.dot(m.axis, axis)) < least for m in members):
                    continue
                if step.axis in ("pitch", "roll") and not _one_axis(
                    step, members, group, axis, config
                ):
                    continue
                if step.axis == "lens" and (
                    any(int(np.argmax(np.abs(m.axis))) == 0 for m in members)
                    or (step.where == "rolled" and _flicked(step, members, axis, config))
                ):
                    continue
                misfit = _axis_misfit(axis, PROFILES[step.axis], config)
                if misfit is None:
                    continue
                half = step.degrees == 180 and step.axis in ("pitch", "roll")
                loose = config.over_tol if half and _turned_over(step, group) else 1.0
                axis_err = misfit / (self.axis_tol * scale * loose)
            over = size - step.degrees
            tol = step.tol if step.exact else step.tol * scale * self.slack
            tol = _angle_tolerance(step, group, over, self.picture, tol, config)
            angle_err = (0.0 if step.more and over > 0 else over) / tol
            duration = group.end - group.start
            ok = (
                abs(angle_err) <= 1.0
                and axis_err <= 1.0
                and step.seconds[0] <= duration <= step.seconds[1]
                and step.min_rate <= size / max(duration, 1e-6) <= step.max_mean
                # Its biggest part says how fast it was, not a tilt that ran into it.
                and step.min_peak <= max(members, key=_size).peak <= step.max_rate
                and _sign_ok(step, group.vector, done)
                and _push_ok(step, group, self.carried(start, end), config)
                and _where_ok(step, group, config)
            )
            if not ok:
                continue
            step_cost = config.step_weight * (angle_err**2 + axis_err**2)
            text = " ".join(
                f"{name} {group.vector[i]:+.0f}"
                for i, name in enumerate(("pitch", "yaw", "roll"))
                if abs(axis[i]) >= 0.25
            )
            self._step(
                trick,
                number + 1,
                end + 1,
                end,
                cost + step_cost + config.slop_cost * skipped,
                [*done, (step, group.vector)],
                (*words, text),
                scale,
                out,
            )

    def _held(self, step: Step, stroke: Stroke) -> bool:
        """Whether a turn inside a held pause only trims it: a quad flying backwards upside
        down pitches a little to stay there."""
        most = max(stroke.up_start, stroke.up_mid, stroke.up_end)
        return (
            step.where == "inverted"
            and stroke.degrees <= self.config.trim_deg
            and most <= -self.config.pause_upright
        )

    def _pause(
        self,
        trick: TrickDef,
        number: int,
        next_index: int,
        last: int,
        cost: float,
        done: list[tuple[Step, np.ndarray]],
        words: tuple[str, ...],
        scale: float,
        out: list[tuple[float, int, tuple[str, ...]]],
    ) -> None:
        step, strokes, config = trick.steps[number], self.strokes, self.config
        start = next_index
        while start < len(strokes) and (self.small(start) or self._held(step, strokes[start])):
            start += 1
        if start >= len(strokes) or last < 0:
            return
        held_from, held_to = strokes[last].end, strokes[start].start
        held = held_to - held_from
        if not step.seconds[0] <= held <= step.seconds[1]:
            return
        if step.where != "any":
            upright = _pause_attitude(self.track, held_from, held_to)
            if not math.isfinite(upright):
                upright = (strokes[last].up_end + strokes[start].up_start) / 2.0
            if not math.isfinite(upright):
                if not step.soft:
                    return
            else:
                wanted = -1.0 if step.where == "inverted" else 1.0
                if wanted * upright < config.pause_upright:
                    return
        if number + 1 == len(trick.steps):  # held at the end: what follows is another trick
            out.append((cost, last, (*words, f"pause {held:.2f}s")))
            return
        # The turn after the pause is not held to the trick's gap (``last`` -1).
        self._step(
            trick,
            number + 1,
            start,
            -1,
            cost,
            [*done, (step, np.zeros(3))],
            (*words, f"pause {held:.2f}s"),
            scale,
            out,
        )


def _clean(
    trick: TrickDef,
    strokes: Sequence[Stroke],
    first: int,
    last: int,
    track: Track | None,
    config: DecodeConfig,
) -> bool:
    if not trick.clean:
        return True
    ends = [strokes[first].up_start, strokes[last].up_end]
    if track is not None:
        # A tilt into the trick or out of it may be a stroke of its own. But a half turn that
        # leaves it upside down is no tilt: what lies before that, or after, does not count.
        reach = config.clean_reach_s
        begun, over = strokes[first].start - reach, strokes[last].end + reach
        least = config.half[0]
        if ends[0] <= config.over_low:
            begun = max([begun, *(s.end for s in strokes[:first] if s.degrees >= least)])
        if ends[1] <= config.over_low:
            over = min([over, *(s.start for s in strokes[last + 1 :] if s.degrees >= least)])
        a, b = track.index(strokes[first].start), track.index(strokes[last].end)
        for k, span in enumerate(
            (
                slice(max(0, min(a, track.index(begun))), a + 1),
                slice(max(0, b - 1), max(b, track.index(over))),
            )
        ):
            near = track.upright[span]
            if np.isfinite(near).any():
                ends[k] = float(np.nanmax(near))
    return all(not math.isfinite(v) or v >= config.clean_upright for v in ends)


def _alone(strokes: Sequence[Stroke], first: int, last: int, config: DecodeConfig) -> bool:
    """Whether no other half turn runs straight into these strokes or out of them."""
    before = [s for s in strokes[:first] if strokes[first].start - s.end <= config.joined_s]
    after = [s for s in strokes[last + 1 :] if s.start - strokes[last].end <= config.joined_s]
    least, most = config.half
    return not any(least <= s.degrees <= most for s in (*before, *after))


def _runs_on(strokes: Sequence[Stroke], last: int, config: DecodeConfig) -> bool:
    """Whether another big turn the same way runs straight on from stroke ``last``."""
    if last + 1 >= len(strokes):
        return False
    here, after = strokes[last], strokes[last + 1]
    same = float(np.dot(here.axis, after.axis)) >= config.join_cos
    soon = after.start - here.end <= config.joined_s
    return same and soon and after.degrees >= config.runs_on


def _heads(trick: TrickDef, change: float, config: DecodeConfig) -> bool:
    if trick.heading == "same" and math.isfinite(change):
        return change <= config.same_heading
    if trick.heading == "back" and math.isfinite(change):
        return change >= config.back_heading
    return True


def _dropped(
    trick: TrickDef, track: Track | None, first: Stroke, last: Stroke, config: DecodeConfig
) -> bool:
    if track is None:
        return not trick.height_known
    rise = track.rise(first.start, last.end)
    guessed = track.source == "gyro"
    if math.isfinite(rise) and not (guessed and trick.height_read):
        return rise <= -config.drop_m
    upwards = float(track.flown(first.start, last.end)[2])
    if upwards <= -config.flown_down:
        return True
    most = config.flown_climb if trick.height_read else config.flown_up
    return not trick.height_known and not upwards >= most


def _closing(track: Track | None, first: Stroke, last: Stroke) -> float:
    return math.nan if track is None else track.closing_in(first.start, last.end)


# The whole flight -----------------------------------------------------------------------


def decode(
    strokes: Sequence[Stroke],
    track: Track | None = None,
    *,
    tricks: Sequence[TrickDef] = TRICKS,
    config: DecodeConfig | None = None,
    points: Callable[[str], int] = default_points,
) -> Reading:
    """The best chain of tricks for the flight's ``strokes``."""
    config = config or DecodeConfig()
    count = len(strokes)
    fitter = _Fitter(strokes, track, config, points)
    best = [math.inf] * (count + 1)
    best[0] = 0.0
    choice: list[tuple[int, Read | None]] = [(0, None)] * (count + 1)
    matches: list[list[tuple[TrickDef, float, int, tuple[str, ...]]]] = [[] for _ in range(count)]
    turned: dict[tuple[int, int], float] = {}

    def heading_change(first: int, last: int) -> float:
        if track is None:
            return math.nan
        if (first, last) not in turned:
            turned[first, last] = track.heading_change(strokes[first].start, strokes[last].end)
        return turned[first, last]

    for first in range(count):
        for trick in tricks:
            for cost, last, words in fitter.fit(trick, first):
                if last - first + 1 > config.max_strokes:
                    continue
                if strokes[last].end - strokes[first].start > config.max_seconds:
                    continue
                if not _clean(trick, strokes, first, last, track, config):
                    continue
                if strokes[last].end - strokes[first].start > trick.max_s:
                    continue
                if trick.level_start and strokes[first].up_start < config.level_start:
                    continue
                if trick.level_end and strokes[last].up_end < config.level_end:
                    continue
                pitched = sum(s.vector[0] for s in strokes[first : last + 1])
                if abs(pitched) < trick.pitches:
                    continue
                if trick.alone and not _alone(strokes, first, last, config):
                    continue
                if trick.backwards and not _closing(track, strokes[first], strokes[last]) <= (
                    config.receding
                ):
                    continue
                if trick.flies_out and _runs_on(strokes, last, config):
                    continue
                if trick.drops and not _dropped(
                    trick, track, strokes[first], strokes[last], config
                ):
                    continue
                if not _heads(trick, heading_change(first, last), config):
                    continue
                matches[first].append((trick, cost, last, words))
    for i in range(count):
        if not math.isfinite(best[i]):
            continue
        stroke = strokes[i]
        alone = best[i] + config.unexplained * stroke.degrees / 360.0
        if alone < best[i + 1]:
            best[i + 1], choice[i + 1] = alone, (i, None)
        for trick, cost, last, words in matches[i]:
            total = best[i] + cost + config.trick_cost
            if total < best[last + 1]:
                fit = 1.0 - min(1.0, cost / (config.step_weight * 2 * len(trick.steps)))
                read = Read(
                    trick.name,
                    strokes[i].start,
                    strokes[last].end,
                    tuple(range(i, last + 1)),
                    round(fit, 3),
                    words,
                )
                best[last + 1], choice[last + 1] = total, (i, read)
    found: list[Read] = []
    loose: list[int] = []
    at = count
    while at > 0:
        before, picked = choice[at]
        if picked is not None:
            found.append(picked)
        elif strokes[before].degrees >= 270:
            loose.append(before)
        at = before
    return Reading(tuple(found[::-1]), tuple(strokes), tuple(loose[::-1]))
