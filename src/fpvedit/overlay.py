"""The combo score drawn over a flight: an ASS subtitle script that FFmpeg's ``ass`` filter
(libass, in the bundled FFmpeg) burns into the picture, so no new dependency.

Everything sits in one panel down a side of the picture, like a sports broadcast's graphics,
placed where it covers none of the recording's OSD items (`_panel_at`; the bursts and washes
are cut round them too): the flight score in the clearest corner, and a banner in the
streak's colour with the streak word (GOOD, GREAT, AWESOME, PERFECT, INSANE, UNREAL), which
slides in and changes as each trick lands; under it on tinted glass the combo's running
points and multiplier ("1,370  x5") and its last few tricks with what each added, newest on
top. When a combo ends, the banner shows its final word over its points, then fades, and the
score counts up. A lone trick gets no banner until it ends and says JUST ONE in grey.

The tiers sweep round the colour wheel, cyan through blue, violet and magenta to orange
and gold, so neighbouring colours always go together and the streak visibly heats up.
Each trick lands with its own burst of embers from the panel (an arc
for flips, a spinning ring for rolls, side streaks for yaw spins, a loop, a spiral...),
bigger the higher the streak; a new tier washes the picture with its colour, and from
PERFECT up the picture's edges burn with a shimmering heat glow (`heat_filter`). Words use
a squared, extended italic like HD goggle OSD fonts. The placement is seeded, so the same
flight always draws the same overlay. The script is drawn on the recording's own picture
before it is scaled (`render.build_filter_graph`), so the panel stays inside a 4:3
picture and is as soft as the footage around it.
"""

from __future__ import annotations

import functools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fpvedit.combo import (
    BAIL_COLOUR,
    LONE_COLOUR,
    Combo,
    ComboRun,
    Trick,
    multiplier_of,
    tier_of,
    title,
    word_for,
)

# The squared, extended lettering of the HD goggle OSD fonts pilots load (most are
# Eurostile/Conthrax-style), leaning forward like sports graphics: Saira at its widest
# and ExtraBold, italic (app/fonts/SairaWide-ExtraBoldItalic.ttf, SIL Open Font License).
FONT = "Saira Wide Italic"
FONTS = Path(__file__).parent / "app" / "fonts"


@dataclass(frozen=True)
class OverlayConfig:
    name_hold_s: float = 1.1  # a trick's name shows this long after it lands
    tally_hold_s: float = 1.2  # the points and tally stay this long after a combo ends
    result_delay_s: float = 0.3  # the rating word shows in the corner this long after
    result_hold_s: float = 2.8  # ... and fades out over this long
    count_steps: int = 12  # the flight total rolls up in this many steps
    # The script's own canvas, the picture's shape; libass scales it to the picture.
    width: int = 1920
    height: int = 1080
    # The picture inside the canvas (x, y, width, height), when black bars surround it;
    # nothing is drawn outside it.
    area: tuple[int, int, int, int] | None = None
    # The recording's OSD items (left, top, width, height as shares of the picture), which
    # the panel and the score keep clear of (`pipeline.osd_items`).
    osd: tuple[tuple[float, float, float, float], ...] = ()

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.area or (0, 0, self.width, self.height)


VERTICAL = OverlayConfig(width=1080, height=1920)


def canvas_for(width: int, height: int) -> OverlayConfig:
    """The canvas for a picture of ``width`` x ``height`` square pixels: 1080 high, as
    wide as the picture's shape."""
    return OverlayConfig(width=max(1, round(1080 * width / max(1, height))), height=1080)


def _time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centis = round(seconds * 100)
    hours, rest = divmod(centis, 360_000)
    minutes, rest = divmod(rest, 6_000)
    secs, centis = divmod(rest, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _colour(rgb: str, alpha: int = 0) -> str:
    """ASS colour (&HAABBGGRR) from RRGGBB."""
    return f"&H{alpha:02X}{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _points(value: int) -> str:
    return f"{value:,}"


# Name, then everything after the font: size, colours (primary, secondary, outline, shadow),
# bold, italic, underline, strike, scale x/y, spacing, angle, border style, outline, shadow,
# alignment, margins (left, right, vertical), encoding.
STYLES = (
    (
        "Trick",
        "76,&H00FFFFFF,&H00FFFFFF,&H00240E12,&H80240E12,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
    ),
    (
        "Banner",
        "62,&H00FFFFFF,&H00FFFFFF,&H00240E12,&H80240E12,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
    ),
    (
        "Points",
        "72,&H00FFFFFF,&H00FFFFFF,&H00240E12,&H80240E12,0,0,0,0,100,100,0,0,1,4,2,7,0,0,0,1",
    ),
    (
        "Row",
        "48,&H00FFFFFF,&H00FFFFFF,&H00240E12,&H80240E12,0,0,0,0,100,100,0,0,1,3,1,7,0,0,0,1",
    ),
    (
        "Score",
        "46,&H00FFFFFF,&H00FFFFFF,&H00240E12,&H80240E12,0,0,0,0,100,100,0,0,1,3,1,7,0,0,0,1",
    ),
    (  # the score on a near-solid box, when no corner is clear of the OSD
        "ScoreShade",
        "46,&H00FFFFFF,&H00FFFFFF,&H102E1214,&H102E1214,0,0,0,0,100,100,0,0,3,8,0,7,0,0,0,1",
    ),
)
STYLE_FIELDS = ", ".join(
    (
        "Name",
        "Fontname",
        "Fontsize",
        "PrimaryColour",
        "SecondaryColour",
        "OutlineColour",
        "BackColour",
        "Bold",
        "Italic",
        "Underline",
        "StrikeOut",
        "ScaleX",
        "ScaleY",
        "Spacing",
        "Angle",
        "BorderStyle",
        "Outline",
        "Shadow",
        "Alignment",
        "MarginL",
        "MarginR",
        "MarginV",
        "Encoding",
    )
)
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: {fields}
{styles}

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

SOFT = r"\blur0.7"  # as soft as the footage, not crisper than it
INK = "120E24"  # the outline round every word and the banner's word: a deep indigo
PANEL = "14122E"  # the dark glass behind the panel
PANEL_ALPHA = 0x28  # how see-through it is (0 solid, 255 clear)
TINT = 0.25  # how much of the streak's colour tints the glass
GOLD = "FFD23F"  # the flight total
PAD = 40  # the panel's words start this far in from the picture's left edge
BANNER_W = 600  # the banner's and panel's width
BANNER_H = 84
BANNER_LEAN = 28  # the banner's right end leans forward like the lettering
BANNER_SIZE = 62  # the banner word's font size, a little bigger each tier
POINTS_H = 84  # the combo points' line
ROW_H = 58  # one trick's line
PANEL_ROWS = 4  # the panel lists the last this many tricks
STRIPE = 8  # the coloured stripe down the panel's left edge
SLIDE_MS = 150  # how long things take to slide in
SCORE_LAYER = 12
OSD_MARGIN = 10  # the panel and score keep this far from any OSD item
PLACE_STEP = 12  # the panel's heights tried, this far apart
SHADE_ALPHA = 0x10  # the glass when the panel cannot avoid the OSD: near solid
SCORE_W, SCORE_H = 380, 56  # the room the flight score takes
SCORE_MARGIN = 26  # the score's distance from the picture's top or bottom edge
HEAT_TIER = 3  # the picture burns at the edges from this tier (PERFECT) up
HEAT_SCALE = 8  # the heat is worked out on a frame this many times smaller
EMBER_K = 0.5523  # bezier handle for a circle


@dataclass(frozen=True)
class Event:
    layer: int
    start: float  # seconds on the flight's own timeline
    end: float
    style: str
    text: str


def _clip(config: OverlayConfig) -> str:
    x, y, width, height = config.box
    return rf"\clip({x},{y},{x + width},{y + height})"


CLEAR_CELL = 8  # the OSD holes in `_clear` are cut on a grid this many pixels square


@functools.lru_cache(maxsize=64)
def _clear(config: OverlayConfig) -> str:
    """A clip to the picture with a hole round each OSD item, for the bursts and washes
    that cross the picture, so nothing is ever drawn over the OSD. The holes are cut
    from a grid as rows of cells that never overlap, so they stay holes however libass
    fills the shape."""
    if not config.osd:
        return _clip(config)
    x, y, width, height = config.box
    columns, rows = -(-width // CLEAR_CELL), -(-height // CLEAR_CELL)
    taken = np.zeros((rows, columns), dtype=bool)
    for left, top, right, bottom in _osd_rects(config):
        a, b = max(0, int((left - x) // CLEAR_CELL)), max(0, int((top - y) // CLEAR_CELL))
        c = min(columns, int(-(-(right - x) // CLEAR_CELL)))
        d = min(rows, int(-(-(bottom - y) // CLEAR_CELL)))
        taken[b:d, a:c] = True
    # The picture clockwise, then each run of taken cells anticlockwise.
    shape = [f"m {x} {y} l {x + width} {y} l {x + width} {y + height} l {x} {y + height}"]
    for row in range(rows):
        cells = np.flatnonzero(np.diff(np.concatenate(([0], taken[row].astype(np.int8), [0]))))
        top, bottom = y + row * CLEAR_CELL, min(y + height, y + (row + 1) * CLEAR_CELL)
        for start, end in zip(cells[::2], cells[1::2], strict=True):
            left, right = x + int(start) * CLEAR_CELL, min(x + width, x + int(end) * CLEAR_CELL)
            shape.append(f"m {left} {top} l {left} {bottom} l {right} {bottom} l {right} {top}")
    return rf"\clip({' '.join(shape)})"


def _inside(x: float, y: float, config: OverlayConfig) -> tuple[int, int]:
    """(x, y) moved into the picture, so nothing is placed outside it."""
    left, top, width, height = config.box
    return (
        round(min(max(x, left), left + width)),
        round(min(max(y, top), top + height)),
    )


def _circle(radius: float) -> str:
    """An ASS drawing of a circle about (0, 0)."""
    r, k = round(radius, 1), round(radius * EMBER_K, 1)
    return (
        f"m {r} 0 b {r} {k} {k} {r} 0 {r} b {-k} {r} {-r} {k} {-r} 0 "
        f"b {-r} {-k} {-k} {-r} 0 {-r} b {k} {-r} {r} {-k} {r} 0"
    )


def _ring(radius: float, thick: float) -> str:
    """A circle outline: an outer circle and an inner one drawn the other way round."""
    inner = radius - thick
    r, k = round(inner, 1), round(inner * EMBER_K, 1)
    backwards = (
        f"m {r} 0 b {r} {-k} {k} {-r} 0 {-r} b {-k} {-r} {-r} {-k} {-r} 0 "
        f"b {-r} {k} {-k} {r} 0 {r} b {k} {r} {r} {k} {r} 0"
    )
    return f"{_circle(radius)} {backwards}"


def _flame(width: float, height: float) -> str:
    """A flame tongue, its base on (0, height) and its tip at (0, 0)."""
    w, h = round(width), round(height)
    return (
        f"m 0 {h} b {-w} {h} {-w} {round(h * 0.55)} {round(-w * 0.35)} {round(h * 0.32)} "
        f"b {round(-w * 0.12)} {round(h * 0.15)} 0 0 0 0 "
        f"b 0 0 {round(w * 0.12)} {round(h * 0.15)} {round(w * 0.35)} {round(h * 0.32)} "
        f"b {w} {round(h * 0.55)} {w} {h} 0 {h}"
    )


def _ember(
    at: float,
    start: tuple[float, float],
    end: tuple[float, float],
    size: float,
    life_ms: int,
    colour: str,
    config: OverlayConfig,
) -> Event:
    """A glowing ember drifting from ``start`` to ``end`` and burning out."""
    x0, y0 = _inside(*start, config)
    x1, y1 = _inside(*end, config)
    tags = (
        rf"\an7\move({x0},{y0},{x1},{y1},0,{life_ms}){_clear(config)}\bord0\shad0"
        rf"\blur{max(1.0, size / 3):.1f}\1c{_colour(colour)}\fad(0,{life_ms * 2 // 3})"
        rf"\t(0,{life_ms},\fscx40\fscy40)\p1"
    )
    return Event(6, at, at + life_ms / 1000, "Trick", f"{{{tags}}}{_circle(size)}")


def _orbit(
    at: float,
    centre: tuple[float, float],
    radius: float,
    angle: float,
    turn: float,
    size: float,
    life_ms: int,
    colour: str,
    config: OverlayConfig,
) -> Event:
    """An ember going ``turn`` degrees round ``centre`` from ``angle`` (degrees)."""
    cx, cy = _inside(*centre, config)
    x, y = _inside(
        cx + radius * math.cos(math.radians(angle)),
        cy - radius * math.sin(math.radians(angle)),
        config,
    )
    tags = (
        rf"\an7\org({cx},{cy})\pos({x},{y}){_clear(config)}\bord0\shad0"
        rf"\blur{max(1.0, size / 3):.1f}\1c{_colour(colour)}\fad(60,{life_ms // 2})"
        rf"\t(0,{life_ms},\frz{turn:g})\p1"
    )
    return Event(6, at, at + life_ms / 1000, "Trick", f"{{{tags}}}{_circle(size)}")


def family(name: str) -> str:
    """Which landing effect a trick gets, from its name."""
    base = name.lower()
    if "trippy" in base:
        return "trippy"
    if "tornado" in base:
        return "tornado"
    if "tic-toc" in base:
        return "tic-toc"
    if "power loop" in base or "immelmann" in base:
        return "loop"
    if "split-s" in base:
        return "split"
    if any(w in base for w in ("rodeo", "hurricane", "makita", "inverted yaw", "laser", "rubix")):
        return "twist"
    if "yaw" in base or "shove" in base:
        return "yaw"
    if "roll" in base or "corkscrew" in base:
        return "roll"
    return "flip"


def _landing(
    at: float, name: str, tier: int, centre: tuple[int, int], colour: str, config: OverlayConfig
) -> list[Event]:
    """The burst as a trick lands, shaped like the trick and bigger the higher the tier:
    flips throw embers in an arc over or under the name, rolls spin a ring of them round
    it, yaw spins shoot streaks sideways, a power loop draws a loop, a tic-toc ticks from
    side to side, trippy spins and tornado dives spiral, a split-S makes an S, and tricks
    on two axes spin and streak at once."""
    rng = random.Random(f"{at:.3f}{name}")  # noqa: S311 (placement, not security)
    level = max(0, tier + 1)  # 0 for a lone trick
    count = 6 + 4 * level
    reach = 1.0 + 0.18 * level
    size = 5.0 + 1.2 * level
    x, y = centre
    kind = family(name)
    events: list[Event] = []
    hot = (colour, GOLD, "FFFFFF")
    if kind == "flip":
        up = -1 if "front" in name.lower() else 1
        for k in range(count):
            side = -1 if k % 2 else 1
            spread = rng.uniform(0.3, 1.0)
            dx = side * spread * 420 * reach
            dy = -up * (1 - spread) * 260 * reach - up * 40
            events.append(
                _ember(
                    at + rng.uniform(0, 0.08),
                    (x + side * rng.uniform(0, 60), y - 40),
                    (x + dx, y - 40 + dy + rng.uniform(40, 140)),
                    size * rng.uniform(0.6, 1.2),
                    rng.randint(420, 760),
                    rng.choice(hot),
                    config,
                )
            )
    elif kind in ("roll", "twist", "trippy", "tornado"):
        way = 1 if kind != "tornado" else -1
        turns = 1.0 if kind == "roll" else 1.5
        for k in range(count):
            angle = 360 * k / count
            radius = (230 if kind == "roll" else 160 + 120 * k / count) * reach
            events.append(
                _orbit(
                    at + (0.02 * k if kind in ("trippy", "tornado") else 0.0),
                    (x, y - 40 + (60 if kind == "tornado" else 0)),
                    radius,
                    angle,
                    way * 360 * turns,
                    size * rng.uniform(0.7, 1.2),
                    rng.randint(520, 820),
                    rng.choice(hot),
                    config,
                )
            )
    if kind in ("yaw", "twist"):
        for k in range(count // 2 + 2):
            side = -1 if k % 2 else 1
            row = y - 90 + rng.uniform(0, 110)
            length = rng.uniform(160, 380) * reach
            x0 = x + side * rng.uniform(120, 260)
            x1, y1 = _inside(x0 + side * length * 2.2, row, config)
            x0i, y0i = _inside(x0, row, config)
            streak = f"m 0 0 l {round(length)} 0 l {round(length)} 3 l 0 5"
            flip = r"\fry180" if side < 0 else ""
            tags = (
                rf"\an4\move({x0i},{y0i},{x1},{y1},0,300){_clear(config)}{flip}\bord0\shad0"
                rf"\blur2\1c{_colour(rng.choice(hot))}\fad(0,220)\p1"
            )
            events.append(Event(6, at, at + 0.32, "Trick", f"{{{tags}}}{streak}"))
    if kind == "loop":
        radius = 170 * reach
        cx, cy = _inside(x, y - 40, config)
        tags = (
            rf"\an5\pos({cx},{cy}){_clear(config)}\bord0\shad0\blur4\1c{_colour(colour)}"
            r"\fscx20\fscy20\t(0,380,\fscx130\fscy130)\fad(0,320)\p1"
        )
        events.append(Event(5, at, at + 0.7, "Trick", f"{{{tags}}}{_ring(radius, 10)}"))
        for k in range(count):
            events.append(
                _orbit(
                    at, (x, y - 40), radius, 270, -360 * (k + 1) / count, size, 600, GOLD, config
                )
            )
    if kind == "tic-toc":
        for k in range(min(6, 2 + level)):
            side = -1 if k % 2 else 1
            for j in range(3):
                events.append(
                    _ember(
                        at + 0.12 * k,
                        (x + side * 220, y - 50),
                        (x + side * (260 + 60 * j), y - 140 - 40 * j),
                        size,
                        380,
                        rng.choice(hot),
                        config,
                    )
                )
    if kind == "split":
        for k in range(count):
            half = -1 if k < count // 2 else 1
            events.append(
                _orbit(
                    at + 0.15 * (half > 0),
                    (x + half * 130, y - 40),
                    130 * reach,
                    90 if half < 0 else 270,
                    half * 180 * (k % (count // 2) + 1) / (count // 2),
                    size,
                    520,
                    rng.choice(hot),
                    config,
                )
            )
    return events


def heat_filter(spans: Sequence[tuple[float, float, int]], box: tuple[float, ...]) -> str:
    """The filters (to come just before the ``ass`` one, each part ending in a comma) that
    make the picture burn at the edges while a big streak lasts: a shimmering glow in the
    streak's warm colours, rising up the bottom and sides of the picture like heat haze.

    It is made by FFmpeg from moving noise on a small copy of the frame and scaled back up,
    so it is soft and alive rather than drawn shapes. ``spans`` are (start, end, tier) on
    the video's own timeline; ``box`` is the picture's place in the frame as shares of its
    width and height (left, top, width, height). Empty when there is nothing to burn."""
    spans = [(a, b, tier) for a, b, tier in spans if tier >= HEAT_TIER and b > a]
    if not spans:
        return ""
    # How hot it is at time T: rises over 0.4 s, dies over 0.6 s, stronger per tier.
    heat = "+".join(
        f"between(T,{a:.3f},{b:.3f})*{0.55 + 0.22 * (tier - HEAT_TIER):.2f}"
        f"*min(1,(T-{a:.3f})/0.4)*min(1,({b:.3f}-T)/0.6)"
        for a, b, tier in spans
    )
    left, top, width, height = box
    u = f"((X/W-{left:.4f})/{width:.4f})"  # across the picture, 0 to 1
    v = f"((Y/H-{top:.4f})/{height:.4f})"  # down the picture, 0 to 1
    inside = f"between({u},0,1)*between({v},0,1)"
    # Strongest along the bottom, then the sides, fading towards the middle.
    edge = f"max(pow({v},7),0.7*pow(abs({u}-0.5)*2,9))"
    # Two layers of slow waves moving upwards, multiplied: a soft, shifting shimmer.
    wave = (
        f"(0.55+0.45*sin({u}*17+sin({v}*9+T*2.3)*2.2-T*1.1)"
        f"*sin({v}*13+T*5.2+sin({u}*11-T*1.7)*1.6))"
    )
    level = f"({inside}*{edge}*(0.35+0.9*{wave})*({heat}))"

    def ramp(gain: float, cut: float, top: float = 1.0) -> str:
        """A colour channel (or the alpha) from the heat in ``val``, 0 to 255."""
        return f"'clip(val*{gain}-{cut * 255:.0f},0,{top * 255:.0f})'"

    enable = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b, _ in spans)
    # The heat is worked out once, as grey, then coloured gold to deep red and made the
    # see-through mask: cheaper than working out each colour from the waves.
    return (
        "split[heatbase][heatsrc];"
        f"[heatsrc]scale=iw/{HEAT_SCALE}:ih/{HEAT_SCALE}:flags=fast_bilinear,format=gray,"
        f"geq=lum='255*clip({level},0,1)':enable='{enable}',"
        f"gblur=sigma=1.2:enable='{enable}',split[heatlevel][heatmask];"
        f"[heatlevel]format=rgb24,lutrgb=r={ramp(2.6, 0)}:g={ramp(2.0, 0.7)}:b={ramp(2.5, 2.0)}"
        "[heatcolour];"
        f"[heatmask]lut=c0={ramp(1.6, 0.08, 0.75)}[heatalpha];"
        "[heatcolour][heatalpha]alphamerge,"
        f"scale=iw*{HEAT_SCALE}+{HEAT_SCALE}:ih*{HEAT_SCALE}+{HEAT_SCALE}:flags=bilinear[heat];"
        f"[heatbase][heat]overlay=0:0:format=auto:enable='{enable}',"
    )


HEAT_LINE = "; heat"  # an ASS comment: libass skips it, `ass_filter` reads it


def _flash(at: float, colour: str, strength: int, config: OverlayConfig) -> Event:
    """A quick wash of the streak's colour over the picture as it goes up a tier, round
    the OSD."""
    x, y, width, height = config.box
    alpha = max(0x90, 0xE0 - 0x18 * strength)
    tags = (
        rf"\an7\pos({x},{y}){_clear(config)}\bord0\shad0\1c{_colour(colour)}\1a&H{alpha:02X}&"
        r"\t(0,220,\1a&HFF&)\p1"
    )
    box = f"m 0 0 l {width} 0 l {width} {height} l 0 {height}"
    return Event(0, at, at + 0.24, "Trick", f"{{{tags}}}{box}")


def _shake(multiplier: int) -> str:
    """The points shake harder the higher the multiplier."""
    if multiplier < 3:
        return ""
    angle = min(6, multiplier - 1)
    steps = ((0, angle), (50, -angle), (100, angle / 2), (150, 0))
    return "".join(rf"\t({t},{t + 50},\frz{a:g})" for t, a in steps)


@dataclass(frozen=True)
class Panel:
    """Where the panel's parts go, in the script's own pixels. The panel hugs the
    picture's left or right edge, at the height where it covers no OSD item."""

    left: int  # the panel's left edge
    text: int  # where the words start
    width: int  # the banner's and the panel's width
    right: bool  # the panel hugs the picture's right edge
    banner: int  # the banner's top
    points: int  # the combo points' top
    rows: int  # the first trick row's top
    score: tuple[int, int, int]  # the flight score's alignment (\an) and place
    shade: bool  # no clear spot: the glass is near solid so the OSD under it stays quiet
    score_shade: bool = False

    @property
    def edge(self) -> int:
        """The picture edge the panel slides in from."""
        return self.left + self.width if self.right else self.left


Rect = tuple[float, float, float, float]  # left, top, right, bottom


def _osd_rects(config: OverlayConfig) -> list[Rect]:
    """The OSD items in the script's pixels, grown by `OSD_MARGIN`."""
    x, y, width, height = config.box
    return [
        (
            x + a * width - OSD_MARGIN,
            y + b * height - OSD_MARGIN,
            x + (a + w) * width + OSD_MARGIN,
            y + (b + h) * height + OSD_MARGIN,
        )
        for a, b, w, h in config.osd
    ]


def _covered(rect: Rect, rects: Sequence[Rect]) -> float:
    """How much of ``rects`` (in square pixels) ``rect`` covers."""
    left, top, right, bottom = rect
    return sum(
        max(0.0, min(right, r) - max(left, a)) * max(0.0, min(bottom, b) - max(top, t))
        for a, t, r, b in rects
    )


@functools.lru_cache(maxsize=64)
def _panel_at(config: OverlayConfig) -> Panel:
    """The panel's place: on the left or right edge, at the height where it covers the
    least of the recording's OSD (`OverlayConfig.osd`), nearest the middle of the left
    edge when several are clear. The flight score takes the clear corner nearest it."""
    x, y, width, height = config.box
    panel_w = min(BANNER_W, width - 2 * PAD)
    panel_h = BANNER_H + 10 + POINTS_H + ROW_H * PANEL_ROWS + 12
    osd = _osd_rects(config)
    preferred = y + round(height * 0.40)
    lowest = y + height - panel_h - round(height * 0.03)
    tops = range(y + round(height * 0.10), max(y + round(height * 0.10), lowest) + 1, PLACE_STEP)
    placements = (
        (left, top, right)
        for right in (False, True)
        for left in (x + width - panel_w if right else x,)
        for top in tops
    )
    cost, _, _, right, top = min(
        (_covered((a, t, a + panel_w, t + panel_h), osd), int(r), abs(t - preferred), r, t)
        for a, t, r in placements
    )
    left = x + width - panel_w if right else x
    panel = (left, top, left + panel_w, top + panel_h)
    # The flight score: the clear corner, on the panel's side first, top before bottom.
    corners: list[tuple[float, int, int, int, int]] = []
    for at_right in (right, not right):
        for at_bottom in (False, True):
            sx = x + width - PAD if at_right else x + PAD
            sy = y + height - SCORE_MARGIN if at_bottom else y + SCORE_MARGIN
            align = (3 if at_right else 1) if at_bottom else (9 if at_right else 7)
            rect = (
                sx - SCORE_W if at_right else sx,
                sy - SCORE_H if at_bottom else sy,
                sx if at_right else sx + SCORE_W,
                sy if at_bottom else sy + SCORE_H,
            )
            corners.append((_covered(rect, [*osd, panel]), len(corners), align, sx, sy))
    score_cost, _, align, sx, sy = min(corners)
    return Panel(
        left=left,
        text=left + PAD,
        width=panel_w,
        right=right,
        banner=top,
        points=top + BANNER_H + 10,
        rows=top + BANNER_H + 10 + POINTS_H,
        score=(align, sx, sy),
        shade=cost > 0,
        score_shade=score_cost > 0,
    )


def _mix(rgb: str, other: str, share: float) -> str:
    """``rgb`` with ``share`` of ``other`` mixed in."""
    return "".join(
        f"{round(int(rgb[i : i + 2], 16) * (1 - share) + int(other[i : i + 2], 16) * share):02X}"
        for i in (0, 2, 4)
    )


def _box(width: float, height: float, lean: float = 0.0, flip: bool = False) -> str:
    """An ASS drawing of a box ``width`` x ``height``, its right side leaning in by
    ``lean`` (its left side, when ``flip``)."""
    if flip:
        return f"m {lean:g} 0 l {width:g} 0 l {width:g} {height:g} l 0 {height:g}"
    return f"m 0 0 l {width:g} 0 l {width - lean:g} {height:g} l 0 {height:g}"


def _slide(panel: Panel, at: tuple[int, int], shift: int, config: OverlayConfig) -> str:
    """Tags that slide something in from the panel's picture edge to ``at``."""
    x, y = at
    start = x + shift if panel.right else x - shift
    return rf"\move({start},{y},{x},{y},0,{SLIDE_MS}){_clip(config)}"


def _panel(
    span: tuple[float, float],
    landed: Sequence[Trick],
    values: Sequence[int],
    head: tuple[str, str, int],
    points: str,
    multiplier: int,
    news: bool,
    config: OverlayConfig,
    bailed: bool = False,
) -> list[Event]:
    """The panel down the picture's side, for ``span``: the streak's banner (``head`` is
    its word, colour and tier; no banner below tier 0), the combo's points and
    multiplier, and the last few tricks with what each added, newest on top. With
    ``news`` the newest trick slides in and the points bump, as it lands."""
    start, until = span
    word, colour, tier = head
    panel = _panel_at(config)
    events: list[Event] = []
    shown = list(zip(landed, values, strict=True))[-PANEL_ROWS:][::-1]
    bottom = panel.rows + ROW_H * len(shown) + 12
    accent = _colour(colour if tier >= 0 or word else LONE_COLOUR)
    # The dark glass behind the points and the rows, with a stripe of the streak's colour
    # down the edge it hugs.
    alpha = SHADE_ALPHA if panel.shade else PANEL_ALPHA
    glass_w = panel.width - BANNER_LEAN
    glass_x = panel.left + BANNER_LEAN if panel.right else panel.left
    tall = bottom - panel.points + 6
    glass = (
        rf"{{\an7\pos({glass_x},{panel.points - 6}){_clip(config)}\bord0\shad0"
        rf"\1c{_colour(_mix(PANEL, colour, TINT))}\1a&H{alpha:02X}&\p1}}" + _box(glass_w, tall)
    )
    stripe_x = panel.left + panel.width - STRIPE if panel.right else panel.left
    stripe = (
        rf"{{\an7\pos({stripe_x},{panel.points - 6}){_clip(config)}\bord0\shad0\1c{accent}\p1}}"
        + _box(STRIPE, tall)
    )
    events += [Event(2, start, until, "Row", glass), Event(3, start, until, "Row", stripe)]
    if word:
        # The banner: a block of the streak's colour with the word in dark ink on it.
        fill = _colour(colour)
        at = (panel.left, panel.banner)
        enter = _slide(panel, at, panel.width, config) if news else ""
        pos = "" if enter else rf"\pos{at}{_clip(config)}".replace(" ", "")
        events.append(
            Event(
                3,
                start,
                until,
                "Row",
                rf"{{\an7{pos}{enter}\bord0\shad0\1c{fill}\p1}}"
                + _box(panel.width, BANNER_H, BANNER_LEAN, panel.right),
            )
        )
        mid = (panel.text + (BANNER_LEAN if panel.right else 0), panel.banner + BANNER_H // 2)
        size = BANNER_SIZE + 2 * max(0, tier)
        text_enter = _slide(panel, mid, panel.width, config) if news else ""
        text_pos = "" if text_enter else rf"\pos{mid}".replace(" ", "")
        events.append(
            Event(
                4,
                start,
                until,
                "Banner",
                rf"{{\an4{text_pos}{text_enter}\fs{size}\1c{_colour(INK)}}}{word}",
            )
        )
    text_x = panel.text + (BANNER_LEAN if panel.right else 0)
    # The combo's points and its multiplier.
    bump = r"\fscx84\fscy84\t(0,110,\fscx110\fscy110)\t(110,200,\fscx100\fscy100)" if news else ""
    if news:
        bump += _shake(multiplier)
    grey = rf"\1c{_colour(BAIL_COLOUR)}\s1" if bailed else ""
    events.append(
        Event(
            4,
            start,
            until,
            "Points",
            rf"{{\an7\pos({text_x},{panel.points}){SOFT}{bump}{grey}}}{points}"
            rf"{{\1c{accent}}}  x{multiplier}",
        )
    )
    # The tricks, newest on top; older ones dimmer.
    for k, (trick, value) in enumerate(shown):
        y = panel.rows + ROW_H * k
        fade = rf"\1a&H{min(0x90, 0x38 * k):02X}&"
        name = _escape(title(trick.name).upper())
        enter = _slide(panel, (text_x, y), 80, config) if news and k == 0 else ""
        pos = "" if enter else rf"\pos({text_x},{y})"
        tint = _colour(BAIL_COLOUR) if bailed else "&HFFFFFF&"
        strike = r"\s1" if bailed else ""
        events.append(
            Event(
                4,
                start,
                until,
                "Row",
                rf"{{\an7{pos}{enter}{SOFT}{fade}\1c{tint}{strike}}}{name}"
                rf"{{\1c{accent}}}  +{_points(value)}",
            )
        )
    return events


def _burst_at(config: OverlayConfig) -> tuple[int, int]:
    """Where a trick's burst goes off: on the panel, beside the newest trick."""
    panel = _panel_at(config)
    return panel.left + panel.width // 2, panel.rows


def _combo_events(combo: Combo, config: OverlayConfig) -> list[Event]:
    events: list[Event] = []
    tricks = combo.tricks
    burst_at = _burst_at(config)
    over = combo.end + config.result_delay_s
    before = -2
    fire_from: tuple[float, int] | None = None
    for k, trick in enumerate(tricks):
        start = trick.end
        last = k + 1 == len(tricks)
        end = over if last else tricks[k + 1].end
        landed = tricks[: k + 1]
        added = combo.values[: k + 1]
        so_far = sum(added) * multiplier_of(landed)
        tier = tier_of(so_far, landed)
        word, colour = word_for(so_far, landed)
        up = tier > before and tier >= 0
        head = (word if tier >= 0 else "", colour, tier)
        running = _points(sum(added))
        events += _panel(
            (start, end), landed, added, head, running, multiplier_of(landed), True, config
        )
        events += _landing(start, trick.name, tier, burst_at, colour, config)
        if up and tier >= 1:
            events.append(_flash(start, colour, tier, config))
        if tier >= HEAT_TIER and fire_from is None:
            fire_from = (start, tier)
        elif fire_from is not None and tier > fire_from[1]:
            events.append(Event(0, fire_from[0], start, "Heat", str(fire_from[1])))
            fire_from = (start, tier)
        before = tier
    if fire_from is not None and not combo.bailed:
        events.append(Event(0, fire_from[0], over + config.tally_hold_s, "Heat", str(fire_from[1])))
    return events


def _result_events(
    combo: Combo, total_before: int, total: bool, until: float, config: OverlayConfig
) -> list[Event]:
    """The combo's final word on the banner and its points, held then faded out, and the
    flight score counting up."""
    start = combo.end + config.result_delay_s
    end = min(start + config.result_hold_s, until)
    events: list[Event] = []
    if end > start:
        tier = tier_of(combo.points, combo.tricks)
        head = (combo.word, combo.colour, tier)
        panel = _panel(
            (start, end),
            combo.tricks,
            combo.values,
            head,
            "+" + _points(combo.points),
            multiplier_of(combo.tricks),
            False,
            config,
            combo.bailed,
        )
        for event in panel:
            text = event.text.replace(r"\an", r"\fad(0,500)\an", 1)
            events.append(Event(event.layer + 5, event.start, event.end, event.style, text))
    if not total:
        return events
    steps = max(1, config.count_steps)
    panel_at = _panel_at(config)
    for k in range(steps):
        a = start + k * 0.5 / steps
        b = start + (k + 1) * 0.5 / steps if k + 1 < steps else math.inf
        value = total_before + round(combo.points * (k + 1) / steps)
        pulse = (
            rf"\1c{_colour(GOLD)}\t(0,300,\1c&HFFFFFF&)"
            if k + 1 == steps
            else rf"\1c{_colour(GOLD)}"
        )
        events.append(
            Event(SCORE_LAYER, a, b, _score_style(panel_at), _score(panel_at, pulse, value))
        )
    return events


def _score(panel: Panel, tags: str, value: int) -> str:
    align, x, y = panel.score
    return rf"{{\an{align}\pos({x},{y}){SOFT}{tags}}}SCORE {_points(value)}"


def _score_style(panel: Panel) -> str:
    """The score's style: on a dark box when even the clearest corner has OSD in it."""
    return "ScoreShade" if panel.score_shade else "Score"


def flight_events(
    run: ComboRun, *, total: bool = True, config: OverlayConfig | None = None
) -> list[Event]:
    """Every overlay event of a flight, on its own timeline. With ``total``, the flight's
    running score in the top left."""
    config = config or OverlayConfig()
    events: list[Event] = []
    before = 0
    for k, combo in enumerate(run.combos):
        # The result gives way to the next combo as soon as its first trick lands.
        following = run.combos[k + 1].tricks[0].end if k + 1 < len(run.combos) else math.inf
        events.extend(_combo_events(combo, config))
        events.extend(_result_events(combo, before, total, following, config))
        before += combo.points
    if not total:
        return events
    # Each new total holds until the next combo starts banking, the first from the start.
    totals = [e for e in events if e.layer == SCORE_LAYER]
    others = [e for e in events if e.layer != SCORE_LAYER]
    first_bank = totals[0].start if totals else math.inf
    panel = _panel_at(config)
    held = [Event(SCORE_LAYER, -math.inf, first_bank, _score_style(panel), _score(panel, "", 0))]
    for k, event in enumerate(totals):
        following = totals[k + 1].start if k + 1 < len(totals) else math.inf
        held.append(
            Event(event.layer, event.start, min(event.end, following), event.style, event.text)
        )
    return others + held


def ass_for_segments(
    run: ComboRun,
    segments: Sequence[tuple[float, float]],
    *,
    total: bool = True,
    config: OverlayConfig | None = None,
) -> str:
    """The overlay for a video made of ``segments`` (start, end seconds on the flight's
    timeline) played one after another: each event is cut to its segment and moved to
    where that segment lands in the video."""
    return ass_for_parts([(run, low, high) for low, high in segments], total=total, config=config)


def ass_for_parts(
    parts: Sequence[tuple[ComboRun, float, float]],
    *,
    total: bool = True,
    config: OverlayConfig | None = None,
) -> str:
    """`ass_for_segments` for segments that may come from different flights: each part is
    (the flight's combos, start, end on that flight's timeline)."""
    config = config or OverlayConfig()
    styles = "\n".join(f"Style: {name},{FONT},{rest}" for name, rest in STYLES)
    header = HEADER.format(
        width=config.width, height=config.height, fields=STYLE_FIELDS, styles=styles
    )
    left, top, width, height = config.box
    shares = (
        left / config.width,
        top / config.height,
        width / config.width,
        height / config.height,
    )
    lines = [header.rstrip(), f"{HEAT_LINE}-box " + " ".join(f"{v:.5f}" for v in shares)]
    events: dict[int, list[Event]] = {}
    offset = 0.0
    for run, low, high in parts:
        if id(run) not in events:
            events[id(run)] = flight_events(run, total=total, config=config)
        for event in events[id(run)]:
            start, end = max(event.start, low), min(event.end, high)
            if end - start >= 0.01 and event.style == "Heat":
                lines.append(
                    f"{HEAT_LINE} {start - low + offset:.3f} {end - low + offset:.3f} {event.text}"
                )
            elif end - start >= 0.01:
                lines.append(
                    f"Dialogue: {event.layer},{_time(start - low + offset)},"
                    f"{_time(end - low + offset)},{event.style},,0,0,0,,{event.text}"
                )
        offset += high - low
    lines.append("")
    return "\n".join(lines)


def ass_script(
    run: ComboRun,
    *,
    start: float = 0.0,
    end: float | None = None,
    total: bool = True,
    config: OverlayConfig | None = None,
) -> str:
    """The overlay for the part of the flight from ``start`` to ``end`` (seconds, by
    default until shortly after the last combo), timed from ``start``."""
    stop = end if end is not None else (run.combos[-1].end + 10.0 if run.combos else start + 10.0)
    return ass_for_segments(run, [(start, stop)], total=total, config=config)


def ass_filter(script: Path) -> str:
    """The filters that burn ``script`` in, with the bundled fonts, and the heat glow its
    comments ask for (`heat_filter`). For a ``-filter_complex`` graph."""
    box: tuple[float, ...] = (0.0, 0.0, 1.0, 1.0)
    spans: list[tuple[float, float, int]] = []
    text = script.read_text(encoding="utf-8") if script.is_file() else ""
    for line in text.splitlines():
        if line.startswith(f"{HEAT_LINE}-box "):
            box = tuple(float(v) for v in line.split()[2:6])
        elif line.startswith(f"{HEAT_LINE} "):
            _, _, start, end, tier = line.split()
            spans.append((float(start), float(end), int(tier)))

    def escaped(text: str, special: str) -> str:
        return "".join(f"\\{c}" if c in special else c for c in text)

    def quoted(path: Path) -> str:
        # FFmpeg unescapes twice: once as the filter's option value (\ ' :), then as
        # part of the filter graph (\ ' [ ] , ;). Escape for the inner level first.
        return escaped(escaped(path.resolve().as_posix(), "\\':"), "\\'[],;")

    return heat_filter(spans, box) + f"ass=filename={quoted(script)}:fontsdir={quoted(FONTS)}"
