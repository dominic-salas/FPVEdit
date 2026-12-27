"""The combo score drawn over a flight like an 8-bit game: an ASS subtitle script that
FFmpeg's ``ass`` filter (libass, in the bundled FFmpeg) burns into the picture, so no new
dependency.

Everything is built from square pixels on one grid (`PX`), in flat colours with a dark
outline: nothing is blurred, leans or fades, and things move in steps, a whole pixel at a
time. One panel sits down a side of the picture, placed where it covers none of the
recording's OSD items (`_panel_at`; the bursts, washes and heat leave them out too): a banner
in the streak's colour with the rating word (OK!, NICE!, GREAT!, AWESOME!, INSANE!!),
and under it the combo's running points and multiplier ("1,370  x5"), a bar that empties as
the time to chain the next trick runs out, the newest trick, which slams in big, and the few
before it. When a combo ends, the banner slams its final word over its points and the flight
score, in the clearest corner, counts up. A lone trick stays grey and gets no banner until it
ends.

The words' colours sweep round the colour wheel, cyan through blue, violet and magenta to
orange, so neighbouring colours always go together and the streak visibly heats up.
Each trick lands with its own burst of square sparks from the panel (an arc for flips, a
spinning ring for rolls, side streaks for yaw spins, a loop, a spiral...), bigger the higher
the streak; a new tier washes the picture with lines of its colour, and from AWESOME up the
picture's edges burn with a blocky heat glow (`heat_filter`). The bursts are seeded, so the
same flight always draws the same overlay. The script is drawn on the recording's own
picture before it is scaled (`render.build_filter_graph`), so the panel stays inside a 4:3
picture and its pixels are as big in every recording.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fpvedit.combo import (
    BAIL_COLOUR,
    LONE_COLOUR,
    Combo,
    ComboConfig,
    ComboRun,
    Trick,
    multiplier_of,
    tier_of,
    title,
    word_for,
)

# Jersey 10 (SIL Open Font License) with a line exactly `FONT_LINE` of its pixels high, and
# the same letters grown by a pixel, for the outline and the hard shadow under them
# (`scripts/pixel_font.py` makes both).
FONT = "FlowFlight Pixel"
INK_FONT = "FlowFlight Pixel Ink"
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
    # The height in real pixels of the picture the canvas is drawn on, which sizes the
    # blocks of the heat glow.
    pixels: int = 1080

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.area or (0, 0, self.width, self.height)


VERTICAL = OverlayConfig(width=1080, height=1920)


def canvas_for(width: int, height: int) -> OverlayConfig:
    """The canvas for a picture of ``width`` x ``height`` square pixels: 1080 high, as
    wide as the picture's shape."""
    return OverlayConfig(
        width=max(1, round(1080 * width / max(1, height))), height=1080, pixels=max(1, height)
    )


def filled(shown: OverlayConfig, frame: OverlayConfig = VERTICAL) -> OverlayConfig:
    """``frame``'s canvas with what a recording shows (``shown``, its own canvas) scaled to
    fill it and the middle kept, as a vertical clip is cut (`render.Fit.fill`): black bars
    that are still in the frame stay out of the picture, and the OSD items move along.
    Items cut in two count for the part left, items cut off are gone."""
    scale = max(frame.width / shown.width, frame.height / shown.height)
    dx = (frame.width - shown.width * scale) / 2
    dy = (frame.height - shown.height * scale) / 2
    x, y, width, height = shown.box
    left, top = max(0, round(x * scale + dx)), max(0, round(y * scale + dy))
    right = min(frame.width, round((x + width) * scale + dx))
    bottom = min(frame.height, round((y + height) * scale + dy))
    wide, high = max(1, right - left), max(1, bottom - top)
    items = []
    for a, b, w, h in shown.osd:
        x0 = max(0.0, ((x + a * width) * scale + dx - left) / wide)
        y0 = max(0.0, ((y + b * height) * scale + dy - top) / high)
        x1 = min(1.0, ((x + (a + w) * width) * scale + dx - left) / wide)
        y1 = min(1.0, ((y + (b + h) * height) * scale + dy - top) / high)
        if x0 < x1 and y0 < y1:
            items.append((x0, y0, x1 - x0, y1 - y0))
    box = (left, top, wide, high)
    whole = box == (0, 0, frame.width, frame.height)
    return dataclasses.replace(frame, area=None if whole else box, osd=tuple(items))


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
STYLE = "60,&H00FFFFFF,&H00FFFFFF,&H00161616,&H00161616,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"
STYLES = (
    ("Banner", FONT, STYLE),
    ("Points", FONT, STYLE),
    ("Row", FONT, STYLE),
    ("Score", FONT, STYLE),
    ("Shape", FONT, STYLE),
    ("Ink", INK_FONT, STYLE),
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

PX = 3  # one pixel of the look, in the script's: 2 of a 720p picture's, 3 of a 1080p one's
BIG, SMALL = 2 * PX, PX  # how wide a font pixel is in big and in small words
SLAM = 3 * PX  # ... and in a word as it slams in
FONT_LINE, FONT_ASCENT, FONT_CAP = 20, 15, 10  # font pixels: a line, above its base, a capital
# How many font pixels wide each letter is, with the gap after it; the rest are 8.
WIDTHS = {
    letter: width
    for width, letters in {
        3: " !',.:;I`il|",
        4: "1j",
        5: "()[]{}",
        6: '"*/L\\ft',
        7: "+-0457=?EFJKTkrsy",
        9: "<>NYZ",
        10: "M",
        11: "&Wmw",
        12: "#%@",
    }.items()
    for letter in letters
}
INK = "161616"  # the outline round every word and box
PANEL = "161622"  # the dark glass behind the panel
PANEL_ALPHA = 0x38  # how see-through it is (0 solid, 255 clear)
SHADE_ALPHA = 0x10  # the glass when the panel cannot avoid the OSD: near solid
TINT = 0.2  # how much of the streak's colour tints the glass
GOLD = "FFD23F"  # the flight total as it counts up, and a word as it slams in
WHITE = "FFFFFF"
PAD = 36  # the panel's words start this far in from its edge
PANEL_W = 600
BORDER = BIG  # the panel's and banner's outline, and the notch in their corners
BANNER_H = 96
GAP = 6  # between the banner and the panel, and between the bar's blocks
POINTS_H = 78  # the combo points' line, from the panel's top padding
BAR_H = 12  # the chain bar
BAR_BLOCKS = 22  # it empties one block at a time
NEWEST_H = 156  # the room the newest trick takes at most: two big lines
ROW_H = 39  # one older trick's line
PANEL_ROWS = 4  # the panel lists the last this many tricks
PANEL_H = BANNER_H + GAP + 24 + POINTS_H + BAR_H + 18 + NEWEST_H + ROW_H * (PANEL_ROWS - 1) + 12
STEP_S = 1 / 30  # things move in steps this long
SPARK_STEP_S = 1 / 20
SCORE_LAYER = 12
OSD_MARGIN = 10  # the panel and score keep this far from any OSD item
PLACE_STEP = 12  # the panel's heights tried, this far apart
SCORE_DIGITS = 6
SCORE_W, SCORE_H = 300, 42  # the room the flight score takes
SCORE_MARGIN = 27  # the score's distance from the picture's top or bottom edge
HEAT_TIER = 3  # the picture burns at the edges from this tier (AWESOME) up
HEAT_ROWS = 90  # the heat's blocks: this many down a 16:9 picture
HEAT_FPS = 12  # and it moves this many times a second


Rect = tuple[float, float, float, float]
Path2 = Callable[[float], tuple[float, float]]  # a place for each share of a spark's life


@dataclass(frozen=True)
class Event:
    layer: int
    start: float  # seconds on the flight's own timeline
    end: float
    style: str
    text: str


def _snap(value: float) -> int:
    """``value`` moved onto the pixel grid."""
    return round(value / PX) * PX


def text_width(text: str) -> int:
    """How many font pixels wide ``text`` is."""
    return sum(WIDTHS.get(letter, 8) for letter in text)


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


def _boxes(rects: Sequence[tuple[float, float, float, float]]) -> str:
    """An ASS drawing of boxes, each (left, top, width, height)."""
    return " ".join(
        f"m {x:g} {y:g} l {x + w:g} {y:g} l {x + w:g} {y + h:g} l {x:g} {y + h:g}"
        for x, y, w, h in rects
    )


def _notched(width: float, height: float, notch: float = BORDER) -> str:
    """An ASS drawing of a box with a square pixel cut out of each corner."""
    w, h, n = width, height, notch
    points = (
        *((n, 0), (w - n, 0), (w - n, n), (w, n), (w, h - n), (w - n, h - n)),
        *((w - n, h), (n, h), (n, h - n), (0, h - n), (0, n), (n, n)),
    )
    return "m " + " l ".join(f"{x:g} {y:g}" for x, y in points)


def _shape(
    layer: int,
    span: tuple[float, float],
    at: tuple[float, float],
    colour: str,
    drawing: str,
    clip: str,
    alpha: int = 0,
) -> Event:
    """A flat drawing with its corner on ``at``."""
    seen = rf"\1a&H{alpha:02X}&" if alpha else ""
    tags = rf"\an7\pos({at[0]:g},{at[1]:g}){clip}\1c{_colour(colour)}{seen}\p1"
    return Event(layer, *span, "Shape", f"{{{tags}}}{drawing}")


def _words(
    layer: int,
    span: tuple[float, float],
    at: tuple[float, float],
    size: int,
    style: str,
    parts: Sequence[tuple[str, str]],
    clip: str,
    struck: bool = False,
) -> list[Event]:
    """Words in ``size`` pixels to a font pixel, with their outline under them; the top left
    of their capitals is on ``at``. ``parts`` are (text, colour)."""
    y = at[1] - (FONT_ASCENT - FONT_CAP) * size
    tags = rf"\an7\pos({at[0]:g},{y:g}){clip}\fs{FONT_LINE * size}"
    strike = r"\s1" if struck else ""
    plain = "".join(text for text, _ in parts)
    first, *rest = parts
    coloured = f"{{{tags}{strike}\\1c{_colour(first[1])}}}{first[0]}" + "".join(
        rf"{{\1c{_colour(colour)}}}{text}" for text, colour in rest
    )
    return [
        Event(layer, *span, "Ink", rf"{{{tags}\1c{_colour(INK)}}}{plain}"),
        Event(layer + 1, *span, style, coloured),
    ]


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


@dataclass(frozen=True)
class Spark:
    """One square of a burst: where it is ``u`` (0 to 1) of the way through its life."""

    path: Callable[[float], tuple[float, float]]
    size: float
    delay_s: float
    life_s: float
    colour: str
    wide: float = 1.0  # a streak is this many times wider than high


def _line(x0: float, y0: float, x1: float, y1: float, fall: float = 0.0) -> Path2:
    """From one point to another, fast then slow, dropping ``fall`` by the end."""

    def at(u: float) -> tuple[float, float]:
        out = 1 - (1 - u) ** 2
        return x0 + (x1 - x0) * out, y0 + (y1 - y0) * out + fall * u * u

    return at


def _turn(x: float, y: float, radius: float, angle: float, turn: float, grow: float = 0.0) -> Path2:
    """``turn`` degrees round a point from ``angle``, the radius growing by ``grow``."""

    def at(u: float) -> tuple[float, float]:
        way = math.radians(angle + turn * u)
        reach = radius * (1 + grow * u)
        return x + reach * math.cos(way), y - reach * math.sin(way)

    return at


def _sparks(name: str, tier: int, centre: tuple[int, int], colour: str, seed: str) -> list[Spark]:
    """The squares of a trick's burst, shaped like the trick and more of them, further and
    bigger the higher the tier: flips throw them in an arc over or under the name, rolls spin
    a ring of them round it, yaw spins shoot streaks sideways, a power loop draws a loop, a
    tic-toc ticks from side to side, trippy spins and tornado dives spiral, a split-S makes
    an S, and tricks on two axes spin and streak at once."""
    rng = random.Random(seed)  # noqa: S311 (placement, not security)
    level = max(0, tier + 1)  # 0 for a lone trick
    count = 8 + 4 * level
    reach = 1.0 + 0.18 * level
    size = 4 * PX + PX * level
    x, y = centre
    hot = (colour, GOLD, WHITE)
    kind = family(name)
    sparks: list[Spark] = []

    def add(
        path: Path2, life: float, delay: float = 0.0, scale: float = 1.0, wide: float = 1
    ) -> None:
        sparks.append(Spark(path, size * scale, delay, life, rng.choice(hot), wide))

    if kind == "flip":
        up = 1 if "front" in name.lower() else -1
        for k in range(count):
            side = -1 if k % 2 else 1
            spread = rng.uniform(0.3, 1.0)
            path = _line(
                x + side * rng.uniform(0, 60),
                y,
                x + side * spread * 460 * reach,
                y + up * ((1 - spread) * 260 + 60) * reach,
                fall=-up * 120,
            )
            add(path, rng.uniform(0.45, 0.8), rng.uniform(0, 0.08), rng.uniform(0.6, 1.2))
    elif kind in ("roll", "twist", "trippy", "tornado"):
        way = -1 if kind == "tornado" else 1
        spiral = kind in ("trippy", "tornado")
        for k in range(count):
            path = _turn(
                x,
                y,
                (330 if not spiral else 200 + 160 * k / count) * reach,
                360 * k / count,
                way * (200 if kind == "roll" else 420),
                0.35 if spiral else 0.1,
            )
            add(path, rng.uniform(0.5, 0.8), 0.02 * k if spiral else 0.0, rng.uniform(0.7, 1.2))
    if kind in ("yaw", "twist"):
        for k in range(count // 2 + 2):
            side = -1 if k % 2 else 1
            row = y + rng.uniform(-150, 150)
            x0 = x + side * rng.uniform(200, 300)
            add(_line(x0, row, x0 + side * 420 * reach, row), 0.35, 0, 0.6, wide=6)
    if kind == "loop":
        for k in range(count * 2):
            # Drawn round from the bottom, each square left where the loop passed.
            share = k / (count * 2)
            still = _turn(x, y, 320 * reach, 270 - 360 * share, 0, 0.12)
            add(still, 0.4, 0.3 * share)
    if kind == "tic-toc":
        for k in range(min(6, 2 + level)):
            side = -1 if k % 2 else 1
            for j in range(4):
                path = _line(x + side * 300, y, x + side * (330 + 60 * j), y - 90 - 45 * j)
                add(path, 0.35, 0.12 * k)
    if kind == "split":
        for k in range(count):
            half = -1 if k < count // 2 else 1
            turn = half * 180 * (k % (count // 2) + 1) / (count // 2)
            path = _turn(x, y + half * 130 * reach, 130 * reach, 90, turn)
            add(path, 0.55, 0.15 * (half > 0))
    return sparks


def _landing(
    at: float, name: str, tier: int, centre: tuple[int, int], colour: str, config: OverlayConfig
) -> list[Event]:
    """The burst as a trick lands (`_sparks`): each step of it is one drawing per colour,
    its squares on the pixel grid, leaving out any that would touch the OSD."""
    sparks = _sparks(name, tier, centre, colour, f"{at:.3f}{name}")
    x, y, width, height = config.box
    osd = _osd_rects(config)
    events: list[Event] = []
    for step in range(math.ceil(max(s.delay_s + s.life_s for s in sparks) / SPARK_STEP_S)):
        now = step * SPARK_STEP_S
        drawn: dict[str, list[Rect]] = {}
        for spark in sparks:
            u = (now - spark.delay_s) / spark.life_s
            if not 0 <= u < 1:
                continue
            side = max(PX, _snap(spark.size * (1 if u < 0.6 else 0.5)))
            wide = _snap(side * spark.wide)
            px, py = spark.path(u)
            left, top = _snap(px - x - wide / 2), _snap(py - y - side / 2)
            if left < 0 or top < 0 or left + wide > width or top + side > height:
                continue
            if _covered((x + left, y + top, x + left + wide, y + top + side), osd) > 0:
                continue
            drawn.setdefault(spark.colour, []).append((left, top, wide, side))
        span = (at + now, at + now + SPARK_STEP_S)
        for shade in sorted(drawn):
            events.append(_shape(1, span, (x, y), shade, _boxes(drawn[shade]), ""))
    return events


def heat_filter(
    spans: Sequence[tuple[float, float, int]],
    box: tuple[float, ...],
    block: int = 12,
    keep: Sequence[tuple[float, ...]] = (),
) -> str:
    """The filters (to come just before the ``ass`` one, each part ending in a comma) that
    make the picture burn at the edges while a big streak lasts: blocks of flat warm colour
    flickering up the bottom and sides of the picture like fire in an 8-bit game.

    It is made by FFmpeg from moving waves on a small copy of the frame, one pixel for each
    ``block`` x ``block`` pixels, cut into four flat colours with a checkered edge between
    them. ``spans`` are (start, end, tier) on the video's own timeline; ``box`` is the
    picture's place in the frame as shares of its width and height (left, top, width,
    height), and ``keep`` are places in the frame, given the same way, left alone (the OSD).
    Empty when there is nothing to burn."""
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
    clock = f"(floor(T*{HEAT_FPS})/{HEAT_FPS})"
    inside = f"between({u},0,1)*between({v},0,1)" + "".join(
        # A block counts as touching the place when any of it does.
        f"*not(between(X+1,{a:.4f}*W,{a + w:.4f}*W+1)*between(Y+1,{b:.4f}*H,{b + h:.4f}*H+1))"
        for a, b, w, h in keep
    )
    # Strongest along the bottom, then the sides, fading towards the middle.
    edge = f"max(pow({v},7),0.7*pow(abs({u}-0.5)*2,9))"
    # Two layers of slow waves moving upwards, multiplied: a shifting shimmer.
    wave = (
        f"(0.55+0.45*sin({u}*17+sin({v}*9+{clock}*2.3)*2.2-{clock}*1.1)"
        f"*sin({v}*13+{clock}*5.2+sin({u}*11-{clock}*1.7)*1.6))"
    )
    checker = "(mod(X+Y,2)-0.5)*0.09"
    level = f"{inside}*clip({edge}*(0.35+0.9*{wave})*({heat})+{checker},0,1)"
    # Where each flat colour starts, coolest first.
    bands = ((0.16, "C4230F"), (0.34, "FF6B2C"), (0.56, "FFD23F"), (0.8, "FFF6C8"))

    def channel(k: int) -> str:
        value = "0"
        for start, rgb in bands:
            value = f"if(gte(val,{start * 255:.0f}),{int(rgb[k : k + 2], 16)},{value})"
        return f"'{value}'"

    enable = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b, _ in spans)
    # The heat is worked out once, as grey, then cut into its colours and made the mask.
    return (
        "split[heatbase][heatsrc];"
        f"[heatsrc]scale=ceil(iw/{block}):ceil(ih/{block}):flags=fast_bilinear,format=gray,"
        f"geq=lum='255*{level}':enable='{enable}',split[heatlevel][heatmask];"
        f"[heatlevel]format=rgb24,lutrgb=r={channel(0)}:g={channel(2)}:b={channel(4)}"
        "[heatcolour];"
        f"[heatmask]lut=c0='if(gte(val,{bands[0][0] * 255:.0f}),215,0)'[heatalpha];"
        "[heatcolour][heatalpha]alphamerge,"
        f"scale=iw*{block}:ih*{block}:flags=neighbor[heat];"
        f"[heatbase][heat]overlay=0:0:format=auto:enable='{enable}',"
    )


HEAT_LINE = "; heat"  # an ASS comment: libass skips it, `ass_filter` reads it


def _flash(at: float, colour: str, strength: int, config: OverlayConfig) -> list[Event]:
    """A quick wash of lines of the streak's colour over the picture as it goes up a tier,
    round the OSD, thinner on its second step."""
    x, y, width, height = config.box
    alpha = max(0x98, 0xC8 - 0x0C * strength)
    line = 4 * PX
    return [
        _shape(
            0,
            (at + start, at + end),
            (x, y),
            colour,
            _boxes([(0, top, width, line - thin) for top in range(0, height, 2 * line)]),
            _clear(config),
            alpha + dim,
        )
        for start, end, thin, dim in ((0.0, 0.08, 0, 0), (0.08, 0.16, 2 * PX, 0x20))
    ]


@dataclass(frozen=True)
class Panel:
    """Where the panel's parts go, in the script's own pixels. The panel hugs the
    picture's left or right edge, at the height where it covers no OSD item."""

    left: int  # the panel's left edge
    text: int  # where the words start
    width: int  # the banner's and the panel's width
    right: bool  # the panel hugs the picture's right edge
    banner: int  # the banner's top
    glass: int  # the top of the panel under it
    score: tuple[int, int, int]  # the flight score's alignment (\\an) and place
    shade: bool  # no clear spot: the glass is near solid so the OSD under it stays quiet
    score_shade: bool = False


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
    x, y = math.ceil(x / PX) * PX, math.ceil(y / PX) * PX  # on the pixel grid
    panel_w = min(PANEL_W, (width - 2 * PAD) // PX * PX)
    panel_h = PANEL_H
    osd = _osd_rects(config)
    preferred = y + round(height * 0.40)
    lowest = y + height - panel_h - round(height * 0.03)
    highest = _snap(y + height * 0.10)
    tops = range(highest, max(highest, lowest) + 1, PLACE_STEP)
    placements = (
        (left, top, right)
        for right in (False, True)
        for left in (_snap(x + width - panel_w - PX) if right else x,)
        for top in tops
    )
    cost, _, _, right, top = min(
        (_covered((a, t, a + panel_w, t + panel_h), osd), int(r), abs(t - preferred), r, t)
        for a, t, r in placements
    )
    left = _snap(x + width - panel_w - PX) if right else x
    panel = (left, top, left + panel_w, top + panel_h)
    # The flight score: the clear corner, on the panel's side first, top before bottom.
    corners: list[tuple[float, int, int, int, int]] = []
    for at_right in (right, not right):
        for at_bottom in (False, True):
            sx = _snap(x + width - PAD) if at_right else x + PAD
            sy = _snap(y + height - SCORE_MARGIN) if at_bottom else y + SCORE_MARGIN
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
        glass=top + BANNER_H + GAP,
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


def _chain_bar(
    start: float,
    span: tuple[float, float],
    at: tuple[float, float],
    width: int,
    colour: str,
    clip: str,
) -> list[Event]:
    """The time left to chain the next trick, a row of blocks: full at ``start`` and empty
    `ComboConfig.link_gap_s` later. It is drawn for ``span``."""
    step = width // BAR_BLOCKS
    blocks = [(k * step, 0, step - GAP / 2, BAR_H) for k in range(BAR_BLOCKS)]
    empty = _mix(PANEL, WHITE, 0.2)
    events = [_shape(5, span, at, empty, _boxes(blocks), clip)]
    each = ComboConfig().link_gap_s / BAR_BLOCKS
    for left in range(BAR_BLOCKS, 0, -1):
        gone = (BAR_BLOCKS - left) * each
        low, high = max(span[0], start + gone), min(span[1], start + gone + each)
        if low < high:
            events.append(_shape(6, (low, high), at, colour, _boxes(blocks[:left]), clip))
    return events


def _lines_of(name: str, width: int) -> tuple[int, list[str]]:
    """How big the newest trick's name is written (`BIG` or `SMALL`) in ``width`` and its
    lines: a long name goes on two."""
    if text_width(name) * BIG <= width:
        return BIG, [name]
    words = name.split(" ")
    halves = [(" ".join(words[:k]), " ".join(words[k:])) for k in range(1, len(words))]
    if halves:
        best = min(halves, key=lambda half: max(map(text_width, half)))
        if max(map(text_width, best)) * BIG <= width:
            return BIG, list(best)
        if max(map(text_width, best)) * SMALL <= width < text_width(name) * SMALL:
            return SMALL, list(best)
    return SMALL, [_fitted(name, width // SMALL)]


def _fitted(text: str, width: int) -> str:
    """``text`` cut to ``width`` font pixels."""
    if text_width(text) <= width:
        return text
    while text and text_width(text + "..") > width:
        text = text[:-1]
    return text.rstrip() + ".."


@dataclass(frozen=True)
class Pose:
    """How the panel is drawn for one step of its animation."""

    start: float  # seconds after the trick lands
    end: float
    shift: tuple[int, int] = (0, 0)
    slam: bool = False  # the newest name (or the final word) bigger, in gold
    blink: bool = False  # the banner in white


REST = (Pose(0.0, math.inf),)


def _poses(first: bool, multiplier: int, up: bool) -> tuple[Pose, ...]:
    """The steps as a trick lands: the panel jumps in from the picture's edge for a combo's
    first trick, then the name slams in and the panel shakes a pixel or more, harder the
    higher the multiplier."""
    kick = PX * min(4, 1 + multiplier // 2)
    shifts = [(-_snap(PANEL_W * 2 / 3), 0), (-_snap(PANEL_W / 3), 0)] if first else []
    shifts += [(0, kick), (0, -kick), (kick, 0), (-kick, 0)][: 2 if multiplier < 3 else 4]
    poses = [
        Pose(k * STEP_S, (k + 1) * STEP_S, shift, slam=k < 3, blink=up and k < 2)
        for k, shift in enumerate(shifts)
    ]
    return (*poses, Pose(len(shifts) * STEP_S, math.inf))


@dataclass(frozen=True)
class Shown:
    """What the panel says."""

    tricks: Sequence[Trick]
    values: Sequence[int]  # what each trick added
    word: str  # the banner's, or empty for no banner
    colour: str
    points: str
    over: bool = False  # the combo has ended: its bar stands still
    bailed: bool = False


def _banner(
    span: tuple[float, float], at: tuple[int, int], width: int, shown: Shown, pose: Pose, clip: str
) -> list[Event]:
    """A block of the streak's colour, lit along its top and shaded along its bottom, with
    the streak word in the middle."""
    x, y = at
    fill = WHITE if pose.blink else shown.colour
    inner = (width - 2 * BORDER, BANNER_H - 2 * BORDER)
    size = SLAM if pose.slam and shown.over else BIG
    if text_width(shown.word) * size > inner[0] - PAD:  # some banner shows round it
        size = BIG
    # The gap after the last letter is not part of the word.
    word_x = _snap(x + (width - (text_width(shown.word) - 1) * size) / 2)
    word_y = _snap(y + (BANNER_H - FONT_CAP * size) / 2)
    edge = (inner[0], BORDER)
    return [
        _shape(2, span, (x, y), INK, _notched(width, BANNER_H), clip),
        _shape(3, span, (x + BORDER, y + BORDER), fill, _boxes([(0, 0, *inner)]), clip),
        _shape(
            4,
            span,
            (x + BORDER, y + BORDER),
            _mix(fill, WHITE, 0.45),
            _boxes([(0, 0, *edge)]),
            clip,
        ),
        _shape(
            4,
            span,
            (x + BORDER, y + BANNER_H - 2 * BORDER),
            _mix(fill, INK, 0.35),
            _boxes([(0, 0, *edge)]),
            clip,
        ),
        *_words(5, span, (word_x, word_y), size, "Banner", [(shown.word, WHITE)], clip),
    ]


def _panel(
    span: tuple[float, float], shown: Shown, config: OverlayConfig, poses: Sequence[Pose] = REST
) -> list[Event]:
    """The panel down the picture's side for ``span``, drawn once for each of ``poses``:
    the streak's banner, the combo's points and multiplier, the time left to chain (or, once
    the combo is over, a full bar), and the last few tricks with what each added, newest on
    top."""
    panel = _panel_at(config)
    clip = _clip(config)
    accent = shown.colour
    inner = panel.width - 2 * PAD
    newest, *older = list(zip(shown.tricks, shown.values, strict=True))[-PANEL_ROWS:][::-1]
    size, lines = _lines_of(_escape(title(newest[0].name).upper()), inner)
    line_h = (FONT_CAP + 3) * size
    newest_h = line_h * len(lines) + (FONT_CAP + 4) * SMALL
    bar_at = 24 + POINTS_H
    newest_at = bar_at + BAR_H + 18
    rows_at = newest_at + newest_h
    tall = rows_at + ROW_H * len(older) + 12
    ink = BAIL_COLOUR if shown.bailed else WHITE
    events: list[Event] = []
    for pose in poses:
        start, until = span[0] + pose.start, min(span[1], span[0] + pose.end)
        if start >= until:
            break
        now = (start, until)
        dx, dy = pose.shift
        # Slides in from the edge it hugs; a shake stays inside the picture.
        x = panel.left + (-dx if panel.right else dx)
        y = panel.glass + dy
        if shown.word:
            events += _banner(now, (x, panel.banner + dy), panel.width, shown, pose, clip)
        alpha = SHADE_ALPHA if panel.shade else PANEL_ALPHA
        glass = _mix(PANEL, accent, TINT)
        frame = (
            _notched(panel.width, tall)
            + " "
            + _boxes([(BORDER, tall - BORDER, panel.width - 2 * BORDER, -(tall - 2 * BORDER))])
        )
        events += [
            _shape(
                2,
                now,
                (x + BORDER, y + BORDER),
                glass,
                _boxes([(0, 0, panel.width - 2 * BORDER, tall - 2 * BORDER)]),
                clip,
                alpha,
            ),
            _shape(3, now, (x, y), accent, frame, clip),
        ]
        left = x + PAD
        times = f"  x{multiplier_of(shown.tricks)}"
        events += _words(
            5,
            now,
            (left, y + 24),
            BIG,
            "Points",
            [(shown.points, ink), (times, accent)],
            clip,
            shown.bailed,
        )
        slam = pose.slam and not shown.over
        big = SLAM if slam and size == BIG and len(lines) == 1 else size
        if text_width(lines[0]) * big > inner:
            big = size
        # A slammed name stands on the same line as it does at rest.
        lift = FONT_CAP * (big - size) // 2
        for k, line in enumerate(lines):
            events += _words(
                7,
                now,
                (left, y + newest_at + k * line_h - lift),
                big,
                "Row",
                [(line, GOLD if slam else ink)],
                clip,
                shown.bailed,
            )
        events += _words(
            5,
            now,
            (left, y + newest_at + line_h * len(lines)),
            SMALL,
            "Row",
            [("+" + _points(newest[1]), accent)],
            clip,
        )
        for k, (trick, value) in enumerate(older):
            added = f"  +{_points(value)}"
            name = _fitted(_escape(title(trick.name).upper()), inner // SMALL - text_width(added))
            tint = BAIL_COLOUR if shown.bailed else LONE_COLOUR
            events += _words(
                5,
                now,
                (left, y + rows_at + ROW_H * k),
                SMALL,
                "Row",
                [(name, tint), (added, accent)],
                clip,
                shown.bailed,
            )
    bar = (panel.left + PAD, panel.glass + bar_at)
    if shown.over:
        step = inner // BAR_BLOCKS
        blocks = _boxes([(k * step, 0, step - GAP / 2, BAR_H) for k in range(BAR_BLOCKS)])
        events.append(_shape(6, span, bar, BAIL_COLOUR if shown.bailed else accent, blocks, clip))
    else:
        # It waits for the panel to have slid in.
        settled = next((p.start for p in poses if abs(p.shift[0]) < PAD), 0.0)
        now = (min(span[1], span[0] + settled), span[1])
        events += _chain_bar(span[0], now, bar, inner, accent, clip)
    return events


def _burst_at(config: OverlayConfig) -> tuple[int, int]:
    """Where a trick's burst goes off: behind the panel, at the newest trick."""
    panel = _panel_at(config)
    return panel.left + panel.width // 2, panel.glass + 24 + POINTS_H + BAR_H + 48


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
        added = [t.points for t in landed]
        multiplier = multiplier_of(landed)
        so_far = sum(added) * multiplier
        tier = tier_of(so_far, landed)
        word, colour = word_for(so_far) if tier >= 0 else ("", LONE_COLOUR)
        up = tier > before and tier >= 0
        shown = Shown(landed, added, word, colour, _points(sum(added)))
        events += _panel((start, end), shown, config, _poses(k == 0, multiplier, up))
        events += _landing(start, trick.name, tier, burst_at, colour, config)
        if up and tier >= 1:
            events += _flash(start, colour, tier, config)
        if tier >= HEAT_TIER and fire_from is None:
            fire_from = (start, tier)
        elif fire_from is not None and tier > fire_from[1]:
            events.append(Event(0, fire_from[0], start, "Heat", str(fire_from[1])))
            fire_from = (start, tier)
        before = tier
    if fire_from is not None and not combo.bailed:
        events.append(Event(0, fire_from[0], over + config.tally_hold_s, "Heat", str(fire_from[1])))
    return events


def _result_events(combo: Combo, until: float, config: OverlayConfig) -> list[Event]:
    """The combo's final word slammed on the banner and its points, held; then the panel
    drops back out the way it came."""
    start = combo.end + config.result_delay_s
    end = min(start + config.result_hold_s, until)
    if end <= start:
        return []
    shown = Shown(
        combo.tricks,
        [t.points for t in combo.tricks],
        combo.word,
        combo.colour,
        "+" + _points(combo.points),
        over=True,
        bailed=combo.bailed,
    )
    kick = PX * 2
    leave = config.result_hold_s
    poses = (
        Pose(0.0, STEP_S, (0, kick), slam=True, blink=True),
        Pose(STEP_S, 2 * STEP_S, (0, -kick), slam=True, blink=True),
        Pose(2 * STEP_S, 4 * STEP_S, slam=True),
        Pose(4 * STEP_S, leave),
    )
    return _panel((start, end), shown, config, poses)


def _counting(
    combo: Combo, total_before: int, config: OverlayConfig
) -> list[tuple[float, int, bool]]:
    """The flight score as the combo's points are added to it: (from, score, still
    counting)."""
    if combo.points <= 0:
        return []
    start = combo.end + config.result_delay_s
    steps = max(1, config.count_steps)
    counted = [
        (start + k * 0.5 / steps, total_before + round(combo.points * (k + 1) / steps), True)
        for k in range(steps)
    ]
    return [*counted, (start + 0.8, total_before + combo.points, False)]


def _score(
    span: tuple[float, float], value: int, counting: bool, config: OverlayConfig
) -> list[Event]:
    """The flight score, on a dark box when even the clearest corner has OSD in it."""
    panel = _panel_at(config)
    align, x, y = panel.score
    digits = f"{value:0{SCORE_DIGITS}d}"
    width = (text_width(f"SCORE {digits}") - 1) * SMALL
    left = x - _snap(width) if align in (3, 9) else x
    top = y - FONT_CAP * SMALL if align in (1, 3) else y
    clip = _clip(config)
    events: list[Event] = []
    if panel.score_shade:
        margin = 4 * PX
        box = _notched(_snap(width) + 2 * margin, FONT_CAP * SMALL + 2 * margin, PX)
        events.append(_shape(SCORE_LAYER - 1, span, (left - margin, top - margin), INK, box, clip))
    colour = GOLD if counting else WHITE
    parts = [("SCORE ", LONE_COLOUR), (digits, colour)]
    return events + _words(SCORE_LAYER, span, (left, top), SMALL, "Score", parts, clip)


def flight_events(
    run: ComboRun, *, total: bool = True, config: OverlayConfig | None = None
) -> list[Event]:
    """Every overlay event of a flight, on its own timeline. With ``total``, the flight's
    running score in the top left."""
    config = config or OverlayConfig()
    events: list[Event] = []
    totals: list[tuple[float, int, bool]] = [(-math.inf, 0, False)]
    before = 0
    for k, combo in enumerate(run.combos):
        # The result gives way to the next combo as soon as its first trick lands.
        following = run.combos[k + 1].tricks[0].end if k + 1 < len(run.combos) else math.inf
        events.extend(_combo_events(combo, config))
        events.extend(_result_events(combo, following, config))
        totals.extend(_counting(combo, before, config))
        before += combo.points
    if not total:
        return events
    # Each new total holds until the next one.
    totals.sort(key=lambda t: t[0])
    for (start, value, banking), (end, *_) in itertools.pairwise([*totals, (math.inf, 0, False)]):
        events += _score((start, end), value, banking, config)
    return events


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
    styles = "\n".join(f"Style: {name},{font},{rest}" for name, font, rest in STYLES)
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
    block = max(1, round(config.pixels * min(1.0, config.width / config.height) / HEAT_ROWS))
    lines.append(f"{HEAT_LINE}-block {block}")
    lines += [
        f"{HEAT_LINE}-keep {a / config.width:.4f} {b / config.height:.4f} "
        f"{(c - a) / config.width:.4f} {(d - b) / config.height:.4f}"
        for a, b, c, d in _osd_rects(config)
    ]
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
    block = 12
    keep: list[tuple[float, ...]] = []
    spans: list[tuple[float, float, int]] = []
    text = script.read_text(encoding="utf-8") if script.is_file() else ""
    for line in text.splitlines():
        if line.startswith(f"{HEAT_LINE}-box "):
            box = tuple(float(v) for v in line.split()[2:6])
        elif line.startswith(f"{HEAT_LINE}-block "):
            block = int(line.split()[2])
        elif line.startswith(f"{HEAT_LINE}-keep "):
            keep.append(tuple(float(v) for v in line.split()[2:6]))
        elif line.startswith(f"{HEAT_LINE} "):
            _, _, start, end, tier = line.split()
            spans.append((float(start), float(end), int(tier)))

    def escaped(text: str, special: str) -> str:
        return "".join(f"\\{c}" if c in special else c for c in text)

    def quoted(path: Path) -> str:
        # FFmpeg unescapes twice: once as the filter's option value (\ ' :), then as
        # part of the filter graph (\ ' [ ] , ;). Escape for the inner level first.
        return escaped(escaped(path.resolve().as_posix(), "\\':"), "\\'[],;")

    return (
        heat_filter(spans, box, block, keep)
        + f"ass=filename={quoted(script)}:fontsdir={quoted(FONTS)}"
    )
