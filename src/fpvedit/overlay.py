"""The combo score drawn over a flight: an ASS subtitle script that FFmpeg's ``ass`` filter
(libass, in the bundled FFmpeg) burns into the picture, so no new dependency.

The layout follows skateboarding games. Along the bottom, a trick's name pops in as it
lands, above the combo's running points and multiplier ("1,370  x5") and the chain of
tricks with what each added ("Back flip 100 + Roll 110 + Back flip 75"). In the top
right, the flight score and under it the streak word (GOOD, GREAT, AWESOME, PERFECT,
INSANE, UNREAL), which changes as each trick lands. When a combo ends its final word and
points show there and fade, and the score counts up. A lone trick says JUST ONE in grey.

Everything uses one warm ramp, pale gold through orange to deep red, so the colours that
follow each other always go together. Each trick lands with its own burst of embers
(an arc for flips, a spinning ring for rolls, side streaks for yaw spins, a loop, a
spiral...), bigger the higher the streak; a new tier washes the picture with its colour,
and from PERFECT up the picture's edges burn with a shimmering heat glow (`heat_filter`).
Words use an OSD-style monospace, made loud with a coloured block, outline and glow. The
placement is seeded, so the same flight always draws the same overlay. The script is
drawn on the recording's own picture before it is scaled (`render.build_filter_graph`),
so the text stays inside a 4:3 picture and is as soft as the footage around it.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fpvedit.combo import (
    BAIL_COLOUR,
    LONE_COLOUR,
    TIER_COLOURS,
    Combo,
    ComboRun,
    combo_points,
    multiplier_of,
    repeat_values,
    tier_of,
    title,
    word_for,
)

# An on-screen-display look: a rounded monospace like the goggles' own OSD, in its
# heaviest weight (app/fonts/JetBrainsMono-ExtraBold.ttf, SIL Open Font License).
FONT = "JetBrains Mono ExtraBold"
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
        "88,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,5,0,2,40,40,40,1",
    ),
    (
        "Combo",
        "76,&H0035E1FF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,0,0,1,5,0,2,40,40,40,1",
    ),
    (
        "Chain",
        "48,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,0,0,1,4,2,8,40,40,40,1",
    ),
    (
        "Total",
        "56,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,0,0,1,4,2,9,50,50,40,1",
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

SKEW = r"\fax-0.15"  # a forward lean on every word
SOFT = r"\blur0.7"  # as soft as the footage, not crisper than it
CHAIN_EM = 0.6  # how wide one letter of the chain is, in font sizes (a monospace)
CHAIN_SIZES = (48, 36)  # the chain's largest and smallest font size
CHAIN_TRICKS = 3  # the chain shows the last this many tricks
INK = "1A0E08"  # the outline round every word: a warm near-black
GOLD = "FFE29A"  # the flight total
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


def fit_chain(chain: str, width: float) -> tuple[int, str]:
    """The font size and text (lines split by ``\\N``) for a chain ``width`` wide: one
    line, shrinking down to the smallest size, then more lines at that size."""
    largest, smallest = CHAIN_SIZES
    size = min(largest, int(width / (CHAIN_EM * max(1, len(chain)))))
    if size >= smallest:
        return size, _escape(chain)
    letters = max(1, int(width / (CHAIN_EM * smallest)))
    lines: list[str] = []
    for part in chain.split(" + "):
        if lines and len(lines[-1]) + 3 + len(part) <= letters:
            lines[-1] += " + " + part
        else:
            lines.append(part if not lines else "+ " + part)
    return smallest, r"\N".join(_escape(line) for line in lines)


def _layout(config: OverlayConfig) -> tuple[int, int, int, int]:
    """Where things go: the middle, the chain's top, the points' and the name's bottoms."""
    x, y, width, height = config.box
    chain = y + round(height * 0.875)
    return x + width // 2, chain, chain - 8, chain - 84


def _clip(config: OverlayConfig) -> str:
    x, y, width, height = config.box
    return rf"\clip({x},{y},{x + width},{y + height})"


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
        rf"\an7\move({x0},{y0},{x1},{y1},0,{life_ms}){_clip(config)}\bord0\shad0"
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
        rf"\an7\org({cx},{cy})\pos({x},{y}){_clip(config)}\bord0\shad0"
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
                rf"\an4\move({x0i},{y0i},{x1},{y1},0,300){_clip(config)}{flip}\bord0\shad0"
                rf"\blur2\1c{_colour(rng.choice(hot))}\fad(0,220)\p1"
            )
            events.append(Event(6, at, at + 0.32, "Trick", f"{{{tags}}}{streak}"))
    if kind == "loop":
        radius = 170 * reach
        cx, cy = _inside(x, y - 40, config)
        tags = (
            rf"\an5\pos({cx},{cy}){_clip(config)}\bord0\shad0\blur4\1c{_colour(colour)}"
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
    """A quick warm wash over the whole picture as the streak goes up a tier."""
    x, y, width, height = config.box
    alpha = max(0x90, 0xE0 - 0x18 * strength)
    tags = (
        rf"\an7\pos({x},{y}){_clip(config)}\bord0\shad0\1c{_colour(colour)}\1a&H{alpha:02X}&"
        r"\t(0,220,\1a&HFF&)\p1"
    )
    box = f"m 0 0 l {width} 0 l {width} {height} l 0 {height}"
    return Event(0, at, at + 0.24, "Trick", f"{{{tags}}}{box}")


def _shake(multiplier: int) -> str:
    """The points line shakes harder the higher the multiplier."""
    if multiplier < 3:
        return ""
    angle = min(8, multiplier - 1)
    steps = ((0, angle), (50, -angle), (100, angle / 2), (150, 0))
    return "".join(rf"\t({t},{t + 50},\frz{a:g})" for t, a in steps)


def _corner_at(config: OverlayConfig, line: int = 0) -> tuple[int, int]:
    """Where text in the picture's top right corner goes, ``line`` lines down."""
    x, y, width, _ = config.box
    return x + width - 40, y + 30 + 80 * line


def _corner(config: OverlayConfig, line: int = 0) -> str:
    """Tags that put text in the picture's top right corner, ``line`` lines down."""
    x, y = _corner_at(config, line)
    return rf"\an9\pos({x},{y}){SOFT}"


def _deep(rgb: str, share: float = 0.45) -> str:
    """``rgb`` darkened to ``share`` of its brightness, for the block under a word."""
    return "".join(f"{round(int(rgb[i : i + 2], 16) * share):02X}" for i in (0, 2, 4))


def _loud(
    layer: int,
    span: tuple[float, float],
    style: str,
    place: tuple[int, int, int],
    tags: str,
    text: str,
    colour: str,
    tier: int,
) -> list[Event]:
    """A word made loud, so a plain OSD-style font still hits hard: a white face with a
    dark outline, a solid block of the streak's colour behind it (deeper the higher the
    tier), a glow round it, and from PERFECT up a split-colour shake as it lands.
    ``place`` is (alignment, x, y); ``tags`` the word's own animation."""
    start, until = span
    align, x, y = place
    level = max(0, tier)
    depth = 5 + 2 * level
    at = rf"\an{align}\pos({x},{y}){SKEW}{SOFT}"
    under = rf"\an{align}\pos({x + depth},{y + depth}){SKEW}"
    events = [
        Event(
            layer,
            start,
            until,
            style,
            rf"{{{under}{tags}\1c{_colour(_deep(colour))}\3c{_colour(_deep(colour, 0.3))}"
            rf"\bord5}}{text}",
        ),
        Event(layer + 1, start, until, style, rf"{{{at}{tags}\3c{_colour(INK)}}}{text}"),
    ]
    if tier >= 0:
        glow = rf"{{{at}{tags}\bord{12 + 3 * level}\blur{10 + 3 * level}\3c{_colour(colour)}"
        glow += r"\1a&HFF&\3a&H50&}"
        events.insert(0, Event(max(0, layer - 1), start, until, style, glow + text))
    if tier >= HEAT_TIER:
        for shift, tint in ((-10, GOLD), (10, TIER_COLOURS[-1])):
            ghost = (
                rf"{{\an{align}\pos({x + shift},{y}){SKEW}\bord0\1c{_colour(tint)}\1a&H40&"
                r"\t(0,80,\1a&HA0&)\t(80,160,\1a&H50&)\t(160,260,\1a&HFF&)}"
            )
            events.append(Event(layer + 2, start, min(start + 0.26, until), style, ghost + text))
    return events


def _streak_word(
    at: float,
    until: float,
    tier: int,
    up: bool,
    word_colour: tuple[str, str],
    total: bool,
    config: OverlayConfig,
) -> list[Event]:
    """The streak word in the top right as a trick lands, from the second trick on: it
    punches in, harder when the streak just went up a tier, and glows from AWESOME up."""
    word, colour = word_colour
    if tier < 0:
        return []  # a lone trick so far: no streak yet
    x, y = _corner_at(config, 1 if total else 0)
    size = 64 + 6 * tier
    punch = 150 if up else 118
    tags = (
        rf"\fs{size}\1c{_colour(colour)}"
        rf"\fscx60\fscy60\t(0,90,\fscx{punch}\fscy{punch})\t(90,200,\fscx100\fscy100)"
    )
    return _loud(4, (at, until), "Total", (9, x, y), tags, word, colour, tier)


def _combo_events(combo: Combo, total: bool, config: OverlayConfig) -> list[Event]:
    events: list[Event] = []
    tricks = combo.tricks
    middle, chain_y, points_y, name_y = _layout(config)
    width = config.box[2] - 120
    over = combo.end + config.tally_hold_s
    before = -2
    fire_from: tuple[float, int] | None = None
    for k, trick in enumerate(tricks):
        start = trick.end
        last = k + 1 == len(tricks)
        end = over if last else tricks[k + 1].end
        landed = tricks[: k + 1]
        so_far = combo_points(landed)
        tier = tier_of(so_far, landed)
        word, colour = word_for(so_far, landed)
        up = tier > before and tier >= 0
        # The name pops in as the trick lands, white with a glow in the streak's colour.
        name = _escape(title(trick.name).upper())
        until = min(start + config.name_hold_s, end)
        grow = 100 + 6 * max(0, tier)
        pop = (
            r"\fscx30\fscy30"
            rf"\t(0,100,\fscx{grow + 20}\fscy{grow + 20})\t(100,200,\fscx{grow}\fscy{grow})"
            r"\fad(0,200)"
        )
        loud = colour if tier >= 0 else LONE_COLOUR
        events.extend(_loud(1, (start, until), "Trick", (2, middle, name_y), pop, name, loud, tier))
        events.extend(_landing(start, trick.name, tier, (middle, name_y), colour, config))
        if up and tier >= 1:
            events.append(_flash(start, colour, tier, config))
        # The streak word in the corner, changing as each trick lands.
        # The last word gives way to the combo's result.
        word_end = combo.end + config.result_delay_s if last else end
        events.extend(_streak_word(start, word_end, tier, up, (word, colour), total, config))
        if tier >= HEAT_TIER and fire_from is None:
            fire_from = (start, tier)
        elif fire_from is not None and tier > fire_from[1]:
            events.append(Event(0, fire_from[0], start, "Heat", str(fire_from[1])))
            fire_from = (start, tier)
        before = tier
        # The running points and the chain, growing as each trick lands.
        multiplier = multiplier_of(landed)
        running = f"{_points(sum(repeat_values(landed)))}  x{multiplier}"
        fill = _colour(colour if tier >= 0 else "FFFFFF")
        place = rf"\pos({middle},{points_y}){SKEW}{SOFT}\1c{fill}\3c{_colour(INK)}"
        if last and combo.bailed:
            # It shows as it was, then shakes, goes grey and is struck out.
            bail = combo.end + 0.3
            events.append(Event(4, start, bail, "Combo", rf"{{{place}}}" + running))
            shake = "".join(
                rf"\t({t},{t + 40},\frz{a})" for t, a in ((0, 5), (40, -5), (80, 3), (120, 0))
            )
            grey = rf"{{{place}\s1\1c{_colour(BAIL_COLOUR)}{shake}\fad(0,400)}}"
            events.append(Event(4, bail, end, "Combo", grey + running))
        else:
            fade = r"\fad(0,400)" if last else ""
            bump = r"\fscx80\fscy80\t(0,110,\fscx112\fscy112)\t(110,200,\fscx100\fscy100)"
            bump += _shake(multiplier)
            events.append(Event(4, start, end, "Combo", rf"{{{place}{bump}{fade}}}" + running))
        shown = Combo(landed[-CHAIN_TRICKS:], 0, "", "").chain
        if len(landed) > CHAIN_TRICKS:
            shown = "... + " + shown
        size, chain = fit_chain(shown.upper(), width)
        fade = r"\fad(0,400)" if last else ""
        tag = rf"{{\an8\pos({middle},{chain_y}){SOFT}\fs{size}\3c{_colour(INK)}{fade}}}"
        events.append(Event(4, start, end, "Chain", tag + chain))
    if fire_from is not None and not combo.bailed:
        events.append(Event(0, fire_from[0], over, "Heat", str(fire_from[1])))
    return events


def _result_events(
    combo: Combo, total_before: int, total: bool, until: float, config: OverlayConfig
) -> list[Event]:
    """The streak's final word and points in the corner, fading, and the flight total
    counting up."""
    events: list[Event] = []
    start = combo.end + config.result_delay_s
    end = min(start + config.result_hold_s, until)
    colour = _colour(combo.colour)
    line = 1 if total else 0
    small = r"\fs64" if len(combo.tricks) < 2 or combo.bailed else r"\fs96"
    result = (
        rf"{{{_corner(config, line)}{SKEW}{small}\fad(0,1600)\1c{colour}\3c{_colour(INK)}}}"
        rf"{combo.word}{{\fs52\1c&HFFFFFF&}}  +{_points(combo.points)}"
    )
    events.append(Event(5, start, end, "Total", result))
    if not total:
        return events
    steps = max(1, config.count_steps)
    gold = _colour(GOLD)
    for k in range(steps):
        a = start + k * 0.5 / steps
        b = start + (k + 1) * 0.5 / steps if k + 1 < steps else math.inf
        value = total_before + round(combo.points * (k + 1) / steps)
        pulse = rf"\1c{gold}\t(0,300,\1c&HFFFFFF&)" if k + 1 == steps else rf"\1c{gold}"
        events.append(
            Event(8, a, b, "Total", rf"{{{_corner(config)}{pulse}}}SCORE {_points(value)}")
        )
    return events


def flight_events(
    run: ComboRun, *, total: bool = True, config: OverlayConfig | None = None
) -> list[Event]:
    """Every overlay event of a flight, on its own timeline. With ``total``, the flight's
    running score in the corner."""
    config = config or OverlayConfig()
    events: list[Event] = []
    before = 0
    for k, combo in enumerate(run.combos):
        # The result gives way to the next combo's streak word once that one starts.
        following = (
            run.combos[k + 1].tricks[1].end
            if k + 1 < len(run.combos) and len(run.combos[k + 1].tricks) > 1
            else math.inf
        )
        events.extend(_combo_events(combo, total, config))
        events.extend(_result_events(combo, before, total, following, config))
        before += combo.points
    if not total:
        return events
    # Each new total holds until the next combo starts banking, the first from the start.
    totals = [e for e in events if e.layer == 8]
    others = [e for e in events if e.layer != 8]
    first_bank = totals[0].start if totals else math.inf
    held = [Event(8, -math.inf, first_bank, "Total", rf"{{{_corner(config)}}}SCORE 0")]
    for k, event in enumerate(totals):
        following = totals[k + 1].start if k + 1 < len(totals) else math.inf
        held.append(Event(event.layer, event.start, min(event.end, following), "Total", event.text))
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

    def quoted(path: Path) -> str:
        text = path.resolve().as_posix().replace(":", r"\:").replace("'", r"\'")
        return f"'{text}'"

    return heat_filter(spans, box) + f"ass=filename={quoted(script)}:fontsdir={quoted(FONTS)}"
