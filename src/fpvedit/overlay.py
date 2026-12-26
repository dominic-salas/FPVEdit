"""The combo score drawn over a flight: an ASS subtitle script that FFmpeg's ``ass`` filter
(libass, in the bundled FFmpeg) burns into the picture, so no new dependency.

A trick's name pops in as it lands, above the combo's running points ("1,000  x4") and
its tally ("Back flip 250 x3 + Yaw spin 250"), all along the bottom. A long tally first
shrinks, then wraps onto more lines, and lines past the bottom are cut off. When a combo
ends, its rating word and points show small in the top corner and fade, and the flight
total there counts up. The script is drawn on the recording's own picture before it is
scaled (`render.build_filter_graph`), so the text stays inside a 4:3 picture and is as
soft as the footage around it.

It is loud on purpose, like a skating game: a chunky signage font (Bungee), sparks that
burst out of each name as it lands, a split-colour glitch on the name and a flash of
static lines across the picture, and points that shake harder as the multiplier climbs.
The sparks and static are placed by a seeded generator, so the same flight always draws
the same overlay.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fpvedit.combo import Combo, ComboRun, title

FONT = "Bungee"  # app/fonts/Bungee.ttf (SIL Open Font License)
FONTS = Path(__file__).parent / "app" / "fonts"
# Outline colours the trick names cycle through (RRGGBB).
TRICK_COLOURS = ("FF2D95", "FFE135", "57FF6B", "7CF2FF", "FF7A1A", "B36BFF")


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
        "108,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,2,0,1,5,4,2,40,40,40,1",
    ),
    (
        "Combo",
        "112,&H0035E1FF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,2,0,1,5,4,2,40,40,40,1",
    ),
    (
        "Chain",
        "84,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,1,0,1,4,3,8,40,40,40,1",
    ),
    (
        "Total",
        "92,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,2,0,1,5,3,9,50,50,40,1",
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

SKEW = r"\fax-0.12"  # a forward lean on every word
SOFT = r"\blur0.7"  # as soft as the footage, not crisper than it
CHAIN_EM = 0.3  # about how wide one letter of the tally is, in font sizes (Bungee)
CHAIN_SIZES = (84, 52)  # the tally's largest and smallest font size
BAIL_COLOUR = "FF3B3B"
SPARKS = 14  # sparks per landed trick
STATIC_LINES = 7  # static lines across the picture as a trick lands


@dataclass(frozen=True)
class Event:
    layer: int
    start: float  # seconds on the flight's own timeline
    end: float
    style: str
    text: str


def fit_chain(chain: str, width: float) -> tuple[int, str]:
    """The font size and text (lines split by ``\\N``) for a tally ``width`` wide: one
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
    """Where things go: the middle, the tally's top, the points' and the name's bottoms."""
    x, y, width, height = config.box
    tally = y + round(height * 0.865)
    return x + width // 2, tally, tally - 10, tally - 86


def _clip(config: OverlayConfig) -> str:
    x, y, width, height = config.box
    return rf"\clip({x},{y},{x + width},{y + height})"


def _sparks(at: float, x: int, y: int, colour: str, config: OverlayConfig) -> list[Event]:
    """Sparks bursting out from (x, y) as a trick lands, falling a little as they fade."""
    rng = random.Random(round(at * 1000))  # noqa: S311 (placement, not security)
    events = []
    for _ in range(SPARKS):
        angle = rng.uniform(math.pi * 1.05, math.pi * 1.95)  # upwards and to the sides
        reach = rng.uniform(120, 340)
        dx, dy = math.cos(angle) * reach, math.sin(angle) * reach * 0.6
        x0, y0 = x + rng.randint(-160, 160), y - rng.randint(0, 30)
        x1, y1 = round(x0 + dx), round(y0 + dy + rng.uniform(40, 120))
        size = rng.randint(9, 18)
        life = rng.randint(380, 700)
        shape = f"m 0 0 l {size} {size // 2} l 0 {size} l {-size} {size // 2}"
        tags = (
            rf"\an5\move({x0},{y0},{x1},{y1},0,{life}){_clip(config)}"
            rf"\bord0\shad0\blur1.5\1c{colour}\fad(0,{life // 2})\p1"
        )
        events.append(Event(6, at, at + life / 1000, "Trick", f"{{{tags}}}{shape}"))
    return events


def _static(at: float, config: OverlayConfig) -> list[Event]:
    """A flash of thin static lines across the picture, like a bad video signal."""
    rng = random.Random(round(at * 1000) + 7)  # noqa: S311 (placement, not security)
    x, y, width, height = config.box
    events = []
    for _ in range(STATIC_LINES):
        top = y + rng.randint(0, height - 8)
        tall = rng.randint(2, 7)
        left = x + rng.randint(0, width // 3)
        long = rng.randint(width // 4, width - (left - x))
        flash = rng.uniform(0.0, 0.12)
        alpha = rng.choice(("60", "80", "A0"))
        tags = rf"\an7\pos({left},{top}){_clip(config)}\bord0\shad0\1c&HFFFFFF&\1a&H{alpha}&\p1"
        bar = f"m 0 0 l {long} 0 l {long} {tall} l 0 {tall}"
        events.append(Event(7, at + flash, at + flash + 0.07, "Trick", f"{{{tags}}}{bar}"))
    return events


def _shake(multiplier: int) -> str:
    """The points line shakes harder the higher the multiplier."""
    if multiplier < 3:
        return ""
    angle = min(8, multiplier - 1)
    steps = ((0, angle), (50, -angle), (100, angle / 2), (150, 0))
    return "".join(rf"\t({t},{t + 50},\frz{a:g})" for t, a in steps)


def _combo_events(combo: Combo, config: OverlayConfig) -> list[Event]:
    events: list[Event] = []
    tricks = combo.tricks
    middle, tally_y, points_y, name_y = _layout(config)
    width = config.box[2] - 120
    over = combo.end + config.tally_hold_s
    for k, trick in enumerate(tricks):
        start = trick.end
        last = k + 1 == len(tricks)
        end = over if last else tricks[k + 1].end
        # The name pops in as the trick lands.
        colour = _colour(TRICK_COLOURS[k % len(TRICK_COLOURS)])
        name = _escape(title(trick.name).upper())
        until = min(start + config.name_hold_s, end)
        pop = (
            rf"\pos({middle},{name_y}){SKEW}{SOFT}\fscx30\fscy30"
            r"\t(0,100,\fscx118\fscy118)\t(100,200,\fscx100\fscy100)\fad(0,200)"
        )
        glow = rf"{{{pop}\bord12\blur8\3c{colour}\1a&HFF&}}"
        events.append(Event(1, start, until, "Trick", glow + name))
        events.append(Event(2, start, until, "Trick", rf"{{{pop}\3c{colour}}}" + name))
        # A split-colour glitch on the name, the sparks and a flash of static.
        for shift, tint in ((-9, "&H3B3BFF&"), (9, "&HFFF27C&")):
            ghost = (
                rf"{{\pos({middle + shift},{name_y}){SKEW}\bord0\shad0\1c{tint}\1a&H50&"
                r"\t(0,60,\1a&HA0&)\t(60,120,\1a&H40&)\t(120,200,\1a&HFF&)}"
            )
            events.append(Event(0, start, min(start + 0.2, until), "Trick", ghost + name))
        events.extend(_sparks(start, middle, name_y - 30, colour, config))
        events.extend(_static(start, config))
        # The running points and the tally, growing as each trick lands.
        so_far = Combo(tricks[: k + 1], 0, "", "FFFFFF")
        base = sum(t.points for t in so_far.tricks)
        running = f"{_points(base)}  x{so_far.multiplier}"
        place = rf"\pos({middle},{points_y}){SKEW}{SOFT}"
        if last and combo.bailed:
            # It shows as it was, then shakes, turns red and is struck out.
            bail = combo.end + 0.3
            events.append(Event(4, start, bail, "Combo", rf"{{{place}}}" + running))
            shake = "".join(
                rf"\t({t},{t + 40},\frz{a})" for t, a in ((0, 5), (40, -5), (80, 3), (120, 0))
            )
            red = rf"{{{place}\s1\1c{_colour(BAIL_COLOUR)}{shake}\fad(0,400)}}"
            events.append(Event(4, bail, end, "Combo", red + running))
        else:
            fade = r"\fad(0,400)" if last else ""
            bump = r"\fscx80\fscy80\t(0,110,\fscx110\fscy110)\t(110,200,\fscx100\fscy100)"
            bump += _shake(so_far.multiplier)
            events.append(Event(4, start, end, "Combo", rf"{{{place}{bump}{fade}}}" + running))
        size, chain = fit_chain(so_far.chain, width)
        fade = r"\fad(0,400)" if last else ""
        tag = rf"{{\an8\pos({middle},{tally_y}){SOFT}\fs{size}{fade}}}"
        events.append(Event(4, start, end, "Chain", tag + chain))
    return events


def _corner(config: OverlayConfig, line: int = 0) -> str:
    """Tags that put text in the picture's top right corner, ``line`` lines down."""
    x, y, width, _ = config.box
    return rf"\an9\pos({x + width - 40},{y + 30 + 66 * line}){SOFT}"


def _result_events(
    combo: Combo, total_before: int, total: bool, config: OverlayConfig
) -> list[Event]:
    """The rating word and points in the corner, fading, and the flight total counting up."""
    events: list[Event] = []
    start = combo.end + config.result_delay_s
    end = start + config.result_hold_s
    colour = _colour(BAIL_COLOUR if combo.bailed else combo.colour)
    result = (
        rf"{{{_corner(config, 1 if total else 0)}\fad(150,1600)\1c{colour}}}{combo.word}"
        rf"  {{\1c&HFFFFFF&}}+{_points(combo.points)}"
    )
    events.append(Event(5, start, end, "Total", result))
    if not total:
        return events
    steps = max(1, config.count_steps)
    for k in range(steps):
        a = start + k * 0.5 / steps
        b = start + (k + 1) * 0.5 / steps if k + 1 < steps else math.inf
        value = total_before + round(combo.points * (k + 1) / steps)
        pulse = r"\1c&H35E1FF&\t(0,300,\1c&HFFFFFF&)" if k + 1 == steps else r"\1c&H35E1FF&"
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
    for combo in run.combos:
        events.extend(_combo_events(combo, config))
        events.extend(_result_events(combo, before, total, config))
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
    lines = [header.rstrip()]
    events: dict[int, list[Event]] = {}
    offset = 0.0
    for run, low, high in parts:
        if id(run) not in events:
            events[id(run)] = flight_events(run, total=total, config=config)
        for event in events[id(run)]:
            start, end = max(event.start, low), min(event.end, high)
            if end - start >= 0.01:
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
    """The ``-vf`` filter that burns ``script`` in, with the bundled fonts."""

    def escaped(text: str, special: str) -> str:
        return "".join(f"\\{c}" if c in special else c for c in text)

    def quoted(path: Path) -> str:
        # FFmpeg unescapes twice: once as the filter's option value (\ ' :), then as
        # part of the filter graph (\ ' [ ] , ;). Escape for the inner level first.
        return escaped(escaped(path.resolve().as_posix(), "\\':"), "\\'[],;")

    return f"ass=filename={quoted(script)}:fontsdir={quoted(FONTS)}"
