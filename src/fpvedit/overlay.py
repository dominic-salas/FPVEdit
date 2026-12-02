"""The combo score drawn over a flight: an ASS subtitle script that FFmpeg's ``ass`` filter
(libass, in the bundled FFmpeg) burns into the picture, so no new dependency.

Each trick's name pops in big as it starts, its points fly up as it lands, the combo's
chain and running points build along the bottom, and when the combo ends its rating word
slams in over a spinning starburst while the points bank into the flight total in the
corner. A bailed combo shakes and drops in red. It is meant to be loud.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fpvedit.combo import Combo, ComboRun, Trick, shorten_chain, title

FONT = "Instrument Sans"
FONTS = Path(__file__).parent / "app" / "fonts"
# Outline colours the trick names cycle through (RRGGBB).
TRICK_COLOURS = ("FF2D95", "FFE135", "57FF6B", "7CF2FF", "FF7A1A", "B36BFF")


@dataclass(frozen=True)
class OverlayConfig:
    lead_s: float = 0.15  # a trick's name shows this long before the turn starts
    name_hold_s: float = 1.1  # ... and stays this long after it ends
    word_delay_s: float = 0.25  # after a combo's last trick
    word_hold_s: float = 1.8
    count_steps: int = 12  # the flight total rolls up in this many steps
    # The script's own canvas, the video's shape; libass scales it to the video's size.
    width: int = 1920
    height: int = 1080


VERTICAL = OverlayConfig(width=1080, height=1920)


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


def starburst(points: int = 14, outer: float = 330.0, inner: float = 170.0) -> str:
    """An ASS vector drawing of a spiky star centred on (0, 0)."""
    corners = []
    for k in range(points * 2):
        radius = outer if k % 2 == 0 else inner
        angle = math.pi * k / points
        corners.append((round(radius * math.cos(angle)), round(radius * math.sin(angle))))
    (x0, y0), rest = corners[0], corners[1:]
    return f"m {x0} {y0} l " + " ".join(f"{x} {y}" for x, y in rest)


# Name, then everything after the font: size, colours (primary, secondary, outline, shadow),
# bold, italic, underline, strike, scale x/y, spacing, angle, border style, outline, shadow,
# alignment, margins (left, right, vertical), encoding.
STYLES = (
    (
        "Trick",
        "104,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,8,7,5,40,40,40,1",
    ),
    (
        "Gain",
        "70,&H0035E1FF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,6,5,5,40,40,40,1",
    ),
    (
        "Chain",
        "60,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,-1,0,0,0,100,100,1,0,1,5,4,2,80,80,70,1",
    ),
    (
        "Combo",
        "84,&H0035E1FF,&H00FFFFFF,&H00000000,&HA0000000,-1,0,0,0,100,100,2,0,1,7,6,2,80,80,128,1",
    ),
    (
        "Word",
        "210,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,-1,0,0,0,100,100,6,0,1,12,10,5,40,40,40,1",
    ),
    ("Burst", "20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"),
    (
        "Total",
        "58,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,-1,0,0,0,100,100,2,0,1,6,4,9,60,60,50,1",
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

SKEW = r"\fax-0.18"  # a forward lean on every word


@dataclass(frozen=True)
class Event:
    layer: int
    start: float  # seconds on the flight's own timeline
    end: float
    style: str
    text: str


def _event(layer: int, start: float, end: float, style: str, text: str) -> Event:
    return Event(layer, start, end, style, text)


CHAIN_CHAR_PX = 30  # about how wide one letter of the chain is on the canvas


def _trick_events(trick: Trick, index: int, until: float, config: OverlayConfig) -> list[Event]:
    start = trick.start - config.lead_s
    end = min(trick.end + config.name_hold_s, until)
    if end <= start:
        return []
    colour = TRICK_COLOURS[index % len(TRICK_COLOURS)]
    name = _escape(title(trick.name).upper())
    x = config.width // 2 + (60 if index % 2 else -60)
    y = round(config.height * 0.28)
    pop = (
        rf"\pos({x},{y}){SKEW}\frz{-9 if index % 2 else 9}\fscx15\fscy15"
        r"\t(0,110,\fscx140\fscy140\frz0)\t(110,230,\fscx100\fscy100)\fad(0,220)"
    )
    glow = rf"{{{pop}\bord22\blur14\3c{_colour(colour)}\1a&HFF&\shad0}}"
    crisp = rf"{{{pop}\3c{_colour(colour)}\1c&HFFFFFF&}}"
    events = [
        _event(1, start, end, "Trick", glow + name),
        _event(2, start, end, "Trick", crisp + name),
    ]
    landed = trick.end
    gain = f"+{_points(trick.points)}" + (" CLEAN" if trick.clean and trick.turns else "")
    fly = (
        rf"{{\move({x},{y + 190},{x},{y + 115},0,500){SKEW}\fscx40\fscy40"
        r"\t(0,120,\fscx115\fscy115)\t(120,240,\fscx100\fscy100)\fad(0,300)}"
    )
    events.append(_event(3, landed, landed + 0.9, "Gain", fly + gain))
    return events


def _combo_events(combo: Combo, total_before: int, config: OverlayConfig) -> list[Event]:
    events: list[Event] = []
    tricks = combo.tricks
    word_at = combo.end + config.word_delay_s
    # The chain and running points along the bottom, growing as each trick lands.
    for k, trick in enumerate(tricks):
        start = trick.end
        end = tricks[k + 1].end if k + 1 < len(tricks) else word_at
        part = Combo(tricks[: k + 1], 0, "", "FFFFFF")
        base = sum(t.points for t in tricks[: k + 1])
        bump = r"{\fscx70\fscy70\t(0,120,\fscx112\fscy112)\t(120,220,\fscx100\fscy100)}"
        chain = shorten_chain(part.chain, round(config.width / CHAIN_CHAR_PX))
        events.append(_event(4, start, end, "Chain", bump + _escape(chain)))
        running = rf"{{{SKEW}\fscx70\fscy70\t(0,120,\fscx118\fscy118)\t(120,220,\fscx100\fscy100)}}"
        events.append(_event(4, start, end, "Combo", running + f"{_points(base)}  x{k + 1}"))
    start, end = word_at, word_at + config.word_hold_s
    colour = combo.colour
    middle, level = config.width // 2, config.height // 2
    centre = rf"\pos({middle},{level - 20})"
    if combo.bailed:
        shake = "".join(
            rf"\t({t},{t + 40},\frz{a})"
            for t, a in ((0, 7), (40, -7), (80, 5), (120, -4), (160, 0))
        )
        text = (
            rf"{{{centre}{SKEW}\1c{_colour(colour)}{shake}\t(900,1600,\frz-14\fscy60\alpha&HFF&)}}"
        )
        events.append(_event(6, start, end, "Word", text + combo.word))
        lost = sum(t.points for t in tricks) * len(tricks)
        strike = rf"{{\pos({middle},{level + 130})\s1\1c{_colour(colour)}\fad(0,300)}}"
        events.append(_event(6, start, end, "Combo", strike + _points(lost)))
        return events
    burst = (
        rf"{{\an7{centre}\p1\1c{_colour(colour)}\1a&H30&\fscx10\fscy10"
        r"\t(0,160,\fscx100\fscy100)\t(0,1800,\frz200)\fad(0,350)}"
    )
    events.append(_event(5, start, end, "Burst", burst + starburst()))
    inner = (
        rf"{{\an7{centre}\p1\1c&HFFFFFF&\1a&H60&\fscx10\fscy10\frz15"
        r"\t(0,200,\fscx70\fscy70)\t(0,1800,\frz-160)\fad(0,350)}"
    )
    events.append(_event(5, start, end, "Burst", inner + starburst(10, 300, 210)))
    slam = (
        rf"{centre}{SKEW}\fscx330\fscy330\alpha&HFF&\t(0,130,\fscx100\fscy100\alpha&H00&)"
        r"\t(130,170,\frz5)\t(170,210,\frz-4)\t(210,250,\frz2)\t(250,290,\frz0)"
        r"\t(1300,1800,\fscx125\fscy125\alpha&HFF&)"
    )
    events.append(
        _event(
            6,
            start,
            end,
            "Word",
            rf"{{{slam}\bord30\blur18\3c{_colour(colour)}\1a&HFF&}}" + combo.word,
        )
    )
    events.append(_event(7, start, end, "Word", rf"{{{slam}\1c{_colour(colour)}}}" + combo.word))
    points = (
        rf"{{\pos({middle},{level + 150}){SKEW}\fscx20\fscy20"
        r"\t(80,220,\fscx120\fscy120)\t(220,320,\fscx100\fscy100)\fad(0,300)}"
    )
    events.append(_event(7, start, end, "Combo", points + _points(combo.points)))
    # The flight total rolls up to its new value.
    steps = max(1, config.count_steps)
    for k in range(steps):
        a = start + 0.3 + k * 0.5 / steps
        b = start + 0.3 + (k + 1) * 0.5 / steps if k + 1 < steps else math.inf
        value = total_before + round(combo.points * (k + 1) / steps)
        pulse = r"{\1c&H35E1FF&\t(0,300,\1c&HFFFFFF&)}" if k + 1 == steps else r"{\1c&H35E1FF&}"
        events.append(_event(8, a, b, "Total", pulse + f"SCORE {_points(value)}"))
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
        for k, trick in enumerate(combo.tricks):
            following = (
                combo.tricks[k + 1].start - config.lead_s
                if k + 1 < len(combo.tricks)
                else combo.end + config.word_delay_s
            )
            events.extend(_trick_events(trick, k, following, config))
        events.extend(_combo_events(combo, before, config))
        before += combo.points
    if not total:
        return [e for e in events if e.style != "Total"]
    # Each new total holds until the next combo starts banking, the first from the start.
    totals = [e for e in events if e.style == "Total"]
    others = [e for e in events if e.style != "Total"]
    first_bank = totals[0].start if totals else math.inf
    held = [_event(8, -math.inf, first_bank, "Total", "SCORE 0")]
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

    def quoted(path: Path) -> str:
        text = path.resolve().as_posix().replace(":", r"\:").replace("'", r"\'")
        return f"'{text}'"

    return f"ass=filename={quoted(script)}:fontsdir={quoted(FONTS)}"
