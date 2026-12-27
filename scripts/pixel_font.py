"""Make the score overlay's two fonts from Jersey 10 (SIL Open Font License):

    uv run --with fonttools python scripts/pixel_font.py Jersey10-Regular.ttf

"FlowFlight Pixel" is Jersey 10 with a line exactly 20 of its pixels high, so a font size of
20 x N draws every font pixel N pixels wide and nothing lands between two pixels.
"FlowFlight Pixel Ink" is the same letters grown by one pixel all round and one more below: put
under the first in a dark colour, it is an outline and a hard shadow with square corners,
which a subtitle's own outline (round corners) can't draw.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

CELL = 75  # font units in one pixel of Jersey 10
ASCENT, DESCENT = 15 * CELL, 5 * CELL
FONTS = Path(__file__).parent.parent / "src" / "fpvedit" / "app" / "fonts"

Cells = set[tuple[int, int]]
Edges = dict[tuple[int, int], list[tuple[int, int]]]


def cells_of(font: TTFont, name: str) -> Cells:
    """The pixels a glyph fills, found by counting the outline's turns round each one."""
    glyphs = font.getGlyphSet()
    pen = DecomposingRecordingPen(glyphs)
    glyphs[name].draw(pen)
    uprights: list[tuple[float, float, float]] = []
    points: list[tuple[float, float]] = []
    for op, args in pen.value:
        if op in ("moveTo", "lineTo"):
            points.append(args[0])
        elif op == "closePath":
            for (x0, y0), (x1, y1) in zip(points, [*points[1:], points[0]], strict=True):
                if x0 == x1 and y0 != y1:
                    uprights.append((x0, y0, y1))
            points = []
        else:
            raise ValueError(f"{name} has curves")
    if not uprights:
        return set()
    columns = range(
        int(min(x for x, *_ in uprights) // CELL), int(max(u[0] for u in uprights) // CELL) + 1
    )
    rows = range(
        int(min(min(u[1:]) for u in uprights) // CELL),
        int(max(max(u[1:]) for u in uprights) // CELL) + 1,
    )
    filled: Cells = set()
    for row in rows:
        y = (row + 0.5) * CELL
        for column in columns:
            x = (column + 0.5) * CELL
            winding = sum(
                (1 if b > a else -1)
                for at, a, b in uprights
                if at > x and min(a, b) < y < max(a, b)
            )
            if winding:
                filled.add((column, row))
    return filled


def inked(cells: Cells) -> Cells:
    """The pixels grown by one all round and one more below, with no holes left inside."""
    grown = {(x + dx, y + dy) for x, y in cells for dx in (-1, 0, 1) for dy in (-2, -1, 0, 1)}
    left, right = min(x for x, _ in grown) - 1, max(x for x, _ in grown) + 1
    low, high = min(y for _, y in grown) - 1, max(y for _, y in grown) + 1
    outside, edge = {(left, low)}, [(left, low)]
    while edge:
        x, y = edge.pop()
        for at in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if left <= at[0] <= right and low <= at[1] <= high and at not in outside | grown:
                outside.add(at)
                edge.append(at)
    every = {(x, y) for x in range(left, right + 1) for y in range(low, high + 1)}
    return every - outside


def draw(cells: Cells) -> TTGlyphPen:
    """The outline round ``cells``, clockwise, holes the other way."""
    edges: Edges = {}
    for x, y in cells:
        for beside, start, end in (
            ((x, y + 1), (x, y + 1), (x + 1, y + 1)),
            ((x + 1, y), (x + 1, y + 1), (x + 1, y)),
            ((x, y - 1), (x + 1, y), (x, y)),
            ((x - 1, y), (x, y), (x, y + 1)),
        ):
            if beside not in cells:
                edges.setdefault(start, []).append(end)
    pen = TTGlyphPen(None)
    while edges:
        first = at = min(edges)
        path = [first]
        while True:
            following = edges[at].pop()
            if not edges[at]:
                del edges[at]
            at = following
            if at == first:
                break
            path.append(at)
        corners = [
            p
            for k, p in enumerate(path)
            if not (
                path[k - 1][0] == p[0] == path[(k + 1) % len(path)][0]
                or path[k - 1][1] == p[1] == path[(k + 1) % len(path)][1]
            )
        ]
        pen.moveTo((corners[0][0] * CELL, corners[0][1] * CELL))
        for x, y in corners[1:]:
            pen.lineTo((x * CELL, y * CELL))
        pen.closePath()
    return pen


def build(source: Path, family: str, ink: bool) -> Path:
    font = TTFont(source)
    drawn = {name: cells_of(font, name) for name in font.getGlyphOrder()}
    for name, cells in drawn.items():
        glyph = draw(inked(cells) if ink and cells else cells).glyph()
        font["glyf"][name] = glyph
        glyph.recalcBounds(font["glyf"])
        font["hmtx"][name] = (font["hmtx"][name][0], getattr(glyph, "xMin", 0))
    # A size of 20 x N makes each of its pixels exactly N wide, not nearly.
    font["head"].unitsPerEm = ASCENT + DESCENT
    hhea, os2 = font["hhea"], font["OS/2"]
    hhea.ascent = os2.usWinAscent = os2.sTypoAscender = ASCENT
    hhea.descent = os2.sTypoDescender = -DESCENT
    os2.usWinDescent = DESCENT
    hhea.lineGap = os2.sTypoLineGap = 0
    for table in ("GPOS", "GSUB", "GDEF", "fpgm", "prep", "cvt ", "gasp", "DSIG", "STAT"):
        if table in font:
            del font[table]
    for record in font["name"].names:
        if record.nameID in (1, 3, 4, 16):
            record.string = family
        elif record.nameID == 6:
            record.string = family.replace(" ", "") + "-Regular"
    path = FONTS / f"{family.replace(' ', '')}.ttf"
    font.save(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make the score overlay's pixel fonts.")
    parser.add_argument("source", type=Path, help="Jersey10-Regular.ttf from Google Fonts")
    given = parser.parse_args().source
    print(build(given, "FlowFlight Pixel", ink=False))
    print(build(given, "FlowFlight Pixel Ink", ink=True))
