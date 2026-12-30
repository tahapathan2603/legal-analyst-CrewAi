"""What a printed form says with shapes instead of words: letters in boxes, circles and squares to tick.

A PDF stores "24" in two boxes as two separate letters, which would be read as "2 4 years", and a
ticked circle as nothing but shapes, so that "Yes No" would look the same whichever was chosen.
Here the drawn shapes decide, never the words:

  boxed_words   letters that stand alone in boxes next to each other are one word
  tick_marks    ☑ chosen, ☐ not chosen, [?] something is drawn there but it is not clear what

Two marks on one line are needed before circles or squares count as something to tick. A single
dot is a bullet.
"""

from collections import defaultdict
from collections.abc import Sequence
from typing import NamedTuple

import pymupdf

from src.ingestion.layout import Line, union
from src.schemas.document import BBox

BOX = (8.0, 22.0)  # the height and width of a box for one letter, in points
MARK = (5.0, 16.0)  # of a circle or square to tick
DARK = 110  # of 255
TICKED, EMPTY = 0.08, 0.01  # share of dark dots inside a mark
CHOSEN, NOT_CHOSEN, UNCLEAR = "☑", "☐", "[?]"


class Letter(NamedTuple):
    text: str
    box: BBox
    size: float

    def inside(self, box: Sequence[float]) -> bool:
        x, y = (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2
        return box[0] <= x <= box[2] and box[1] <= y <= box[3]


class BoxedWord(NamedTuple):
    text: str
    box: BBox
    size: float
    letters: frozenset[BBox]


# --- Letters in boxes --------------------------------------------------------------------------

def _walls(drawings: Sequence[dict]) -> list[tuple[float, float, float]]:
    """(x, top, bottom) of the upright lines that are as high as one letter: lines, thin shapes, sides of rectangles."""
    walls = []
    for drawing in drawings:
        rect = drawing["rect"]
        if rect.width < 1.5:
            walls.append(((rect.x0 + rect.x1) / 2, rect.y0, rect.y1))
            continue
        for item in drawing["items"]:
            if item[0] == "l" and abs(item[1].x - item[2].x) < 1:
                walls.append((item[1].x, *sorted((item[1].y, item[2].y))))
            elif item[0] == "re":
                walls += [(x, item[1].y0, item[1].y1) for x in (item[1].x0, item[1].x1)]
    return [w for w in walls if BOX[0] <= w[2] - w[1] <= BOX[1]]


def boxed_words(drawings: Sequence[dict], letters: Sequence[Letter]) -> list[BoxedWord]:
    """Two or more boxes side by side, each with one letter or none."""
    words: list[BoxedWord] = []
    rows: list[list[tuple[float, float, float]]] = []
    for wall in sorted(_walls(drawings), key=lambda w: w[1]):
        if rows and abs(rows[-1][0][1] - wall[1]) < 1.5 and abs(rows[-1][0][2] - wall[2]) < 2:
            rows[-1].append(wall)
        else:
            rows.append([wall])
    taken: set[BBox] = set()
    for row in rows:
        top, bottom, edges = min(w[1] for w in row), max(w[2] for w in row), []
        for x in sorted(w[0] for w in row):
            if not edges or x - edges[-1] > 3:  # neighbouring boxes each have their own side
                edges.append(x)
        here = [l for l in letters if l.box not in taken and l.inside((edges[0], top, edges[-1], bottom))]
        run: list[list[Letter]] = []
        for a, b in [*zip(edges, edges[1:]), (0.0, 0.0)]:  # the last one ends the last run
            cell = [l for l in here if l.inside((a, top, b, bottom))]
            if BOX[0] <= b - a <= BOX[1] and len(cell) <= 1:  # some programs draw a narrower box for an "i"
                run.append(cell)
            else:
                words += _word(run)
                run = []
    for word in words:
        taken |= word.letters
    return words


def _word(run: list[list[Letter]]) -> list[BoxedWord]:
    filled = [cell[0] for cell in run if cell]
    if len(filled) < 2:
        return []
    text = "".join(cell[0].text if cell else " " for cell in run).strip()
    return [BoxedWord(text, union(l.box for l in filled), filled[0].size, frozenset(l.box for l in filled))]


def is_boxes(rows: Sequence[Sequence[str | None]]) -> bool:
    """A "table" whose cells hold one letter each: the boxes of a form."""
    cells = [c for row in rows for c in row if c]
    return sum(len(c) == 1 for c in cells) > 0.6 * len(cells)


# --- Circles and squares to tick --------------------------------------------------------------------

def _is_circle(drawing: dict) -> bool:
    return len(drawing["items"]) >= 3 and all(i[0] == "c" for i in drawing["items"])


def _is_square(drawing: dict) -> bool:
    kinds = [i[0] for i in drawing["items"]]
    return kinds in (["re"], ["qu"]) or (len(kinds) in (3, 4) and set(kinds) == {"l"})


def tick_marks(page: pymupdf.Page, drawings: Sequence[dict], words: Sequence[BoxedWord]) -> list[Line]:
    shapes: list[tuple[str, pymupdf.Rect]] = []
    for drawing in drawings:
        r = drawing["rect"]
        if not (MARK[0] <= r.width <= MARK[1] and MARK[0] <= r.height <= MARK[1] and abs(r.width - r.height) < 1.5):
            continue
        kind = "circle" if _is_circle(drawing) else "square" if _is_square(drawing) else None
        if kind and not any(abs(r.x0 - o.x0) < 3 and abs(r.y0 - o.y0) < 3 for _, o in shapes):  # an outline and its filling
            shapes.append((kind, r))
    boxes = [pymupdf.Rect(w.box) + (-6, -4, 6, 4) for w in words]
    alone = [(k, r) for k, r in shapes if not any(b.intersects(r) for b in boxes) and not any(
        o is not r and k == "square" and (o + (-2, -2, 2, 2)).intersects(r) for _, o in shapes)]  # squares that touch are a grid
    rows: dict[tuple[str, int], list[pymupdf.Rect]] = defaultdict(list)
    for kind, r in alone:
        near = next((key for key, others in rows.items() if key[0] == kind and abs(others[0].y0 - r.y0) < 4), (kind, len(rows)))
        rows[near].append(r)
    sizes = {(kind, round(r.width)) for (kind, _), row in rows.items() if len(row) >= 2 for r in row}
    return [Line(_state(page, r), tuple(round(v, 1) for v in r), max(r.height, 8)) for (kind, _), row in rows.items() for r in row
            if any(kind == k and abs(r.width - size) <= 1 for k, size in sizes)]


def _state(page: pymupdf.Page, mark: pymupdf.Rect) -> str:
    """Whatever the mark is made of (a dot, a cross, a letter): is there something dark inside?"""
    edge = 0.2 * mark.width  # not the outline itself
    dots = page.get_pixmap(clip=mark + (edge, edge, -edge, -edge), dpi=200, colorspace=pymupdf.csGRAY, alpha=False).samples
    dark = sum(v < DARK for v in dots) / max(len(dots), 1)
    return CHOSEN if dark >= TICKED else NOT_CHOSEN if dark <= EMPTY else UNCLEAR
