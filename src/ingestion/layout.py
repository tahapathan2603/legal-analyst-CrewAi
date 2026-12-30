"""From lines on a page to paragraphs in reading order. Geometry only: no words are interpreted.

A PDF stores letters at positions. It does not say which lines form a paragraph, or that a
page has two columns. These rules work it out from distances, line ends and numbers at the
start of a line. Used for the text of a PDF and for the lines an OCR program finds.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from statistics import median

from src.ingestion.numbering import parse_marker
from src.schemas.document import BBox

COLUMN_ROWS = 4  # shorter blocks side by side are signatures or "Name: ..." pairs, which are read across
COLUMN_FILL = 0.6  # lines of running text fill their column; labels and values often do not
COLUMN_RUNS = 0.25  # share of its lines that start in the middle of a sentence
SHORT_LINE = 0.85  # a line that ends before this share of the width was ended on purpose
_ENDS = re.compile(r"[.;:,!?।|]['\"”’)]*$|[;,.]\s*(?:and|or)$|[-–—]$", re.IGNORECASE)
_FULL_STOP = re.compile(r"[.:;।]['\"”’)]*$")
_REFERS = re.compile(r"\b(?:clauses?|sections?|sub-?sections?|sub-?clauses?|articles?|paragraphs?|paras?|schedules?|rules?|nos?\.?|under|and|or|to|of)$", re.IGNORECASE)
_GOES_ON = re.compile(r"^\s*(?:of|above|below|hereof|herein|hereinabove|and|or|to|shall|is|was|has)\b")


@dataclass
class Line:
    """Words printed on one line without a wide gap."""

    text: str
    box: BBox
    size: float  # of the letters; for OCR, the height of the line
    bold: bool = False
    confidence: float | None = None

    @property
    def middle(self) -> float:
        return (self.box[1] + self.box[3]) / 2


@dataclass
class Row:
    """Everything at one height: often "4.1" and, after a gap, the sentence it numbers."""

    lines: list[Line]

    @property
    def text(self) -> str:
        out = self.lines[0].text.strip()
        for before, line in zip(self.lines, self.lines[1:]):
            gap = (line.box[0] - before.box[2]) / line.size
            joined = gap < 0.1 and not (before.text.endswith(" ") or line.text.startswith(" "))  # a word in two pieces
            out += ("" if joined else "\t" if gap > 2.5 else " ") + line.text.strip()
        return out

    @property
    def box(self) -> BBox:
        return union(l.box for l in self.lines)

    @property
    def size(self) -> float:
        return max(self.lines, key=lambda l: len(l.text)).size

    @property
    def bold(self) -> bool:
        return all(l.bold for l in self.lines if re.search(r"\w", l.text))


@dataclass
class Paragraph:
    rows: list[Row]
    in_column: bool = False
    basis: str | None = None
    text: str = field(init=False)
    box: BBox = field(init=False)

    def __post_init__(self) -> None:
        self.text = "\n".join(r.text for r in self.rows)
        self.box = union(r.box for r in self.rows)

    @property
    def size(self) -> float:
        return median(r.size for r in self.rows)

    @property
    def bold(self) -> bool:
        return all(r.bold for r in self.rows)

    @property
    def confidence(self) -> float | None:
        """Of the OCR program's word scores, longer lines counting more."""
        lines = [l for r in self.rows for l in r.lines if l.confidence is not None]
        total = sum(len(l.text) for l in lines)
        return round(sum(l.confidence * len(l.text) for l in lines) / total, 3) if total else None


def union(boxes) -> BBox:
    boxes = list(boxes)
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def to_rows(lines: Sequence[Line]) -> list[Row]:
    rows: list[Row] = []
    for line in sorted(lines, key=lambda l: (l.middle, l.box[0])):
        for row in rows[-3:][::-1]:
            top, bottom = max(row.box[1], line.box[1]), min(row.box[3], line.box[3])
            smaller = min(row.box[3] - row.box[1], line.box[3] - line.box[1])
            slack = 0.7 * line.size  # pieces of a line may overlap by a letter
            beside = all(line.box[0] >= l.box[2] - slack or line.box[2] <= l.box[0] + slack for l in row.lines)
            if bottom - top > 0.5 * smaller and beside:
                row.lines.append(line)
                break
        else:
            rows.append(Row([line]))
    for row in rows:
        row.lines.sort(key=lambda l: l.box[0])
    return sorted(rows, key=lambda r: r.box[1])


def _gaps(row: Row, left: float, right: float) -> list[tuple[float, float]]:
    """Empty stretches of the row in the middle of the text area."""
    low, high = left + 0.25 * (right - left), left + 0.75 * (right - left)
    edges = [low, *(x for l in row.lines for x in (max(low, min(high, l.box[0])), max(low, min(high, l.box[2])))), high]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a > 8]


def split_columns(rows: Sequence[Row]) -> list[tuple[bool, list[Row]]]:
    """(is a column, rows) in reading order. Columns are read one after the other; everything else across."""
    if not rows:
        return []
    left, right = min(r.box[0] for r in rows), max(r.box[2] for r in rows)
    out: list[tuple[bool, list[Row]]] = []
    i, plain = 0, []
    while i < len(rows):
        free, j = _gaps(rows[i], left, right), i
        while j < len(rows):
            both = [(max(a, c), min(b, d)) for a, b in free for c, d in _gaps(rows[j], left, right) if min(b, d) - max(a, c) > 8]
            if not both:
                break
            free, j = both, j + 1
        cut = next((c for c in ((a + b) / 2 for a, b in free) if _is_columns(rows[i:j], c)), None)
        if cut is None:
            plain.append(rows[i])
            i += 1
            continue
        if plain:
            out.append((False, plain))
        sides = ([l for r in rows[i:j] for l in r.lines if l.box[2] <= cut], [l for r in rows[i:j] for l in r.lines if l.box[2] > cut])
        out += [(True, to_rows(side)) for side in sides]
        i, plain = j, []
    if plain:
        out.append((False, plain))
    return out


def _is_columns(rows: Sequence[Row], cut: float) -> bool:
    """Two columns of running text. A form is not: its labels stand on the left and their values on the right, and
    read one side after the other nobody could tell which value belongs to "Annual Interest Rate"."""
    for side in ([l for r in rows for l in r.lines if l.box[2] <= cut], [l for r in rows for l in r.lines if l.box[2] > cut]):
        side_rows = to_rows(side)
        if len(side_rows) < COLUMN_ROWS:
            return False
        width = max(r.box[2] for r in side_rows) - min(r.box[0] for r in side_rows)
        if width < 60 or median(sum(l.box[2] - l.box[0] for l in r.lines) for r in side_rows) < COLUMN_FILL * width:
            return False
        if not _runs_on([r.text for r in side_rows]):
            return False
    return True


def _runs_on(lines: Sequence[str]) -> bool:
    """Lines of running text start in the middle of a sentence, with a small letter. Scripts without small letters: assumed."""
    words = [text[m.end if (m := parse_marker(text)) else 0:].lstrip() for text in map(str.strip, lines)]
    if not any(re.search(r"[A-Za-z]{2}", w) for w in words):
        return any(re.search(r"[^\W\d_]", w) for w in words)
    return sum(bool(re.match(r"[a-z]", w)) for w in words) >= max(2, COLUMN_RUNS * len(words))


def line_spacing(pages: Iterable[Sequence[Row]]) -> float:
    """The usual space between two lines of a paragraph, in letter sizes. Measured after lines that fill the
    page width, because the next line then nearly always goes on. Court papers are often double spaced."""
    spaces = []
    for rows in pages:
        if rows:
            left, right = min(r.box[0] for r in rows), max(r.box[2] for r in rows)
            spaces += [max(0.0, b.box[1] - a.box[3]) / a.size for a, b in zip(rows, rows[1:])
                       if a.box[2] >= left + 0.9 * (right - left) and a.size and abs(a.size - b.size) < 0.25 * a.size]
    return median(spaces) if len(spaces) >= 3 else 0.35


def to_paragraphs(rows: Sequence[Row], styled: bool = True, spacing: float = 0.35) -> list[Paragraph]:
    """`styled`: letter sizes and bold are known (not for OCR). `spacing`: from line_spacing()."""
    if not rows:
        return []
    left, right = min(r.box[0] for r in rows), max(r.box[2] for r in rows)
    spaces = [max(0.0, b.box[1] - a.box[3]) for a, b in zip(rows, rows[1:])]
    out = [[rows[0]]]
    for space, before, row in zip(spaces, rows, rows[1:]):
        if _starts_new(before, row, space, spacing * row.size, left, right, styled):
            out.append([row])
        else:
            out[-1].append(row)
    return [Paragraph(p) for p in out]


def _capitals(text: str) -> bool:
    return sum(c.isalpha() for c in text) >= 5 and text.upper() == text


def _starts_new(before: Row, row: Row, space: float, usual: float, left: float, right: float, styled: bool) -> bool:
    ended, short = bool(_ENDS.search(before.text)), before.box[2] < left + SHORT_LINE * (right - left)
    if space > usual + 0.45 * row.size:
        return True
    if styled and abs(row.size - before.size) > 0.8:
        return True
    if short and _capitals(before.text) and not _capitals(row.text):  # "LEGAL NOTICE", then "To,"
        return True
    marker = parse_marker(row.text)
    if styled and row.bold != before.bold and (short or marker):
        return True
    if marker and not _GOES_ON.match(row.text[marker.end:]) and not _REFERS.search(before.text.rstrip()):
        after = row.text[marker.end:].lstrip()
        if ended or short or (after[:1].isupper() and marker.certain):
            return True
    if marker and ended and re.search(r"[;,.]\s*(?:and|or)$", before.text, re.IGNORECASE):  # "...; and" before "(b)"
        return True
    starts_sentence = bool(re.match(r"[\"“'‘(\[]?[A-Z\u0900-\u097f]", row.text))
    if short and starts_sentence and _FULL_STOP.search(before.text):
        return True
    return ended and starts_sentence and row.box[0] > before.box[0] + 1.2 * row.size and not parse_marker(before.text)
