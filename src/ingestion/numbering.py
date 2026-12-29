"""The numbers that legal documents are ordered by: "4.", "4.1", "(a)", "(iv)", "Article 5".

parse_marker() reads the number a paragraph starts with. Outline puts the numbers in order
and says which belongs under which. Neither knows what a clause is: "4.1" under "4." is
what the document shows, and it is all that is claimed.

Three things make this hard, and each has a rule:
  - (i) is roman one or the letter after (h). The numbers before it decide.
  - "4.5 lakh", "12.05.2023" and "10.30 a.m." start with a number and are not numbered.
  - A new "1." after "14." is a list inside clause 14 or a new list. That cannot be told,
    so its parent and level stay empty, and "15." still continues after "14.".
"""

import re
from dataclasses import dataclass, field

MAX_SKIPPED = 10  # "13" and then "194" is not a gap: it is a quotation from another document
_WORD = r"(?:section|clause|article|paragraph|para|item|rule|regulation|order|part|chapter)"
_NAMED = re.compile(rf"^({_WORD})\s+(\d{{1,3}}|[IVXLC]{{1,7}})(?=\s*(?:[.:–—-]|$|\n))[.:]?", re.IGNORECASE)
_DECIMAL = re.compile(r"^(\d{1,3}(?:\.\d{1,3})*)((?:\s?\((?:[a-z]{1,2}|[ivxl]{1,6}|\d{1,3}|[A-Z])\))*)([.)]?)(?=\s|$)")
_BARE = re.compile(r"^(\d{1,3})\s+(?=[\"“'‘]?[A-Z])")  # Supreme Court judgments number paragraphs "4 While addressing ..."
_PAREN = re.compile(r"^\( ?([a-z]{1,2}|[ivxl]{1,6}|[A-Z]|[IVXL]{1,6}|\d{1,3}) ?\)(?=\s|$|[A-Z\"“'‘])")
_LETTER = re.compile(r"^([a-z]|[ivxl]{1,6}|[A-Z]|[IVXL]{1,6})([.)])(?=\s)(?!\s+[A-Z]\.)")  # not "A. B. Sharma"
# After a number, these make it an amount, a time or a measure.
_NOT_A_NUMBERED_PARAGRAPH = re.compile(
    r"^\s*(?:per\b|percent|%|lakhs?\b|lacs?\b|crores?\b|million|thousand|hundred|times\b|(?:a|p)\.?m\b|hrs?\b|hours?\b|days?\b|months?\b"
    r"|years?\b|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+\d|km\b|sq\b|square\b|acres?\b|hectares?\b|metres?\b|feet\b|ft\b|kg\b|rupees\b|/-|[-–]\s*\d)", re.IGNORECASE)
_ROMAN = re.compile(r"^(?=[ivxlc])(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$")


def roman(token: str) -> int | None:
    token = token.lower()
    if not _ROMAN.match(token):
        return None
    values = [{"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}[c] for c in token]
    return sum(-v if v < max(values[i:]) else v for i, v in enumerate(values))


def letters(token: str) -> int | None:
    """a = 1, z = 26. Then Acts go on with za, zb, Word with aa, bb, and some contracts with aa, ab."""
    token = token.lower()
    if len(token) == 1:
        return ord(token) - 96
    return 26 + ord(token[1]) - 96 if len(token) == 2 and token[0] in ("a", "z", token[1]) else None


@dataclass(frozen=True)
class Marker:
    label: str  # as printed, without the closing full stop
    end: int  # where the text after it starts
    numbers: tuple[int, ...] = ()  # (4, 1) for "4.1"
    readings: tuple[tuple[str, int], ...] = ()  # possible meanings: (("(roman)", 1), ("(letter)", 9)) for "(i)"
    inside: bool = False  # "4.1(a)": `numbers` are those of the paragraph it lies in
    certain: bool = True  # False: "A." may also be the start of a name


def parse_marker(text: str) -> Marker | None:
    if m := _NAMED.match(text):
        word, number = m.group(1).lower(), m.group(2)
        value = int(number) if number.isdigit() else roman(number)
        if value:
            return Marker(m.group(0).rstrip(".:").strip(), m.end(), (value,) if word not in ("part", "chapter") else (), ((word, value),))
    if (m := _BARE.match(text)) and not _NOT_A_NUMBERED_PARAGRAPH.match(text[m.end():]):
        return Marker(m.group(1), m.end(), (), (("bare number", int(m.group(1))),), certain=False)
    if m := _DECIMAL.match(text):
        parts, inner, closing = m.group(1).split("."), re.findall(r"\(([^)]+)\)", m.group(2)), m.group(3)
        if (len(parts) == 1 and not closing and not inner) or any(p[0] == "0" and p != "0" for p in parts) or parts[0] == "0":
            return None  # "5 lakh", "12.05.23"
        if _NOT_A_NUMBERED_PARAGRAPH.match(text[m.end():]):
            return None
        numbers = tuple(map(int, parts))
        if len(numbers) == 2 and numbers[1] == 0:  # "4.0" opens clause 4, and 4.1 belongs under it
            numbers = numbers[:1]
        label = m.group(0) if closing == ")" and not inner else m.group(0).rstrip(".")
        if inner:  # "4.1(a)": numbered under 4.1, if 4.1 is there
            return Marker(label, m.end(), numbers, (len(inner) == 1 and _readings(inner[0], "()")) or (("combined", 0),), inside=True)
        return Marker(label, m.end(), numbers, ((("number" if len(numbers) == 1 else "inner number") + (")" if closing == ")" else ""), numbers[-1]),))
    if m := _PAREN.match(text):
        readings = _readings(m.group(1), "()")
        return Marker(m.group(0), m.end(), (), readings) if readings else None  # "(hi)" is no number
    if m := _LETTER.match(text):
        token = m.group(1)
        label = m.group(0) if m.group(2) == ")" else token
        return Marker(label, m.end(), (), _readings(token, m.group(2)), certain=False) if _readings(token, m.group(2)) else None
    return None


def _readings(token: str, wrap: str) -> tuple[tuple[str, int], ...]:
    if token.isdigit():
        return ((f"number{wrap}", int(token)),)
    case = "upper" if token.isupper() else "lower"
    found = [(f"{case} roman{wrap}", roman(token)), (f"{case} letter{wrap}", letters(token))]
    # (i) opens a roman list; any other single letter is a letter first
    if len(token) == 1 and token.lower() != "i":
        found.reverse()
    return tuple((s, v) for s, v in found if v)


@dataclass
class _Open:
    style: str
    value: int
    block_id: str
    numbers: tuple[int, ...]
    parent: str | None
    level: int | None


@dataclass
class Placed:
    level: int | None
    parent_id: str | None
    skipped: str | None = None  # the label before a gap: "4.1" when "4.3" follows


@dataclass
class Outline:
    """The numbered paragraphs that are still open, outermost first."""

    open: list[_Open] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)
    after_heading: bool = False  # a heading without a number came since the last number

    def place(self, marker: Marker, block_id: str) -> Placed | None:
        """Where the number belongs, or None if it is probably not one ("M. Nagaraj v. Union of India")."""
        if marker.readings[0][0] in ("part", "chapter"):  # sections count on through the chapters of an Act
            return Placed(None, None)
        if len(marker.numbers) > 1 or marker.inside:
            placed = self._under_its_number(marker, block_id)
        else:
            placed = self._by_style(marker, block_id)
        if placed is not None:
            self.labels[block_id] = marker.label
            self.after_heading = False
        return placed

    def open_inside(self, text: str, block_id: str) -> None:
        """"2. (a) The Tenant ...", then "(b) ...": the (b) belongs under 2, next to an (a) that has no paragraph of its own."""
        while (inner := parse_marker(text.lstrip())) and inner.label.startswith("(") and (style := next((s for s, v in inner.readings if v == 1), None)):
            level = self.open[-1].level
            self.open.append(_Open(style, 1, block_id, (), block_id, level + 1 if level else None))
            text = text.lstrip()[inner.end:]

    def _push(self, i: int, style: str, value: int, block_id: str, numbers: tuple[int, ...], parent: str | None, level: int | None) -> None:
        self.open[i:] = [_Open(style, value, block_id, numbers, parent, level)]

    def _by_style(self, marker: Marker, block_id: str) -> Placed | None:
        frames = list(enumerate(self.open))[::-1]
        starts = any(v == 1 for _, v in marker.readings)  # "(i)" after "(b)" opens a list; it does not skip c to h
        for next_only in (True, False) if not starts else (True,):
            for i, f in frames:
                for style, value in marker.readings:
                    if f.style == style and (value == f.value + 1 if next_only else f.value < value <= f.value + (
                            MAX_SKIPPED if marker.certain else 2 if style == "bare number" else 0)):
                        skipped = None if next_only else self.labels[f.block_id]
                        self._push(i, style, value, block_id, marker.numbers, f.parent, f.level)
                        return Placed(f.level, f.parent, skipped)
        style, value = next(((s, v) for s, v in marker.readings if v == 1), marker.readings[0])
        if not marker.certain and value != 1:
            return None
        above = self.open[-1] if self.open else None
        seen = any(f.style == style for f in self.open)
        if above is None:
            parent, level = None, 1
        elif self.after_heading and value == 1:  # "WHEREAS: 1. 2. 3.", then a heading, then "1." again
            if style == self.open[0].style:
                self.open.clear()
            parent, level = None, None if self.open else 1
        elif seen or value != 1:  # a list that starts again, or in the middle
            parent, level = None, None
        else:
            parent, level = above.block_id, above.level + 1 if above.level else None
        self._push(len(self.open), style, value, block_id, marker.numbers, parent, level)
        return Placed(level, parent)

    def _under_its_number(self, marker: Marker, block_id: str) -> Placed:
        """"4.1" says itself that it belongs under "4", "4.1(a)" under "4.1"."""
        above = marker.numbers if marker.inside else marker.numbers[:-1]
        numbers = () if marker.inside else marker.numbers
        style, value = marker.readings[0]
        level = len(above) + 1
        for i, f in reversed(list(enumerate(self.open))):
            if f.numbers == above and style != "combined":
                before = self.open[i + 1] if i + 1 < len(self.open) else None
                skipped = self.labels[before.block_id] if before and before.style == style and value > before.value + 1 else None
                level = f.level + 1 if f.level else None
                self._push(i + 1, style, value, block_id, numbers, f.block_id, level)
                return Placed(level, f.block_id, skipped)
        # No "4" before "4.1": the depth is printed, the parent is not there. It may follow 3.9 or 4.0.
        before = next((f for f in reversed(self.open) if f.numbers and f.numbers[:-1] == above and len(f.numbers) > 1), None)
        skipped = self.labels[before.block_id] if before and not marker.inside and value > before.value + 1 else None
        self.open[:] = [_Open(style, value, block_id, numbers, None, level)]
        return Placed(level, None, skipped)
