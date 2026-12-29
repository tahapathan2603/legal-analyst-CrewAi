"""Deterministic structure of a retrieved Indian statutory section. Code only, no LLM.

India Code stores each section's text as HTML in which every sub-section, clause,
proviso, explanation and illustration is its own <hr>-separated unit (checked on
every section of the Phase 8 live runs: 40+ sections of four Acts). Our HTML
conversion (src/tools/india_code.py: html_to_text) keeps each unit on its own
line, so the hierarchy can be rebuilt from the line markers:

    (1) (2) ...          sub-sections          Provided that ...   proviso
    (a) (b) ... (zk)     clauses               Explanation ...     explanation
    (i) (ii) ... (viii)  sub-clauses           Exception ...       exception
    (A) (B)              items                 Illustrations       heading, then
    unmarked line        a paragraph of the    (a) (b) ...         illustrations
                         unit before it        STATE AMENDMENT     state amendments

Blocks are the units that evidence selection chooses between: each sub-section
with everything inside it (its clauses, closing words, provisos and
explanations); for a section without sub-sections, its whole operative text as
one "body" block; each illustration on its own; and state amendments as one
block. Nothing is rewritten: every block's text is a verbatim slice of the
section text, and the slices cover it completely, so what was and was not shown
can always be stated exactly.

A list of definitions ("(zr) "worker" means ...") is one block per defined term, however it
is numbered: lettered lists of sixty terms and lists that start again at (1A) are common, and
cut from the start they show "appellate authority" when the question is who is a worker.

If the sub-section numbering is not the plain sequence (1), (2), ... the format
is not the one this parser knows. The section is then one block and is reported
as having unknown structure, rather than inventing one.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

UnitKind = Literal[
    "subsection", "clause", "subclause", "item", "proviso", "explanation", "exception",
    "heading", "illustration", "paragraph", "state_amendment",
]

_ROMAN = re.compile(r"^(?=[ivx])(x{0,3})(ix|iv|v?i{0,3})$")
# Text that may precede a marker on its line: "^4 [(d) ..." marks amended text; an
# inserted section may open "^1[29A. Time limit for arbitral award.--^2[(1) The award ..."
_AMENDMENT_PREFIX = re.compile(
    r"^(?:\^\d+\s*)?\[?\s*(?:\d{1,3}[A-Z]{0,3}\.\s*[^()\n]{0,120}?\.\s*(?:--|—|-)\s*(?:\^\d+\s*)?\[?\s*)?"
)
_SUBSECTION = re.compile(r"^\((\d{1,3}[A-Z]{0,2})\)")
_LETTERS = re.compile(r"^\(([a-z]{1,3})\)")
_DEFINITION = re.compile(r'^\((?:\d{1,3}[A-Z]{0,2}|[a-z]{1,3})\)\s*["“]([^"”]{2,80})["”]')
MIN_DEFINITIONS = 5  # fewer are short enough to be shown whole, or part of an ordinary section
_ITEM = re.compile(r"^\(([A-Z])\)")
_PROVISO = re.compile(r"^Provided\s+(?:that|further|also)\b", re.IGNORECASE)
_EXPLANATION = re.compile(r"^Explanations?\b")
_EXCEPTION = re.compile(r"^Exceptions?\b")
_ILLUSTRATIONS = re.compile(r"^Illustrations?\.?\s*$")
_STATE_AMENDMENT = re.compile(r"^STATE\s+AMENDMENTS?\b", re.IGNORECASE)


@dataclass
class Unit:
    kind: UnitKind
    marker: str  # "(4)", "(a)", "(ii)", "" for unmarked units
    text: str  # the line, verbatim
    start: int  # offsets in the section text
    end: int


@dataclass
class Block:
    """A selectable part of a section. `children` are the clause-level groups
    inside a sub-section (or inside the body), each with the units that belong
    to it; `lead` is the block's own opening unit(s) and `tail` what follows
    the children (closing words, provisos, explanations)."""

    label: str  # how it is referred to: "sub-section (4)", "Illustration (a)", "the operative text"
    kind: Literal["chapeau", "subsection", "body", "illustration", "state_amendments", "definition"]
    units: list[Unit] = field(default_factory=list)
    children: list["Block"] = field(default_factory=list)  # clause groups (kind "clause")
    lead: list[Unit] = field(default_factory=list)
    tail: list[Unit] = field(default_factory=list)
    term: str = ""  # what a definition defines

    @property
    def operative(self) -> bool:
        return self.kind in ("chapeau", "subsection", "body", "definition")

    @property
    def text(self) -> str:
        return "\n".join(u.text for u in self.units)

    @property
    def chars(self) -> int:
        return len(self.text)


@dataclass
class ClauseGroup:
    label: str
    units: list[Unit]

    @property
    def text(self) -> str:
        return "\n".join(u.text for u in self.units)


@dataclass
class SectionStructure:
    blocks: list[Block]
    reliable: bool  # False: numbering not understood; the text is one block
    note: str = ""


def _roman_value(token: str) -> int | None:
    if not _ROMAN.match(token):
        return None
    values = {"i": 1, "v": 5, "x": 10}
    total = 0
    for i, ch in enumerate(token):
        v = values[ch]
        total += -v if i + 1 < len(token) and values[token[i + 1]] > v else v
    return total


def _letter_value(token: str) -> int:
    """a=1 ... z=26, za=27, zb=28 (India Code's convention for long lists)."""
    if len(token) == 1:
        return ord(token) - 96
    return 26 * (len(token) - 1) + ord(token[-1]) - 96


def classify_line(line: str) -> tuple[UnitKind, str]:
    """The kind and marker of one line, before roman/letter ambiguity is resolved
    ("(i)" and "(v)" come back as clauses; parse_units decides)."""
    stripped = _AMENDMENT_PREFIX.sub("", line, count=1)
    if m := _SUBSECTION.match(stripped):
        return "subsection", f"({m.group(1)})"
    if m := _LETTERS.match(stripped):
        token = m.group(1)
        if _roman_value(token) is not None and len(token) > 1:
            return "subclause", f"({token})"
        return "clause", f"({token})"
    if m := _ITEM.match(stripped):
        return "item", f"({m.group(1)})"
    if _PROVISO.match(stripped):
        return "proviso", ""
    if _EXPLANATION.match(stripped):
        return "explanation", ""
    if _EXCEPTION.match(stripped):
        return "exception", ""
    if _ILLUSTRATIONS.match(stripped):
        return "heading", ""
    if _STATE_AMENDMENT.match(stripped):
        return "state_amendment", ""
    return "paragraph", ""


def parse_units(text: str) -> list[Unit]:
    """One unit per non-empty line, with the hierarchy markers resolved:
    "(i)", "(v)", "(x)" are sub-clauses when the surrounding numbering says so
    (the next unit is "(ii)", or the previous sub-clause is the roman before),
    otherwise clauses; after an "Illustrations" heading, lettered units are
    illustrations; after "STATE AMENDMENT", everything is a state amendment."""
    raw: list[tuple[UnitKind, str, str, int, int]] = []
    offset = 0
    for line in text.split("\n"):
        start, end = offset, offset + len(line)
        offset = end + 1
        if line.strip():
            kind, marker = classify_line(line)
            raw.append((kind, marker, line, start, end))

    units: list[Unit] = []
    in_illustrations = in_state_amendments = False
    last_subclause: int | None = None
    last_clause: int | None = None
    for n, (kind, marker, line, start, end) in enumerate(raw):
        if in_state_amendments:
            kind = "state_amendment"
        elif kind == "state_amendment":
            in_state_amendments = True
        elif kind == "subsection":
            in_illustrations = False
            last_subclause = last_clause = None
        elif kind == "heading":
            in_illustrations = True
        elif kind == "clause":
            token = marker[1:-1]
            if in_illustrations:
                kind = "illustration"
            elif (value := _roman_value(token)) is not None:  # "(i)", "(v)", "(x)": which level?
                # Clause lists start at (a), so a roman token with no clause before it, or
                # one that does not continue the letter sequence, is a sub-clause. "(i)"
                # right after "(h)" is a clause unless "(ii)" is the next marked unit.
                next_marker = next((r[1][1:-1] for r in raw[n + 1:] if r[1]), "")
                next_is_roman_successor = _roman_value(next_marker) == value + 1
                follows_letter = last_clause is not None and _letter_value(token) == last_clause + 1
                if last_clause is None or not follows_letter or next_is_roman_successor:
                    kind = "subclause"
            if kind == "clause":
                last_clause, last_subclause = _letter_value(token), None
            else:
                last_subclause = _roman_value(token)
        elif kind == "subclause":
            last_subclause = _roman_value(marker[1:-1])
        units.append(Unit(kind, marker, line, start, end))
    return units


def _subsection_numbers_in_order(units: list[Unit]) -> bool:
    numbers = [u.marker[1:-1] for u in units if u.kind == "subsection"]
    if not numbers:
        return True
    expected = 1
    for number in numbers:
        digits = int(re.match(r"\d+", number).group())
        if digits == expected and number.isdigit():
            expected += 1
        elif digits == expected - 1 and not number.isdigit():  # (1A) after (1)
            continue
        else:
            return False
    return True


def _label(unit: Unit, parent: str | None) -> str:
    base = {"subsection": "sub-section", "clause": "clause", "subclause": "sub-clause", "item": "item"}[unit.kind]
    return f"{base} {unit.marker}" + (f" of {parent}" if parent else "")


def _defined_term(unit: Unit) -> str:
    match = _DEFINITION.match(_AMENDMENT_PREFIX.sub("", unit.text, count=1))
    return match.group(1).strip(" ,") if match and unit.kind != "state_amendment" else ""


def _definition_blocks(units: list[Unit]) -> list[Block] | None:
    """One block per definition, with everything up to the next one; None if this is not a list of them."""
    defining = [i for i, u in enumerate(units) if _defined_term(u)]
    # It starts with them. Later ones are examples ("Pay C.") or belong to an explanation.
    if len(defining) < MIN_DEFINITIONS or defining[0] > 2 or units[defining[0]].kind == "illustration":
        return None
    blocks: list[Block] = []
    for unit in units:
        if term := _defined_term(unit):
            blocks.append(Block(f'the definition of "{term}"', "definition", term=term))
        elif unit.kind == "state_amendment":
            if not blocks or blocks[-1].kind != "state_amendments":
                blocks.append(Block("State amendments", "state_amendments"))
        elif not blocks:
            blocks.append(Block("opening words", "chapeau"))
        elif unit.kind == "subsection":  # "(2) Words not defined here have the meaning ..."
            blocks.append(Block(_label(unit, None), "subsection"))
        blocks[-1].units.append(unit)
        blocks[-1].lead.append(unit)
    return blocks


def parse_section(text: str) -> SectionStructure:
    """Blocks of a section text, in document order, covering it completely."""
    text = text or ""
    units = parse_units(text)
    if not units:
        return SectionStructure([], reliable=True, note="no text")
    if definitions := _definition_blocks(units):
        return SectionStructure(definitions, reliable=True)
    if not _subsection_numbers_in_order(units):
        whole = Block("the section text", "body", units=units, lead=units)
        return SectionStructure([whole], reliable=False,
                                note="sub-section numbering is not the plain (1), (2), ... sequence")

    blocks: list[Block] = []
    current: Block | None = None
    child: Block | None = None  # the open clause group inside `current`
    has_subsections = any(u.kind == "subsection" for u in units)

    def open_block(block: Block) -> Block:
        nonlocal current, child
        blocks.append(block)
        current, child = block, None
        return block

    for unit in units:
        kind = unit.kind
        if kind == "state_amendment":
            if current is None or current.kind != "state_amendments":
                open_block(Block("State amendments", "state_amendments"))
            current.units.append(unit)
            current.lead.append(unit)
        elif kind == "subsection":
            open_block(Block(_label(unit, None), "subsection", units=[unit], lead=[unit]))
        elif kind == "heading":
            open_block(Block(unit.text.strip().rstrip("."), "illustration", units=[unit], lead=[unit]))
        elif kind == "illustration":
            if current is not None and current.kind == "illustration" and len(current.units) == 1 \
                    and current.units[0].kind == "heading":
                current.label = f"Illustration {unit.marker}"  # the heading goes with the first illustration
                current.units.append(unit)
                current.lead.append(unit)
            else:
                open_block(Block(f"Illustration {unit.marker}", "illustration", units=[unit], lead=[unit]))
        elif kind in ("clause", "subclause", "item"):
            if current is None:  # clauses before any sub-section: the section's own body
                open_block(Block("the operative text", "body"))
            if kind == "clause" or child is None:
                parent = current.label if current.kind == "subsection" else None
                child = ClauseGroup(_label(unit, parent), [])
                current.children.append(child)
            current.units.append(unit)
            child.units.append(unit)
        else:  # paragraph, proviso, explanation, exception
            if current is None:
                label = "opening words" if has_subsections else "the operative text"
                open_block(Block(label, "chapeau" if has_subsections else "body", units=[unit], lead=[unit]))
                continue
            current.units.append(unit)
            if kind == "paragraph" and child is not None and current.kind in ("subsection", "body"):
                # unmarked words after clauses close the list: they belong to the block, not the clause
                child = None
                current.tail.append(unit)
            elif child is not None and kind in ("proviso", "explanation", "exception") and not current.tail:
                child.units.append(unit)  # a proviso right after a clause qualifies that clause
            elif current.kind == "illustration" or (not current.children and not current.tail):
                current.lead.append(unit)
            else:
                current.tail.append(unit)
    return SectionStructure(blocks, reliable=True)


def compact_labels(labels: list[str]) -> str:
    """"sub-section (1), sub-section (2), sub-section (3), sub-section (5)" ->
    "sub-sections (1)-(3), (5)". Labels of other kinds are listed as they are."""
    groups: dict[str, list[str]] = {}
    for label in labels:
        m = re.match(r"^(sub-section|Illustration|clause|sub-clause) \((\w+)\)(.*)$", label)
        if m:
            groups.setdefault(m.group(1) + m.group(3), []).append(m.group(2))
        else:
            groups.setdefault(label, [])
    parts = []
    for key, markers in groups.items():
        if not markers:
            parts.append(key)
            continue
        kind, rest = re.match(r"^(sub-section|Illustration|clause|sub-clause)(.*)$", key).groups()
        plural = {"sub-section": "sub-sections", "Illustration": "Illustrations",
                  "clause": "clauses", "sub-clause": "sub-clauses"}[kind]
        name = plural if len(markers) > 1 else kind
        parts.append(f"{name} {_ranges(markers)}{rest}")
    return "; ".join(parts)


def _ranges(markers: list[str]) -> str:
    """Consecutive numbers or letters become a range: 5, 6, 7 -> (5)-(7)."""
    def value(m: str) -> int | None:
        if m.isdigit():
            return int(m)
        if m.isalpha() and m.islower():
            return _roman_value(m) if len(m) > 1 and _roman_value(m) else _letter_value(m)
        return None
    out, run = [], [markers[0]]
    for prev, cur in zip(markers, markers[1:]):
        pv, cv = value(prev), value(cur)
        if pv is not None and cv == pv + 1 and prev.isdigit() == cur.isdigit():
            run.append(cur)
        else:
            out.append(run)
            run = [cur]
    out.append(run)
    return ", ".join(f"({r[0]})" if len(r) == 1 else f"({r[0]})-({r[-1]})" if len(r) > 2 else f"({r[0]}), ({r[1]})"
                     for r in out)
