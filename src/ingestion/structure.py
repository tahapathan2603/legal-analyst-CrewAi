"""Order in the blocks, the same for PDF and Word: numbers, schedules, signature parts.

Only what the page shows is recorded. A heading needs a visible sign (large, bold, or in
capitals), a schedule needs its own opening line, and "4.1" belongs under "4" because the
number says so. A paragraph without such a sign gets no place in the hierarchy.
"""

import re
from collections.abc import Sequence
from dataclasses import replace

from src.ingestion.numbering import Outline, parse_marker
from src.schemas.document import ExtractedBlock, ExtractionWarning, Numbering, SectionMarker

MAX_HEADING_CHARS = 150
BULLETS = "•◦▪‣●○■□➢➤✓\uf0b7\uf0a7\uf0d8"
_BULLET = re.compile(rf"^[{BULLETS}]\s*|^[-–*]\s+(?=\w)")

_ORDINAL = r"(?:(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+)?"
# "SCHEDULE |": how OCR often reads a roman one. The text itself is not corrected.
_OPENS_PART = re.compile(
    rf"^(?:the\s+)?{_ORDINAL}(schedule|annexures?|annex|appendix|exhibit|addendum)\b"
    r"(?:\s*[-–—:]?\s*[\"“'‘(]?(?:no\.?\s*)?(?:[A-Z]{1,2}|[IVXL|]{1,5}|\d{1,3}|[A-Z]?[-/]?\d{1,3})[\"”'’)]?)?"
    r"(?P<rest>\s*$|\s*[-–—:.(\n].*|\s+of\s+.{3,80}$)", re.IGNORECASE | re.DOTALL)
_SIGNATURE = re.compile(
    r"^(?:in\s+witness(?:es)?\s+where\s?of\b|signed(?:,?\s*sealed)?(?:,?\s*(?:and|&)\s*delivered)\b|signed\s+by\b|witness(?:es)?\s*(?:[:\-–—]|\d|$)"
    r"|(?:authori[sz]ed\s+)?signator(?:y|ies)\b|signatures?\s*(?:[:\-–—_.(]|of\b|$)|sd/-|\(?deponent\)?\s*$)", re.IGNORECASE)
_CONTENTS_LINE = re.compile(r"(?:\.{4,}|\t|…)\s*\d{1,3}\s*$")
_OPEN_END = re.compile(r"[\w,\-–]$")
_RUNNING = ("heading", "paragraph", "list_item", "table")


def heading_basis(text: str, rows: int = 1, larger: bool = False, bold: bool = False) -> str | None:
    """Why this looks like a heading, or None."""
    words = text.strip()
    letters = [c for c in words if c.isalpha()]
    if len(words) > MAX_HEADING_CHARS or rows > 3 or len(letters) < 3 or "\t" in words.strip("\t") and not parse_marker(words):
        return None
    if words.endswith((",", ";")) or re.search(r"_{4,}|\.{5,}", words) or (words.endswith(".") and len(words.split()) > 10):
        return None
    if larger:
        return "larger letters, short line"
    if bold:
        return "bold, short line"
    if sum(c.isupper() for c in letters) == len(letters) and len(letters) >= 5 and len(words) <= 100:
        return "capitals, short line"
    return None


def section_marker(text: str) -> SectionMarker | None:
    """Does this block open a schedule, an annexure or the signatures? "Schedule I sets out the rent" does not."""
    words = text.strip()
    if _CONTENTS_LINE.search(words):
        return None  # a line of the table of contents
    if (m := _OPENS_PART.match(words)) and len(words) <= 200:
        rest, name = m.group("rest").strip(), m.group(1)
        # "Schedule of Property" is a title; "schedule of payments agreed by the parties" goes on as a sentence.
        if not rest.lower().startswith("of ") or name.isupper() or (name[0].isupper() and not re.search(r"[.;,]$", rest) and rest[3:4].isupper()):
            if name[0].isupper():
                return {"annex": "annexure", "annexures": "annexure"}.get(name.lower(), name.lower())
    return "signature" if _SIGNATURE.match(words) else None


def organise(blocks: list[ExtractedBlock], warnings: list[ExtractionWarning]) -> None:
    """Give every block its id, its number and its place. Changes the blocks, never their text."""
    for n, block in enumerate(blocks, start=1):
        block.sequence, block.block_id = n, f"b{n:04d}"
    _join_pages(blocks, warnings)
    outline, part = Outline(), None
    outlines_by_style: list[tuple[int, str]] = []  # Word headings: (level, block id)
    for block in blocks:
        if block.content_type in ("header", "footer", "footnote", "unknown"):
            if block.content_type == "footnote" and part:
                block.part_id = part
            continue
        if block.content_type in ("heading", "paragraph") and block.continues_id is None:
            block.section_marker = section_marker(block.text)
            if block.section_marker and block.section_marker != "signature":
                part, block.part_id, outline = block.block_id, None, Outline()  # its paragraphs are numbered from 1 again
                outlines_by_style.clear()
                continue
        block.part_id = part
        if block.content_type in ("table", "image") or block.continues_id:
            continue
        if block.heading_level is not None:
            outlines_by_style[:] = [o for o in outlines_by_style if o[0] < block.heading_level]
            block.parent_id = outlines_by_style[-1][1] if outlines_by_style else None
            outlines_by_style.append((block.heading_level, block.block_id))
        _number(block, outline, warnings)


def _number(block: ExtractedBlock, outline: Outline, warnings: list[ExtractionWarning]) -> None:
    if block.numbering is None and (bullet := _BULLET.match(block.text)):
        block.content_type = "list_item"
        block.numbering = Numbering(label=bullet.group().strip(), source="typed")
        return
    if block.content_type == "list_item":
        return
    automatic = block.numbering is not None
    if automatic:  # Word's own number, so "A" is not the start of a name
        marker = parse_marker(block.numbering.label) or parse_marker(block.numbering.label + ". ")
        marker = marker and replace(marker, label=block.numbering.label, certain=True)
    else:
        marker = parse_marker(block.text)
    if marker is None:
        outline.after_heading |= block.content_type == "heading"
        return
    placed = outline.place(marker, block.block_id)
    if placed is None:
        outline.after_heading |= block.content_type == "heading"
        return
    outline.open_inside(block.text[0 if automatic else marker.end:], block.block_id)
    if automatic:
        block.numbering.level = placed.level
    else:
        block.numbering = Numbering(label=marker.label, source="typed", level=placed.level)
    block.parent_id = placed.parent_id or block.parent_id
    if placed.skipped:
        warnings.append(ExtractionWarning(
            code="number_skipped", level="notice", page_number=block.page_number, block_ids=[block.block_id],
            message=f"'{marker.label}' follows '{placed.skipped}'. A paragraph may be missing, or the document skips the number itself."))


def _join_pages(blocks: Sequence[ExtractedBlock], warnings: list[ExtractionWarning]) -> None:
    """A paragraph or table that a page break cuts stays in two blocks, linked by continues_id."""
    running = [b for b in blocks if b.content_type in _RUNNING and b.page_number is not None]
    for before, after in zip(running, running[1:]):
        if after.page_number != before.page_number + 1:
            continue
        if before.content_type == after.content_type == "table":
            if before.table and after.table and before.table.columns == after.table.columns:
                after.continues_id = before.block_id
                warnings.append(ExtractionWarning(
                    code="table_over_pages", level="notice", page_number=after.page_number, block_ids=[before.block_id, after.block_id],
                    message=f"The table at the end of page {before.page_number} seems to go on on page {after.page_number}."))
        elif before.content_type == after.content_type == "paragraph":
            if _OPEN_END.search(before.text.rstrip()) and re.match(r"[a-z\d]", after.text) and parse_marker(after.text) is None:
                after.continues_id = before.block_id
