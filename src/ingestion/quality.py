"""What a reader should know before relying on an extraction. Checks over the whole document;
those about a single page are made where the page is read."""

import re
from collections.abc import Sequence

from src.ingestion.numbering import parse_marker
from src.schemas.document import ExtractedBlock, ExtractedPage, ExtractionStatus, ExtractionWarning

LITTLE_TEXT = 0.15  # of what the document's pages usually hold
LOW_CONFIDENCE = 0.7


def status_of(pages: Sequence[ExtractedPage], blocks: Sequence[ExtractedBlock]) -> ExtractionStatus:
    if not any(b.text.strip() for b in blocks):
        return "unreadable"
    return "partial" if any(p.status in ("not_read", "failed") for p in pages) else "complete"


def check(pages: Sequence[ExtractedPage], blocks: Sequence[ExtractedBlock]) -> list[ExtractionWarning]:
    found: list[ExtractionWarning] = []

    def warn(code: str, message: str, level: str = "warning", page: int | None = None, ids: Sequence[str] = ()) -> None:
        found.append(ExtractionWarning(code=code, message=message, level=level, page_number=page, block_ids=list(ids)))

    read = [p for p in pages if p.status in ("extracted", "ocr")]
    if len({p.status for p in read}) > 1 or (read and any(p.status == "not_read" for p in pages)):
        scans = [p.page_number for p in pages if p.status in ("ocr", "not_read")]
        warn("mixed_pages", f"The file mixes typed pages with scanned ones (page {_list(scans)}).", "notice")
    for p in pages:
        if p.status == "empty":
            warn("empty_page", f"Page {p.page_number} is blank.", "notice", p.page_number)
    if len(read) >= 3:
        usual = sorted(p.characters for p in read)[len(read) // 2]
        for p in read[:-1]:  # a last page is often short
            if p.characters < LITTLE_TEXT * usual:
                warn("little_text", f"Page {p.page_number} has far less text than the others ({p.characters} letters, usually about {usual}). "
                                    "Check that nothing on it was missed.", "notice", p.page_number)
    _page_numbers(pages, warn)
    for b in blocks:
        if b.confidence is not None and b.confidence < LOW_CONFIDENCE:
            warn("low_confidence", f"The OCR program was unsure about this text (score {b.confidence:.2f} of 1): \"{b.clean_text[:60]}\".",
                 page=b.page_number, ids=[b.block_id])
    if runs := _rows_with_gaps(blocks):
        where = sorted({b.page_number for run in runs for b in run if b.page_number})
        warn("possible_table", f"Some lines look like a form, or a table without drawn lines{f' (page {_list(where)})' if where else ''}. They were read across, "
                               "row by row, with a tab where there was a wide gap. Check which value belongs to which column.",
             page=where[0] if len(where) == 1 else None, ids=[b.block_id for run in runs for b in run])
    return found


def _rows_with_gaps(blocks: Sequence[ExtractedBlock]) -> list[list[ExtractedBlock]]:
    """Neighbouring blocks with three or more lines that have a wide gap inside (not just after "4.1")."""
    runs, run, count = [], [], 0
    for b in [*blocks, None]:
        text = b.text if b and b.content_type in ("paragraph", "heading", "list_item") else ""
        marker = parse_marker(text)
        lines = sum("\t" in l.strip() for l in text[marker.end if marker else 0:].split("\n"))
        if lines and run and run[-1].page_number != b.page_number:
            runs, run, count = runs + [run] * (count >= 3), [], 0
        if lines:
            run, count = [*run, b], count + lines
        else:
            runs, run, count = runs + [run] * (count >= 3), [], 0
    return runs


def _page_numbers(pages: Sequence[ExtractedPage], warn) -> None:
    printed = [(p.page_number, int(m.group(1)), int(m.group(2) or 0)) for p in pages
               if p.printed_number and (m := re.match(r"(\d+)(?: of (\d+))?$", p.printed_number))]
    for (_, a, _), (page, b, _) in zip(printed, printed[1:]):
        between = page - next(n for n, v, _ in printed if v == a)
        if a + between < b <= a + between + 20:  # a year or a case number is not a page number
            warn("pages_missing", f"The printed page numbers jump from {a} to {b}. Pages may be missing from the file.", page=page)
    if printed and (total := max(t for *_, t in printed)) > len(pages) and not any(w > total for _, w, _ in printed):
        warn("pages_missing", f"The pages say that the document has {total} pages; the file has {len(pages)}.")
    without = [p.page_number for p in pages[1:] if p.printed_number is None and p.status in ("extracted", "ocr")]
    if without and len(printed) >= 0.6 * len(pages):
        warn("page_number_not_found", f"No printed page number was found on page {_list(without)}, although most pages have one.", "notice")


def _list(numbers: Sequence[int]) -> str:
    return ", ".join(map(str, numbers[:12])) + (" and others" if len(numbers) > 12 else "")
