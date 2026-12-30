"""PDF pages to blocks, with PyMuPDF. Only this module and forms.py know PyMuPDF.

Each page is judged on its own, because one file often holds both kinds: typed pages and
scanned ones (a signed last page, an old deed as an annexure).

  text stored in the PDF       -> read it                                  "extracted"
  a picture of a page, no text -> OCR, if there is an OCR program          "ocr" or "not_read"
  nothing                      ->                                          "empty"

Nothing on a page is dropped without saying so: the letters that went into the blocks are
counted against the letters PyMuPDF found.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import groupby
from statistics import median

import pymupdf

from src.ingestion.files import MAX_PAGES, DocumentRejected
from src.ingestion.forms import BOX, Letter, boxed_words, is_boxes, tick_marks
from src.ingestion.layout import Line, Paragraph, Row, line_spacing, split_columns, to_paragraphs, to_rows, union
from src.ingestion.ocr import DPI, Ocr, OcrFailed
from src.ingestion.structure import heading_basis
from src.schemas.document import (
    BBox,
    ExtractedBlock,
    ExtractedPage,
    ExtractedTable,
    ExtractionMethod,
    ExtractionWarning,
    PageStatus,
)

pymupdf.TOOLS.mupdf_display_errors(False)  # damaged files are reported by us, not on the console
pymupdf.TOOLS.mupdf_display_warnings(False)
pymupdf.no_recommend_layout()  # an advertisement printed to the console

SCAN_SHARE = 0.5  # a picture over half the page is probably the page itself
SCAN_CHARS = 200  # with fewer letters than this over it, the text is a stamp or a page number
PICTURE_SHARE = 0.03  # smaller pictures (logos, lines) are not listed
PICTURE_SIZE = (50, 8)  # width and height, in points, from which a picture can hold words
PICTURE_SCORE = 0.8  # below this, the OCR program was guessing: another script, handwriting, a logo
MAX_PICTURES = 40  # read by OCR in one document
MARGIN = 0.12  # headers and footers are looked for in this share of the page, top and bottom
SMALL_PRINT = 0.92  # of the usual letter size: footnotes
UNREADABLE_SHARE = 0.05
_PAGE_NUMBER = re.compile(r"^(?:page|pg\.?)?\s*[-–—(\[]?\s*(\d{1,4}|[ivxl]{1,6})\s*[-–—)\]]?\s*(?:(?:of|/)\s*(\d{1,4}))?$", re.IGNORECASE)
_FOOTNOTE = re.compile(r"^(?:\^\d{1,3}\s*|\d{1,3}[.)]?\s+|[*†‡§]{1,3}\s*)[^\s:]")
# Fonts from before Unicode: the file stores Latin letters that only look like Hindi in that font.
_OLD_INDIAN_FONT = re.compile(r"kruti|devlys|chanakya|shusha|walkman|shivaji|agra|vivek|yogesh|bhaskar|aps-?dv", re.IGNORECASE)


@dataclass
class _Page:
    record: ExtractedPage
    method: ExtractionMethod = "pdf_text"
    lines: list[Line] = field(default_factory=list)
    angled: list[Line] = field(default_factory=list)  # text at an angle, such as a watermark
    tables: list[tuple[BBox, ExtractedTable]] = field(default_factory=list)
    pictures: list[BBox] = field(default_factory=list)
    picture_words: list[list[Line]] = field(default_factory=list)  # one list for each picture with clear words
    margin: list[tuple[str, Row]] = field(default_factory=list)  # ("header" or "footer", row)
    found: Counter = field(default_factory=Counter)  # letters on the page


def read_pdf(data: bytes, ocr: Ocr | None) -> tuple[dict, list[ExtractedPage], list[ExtractedBlock], list[ExtractionWarning]]:
    """(metadata fields, pages, blocks without ids or order numbers, warnings)"""
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError) as error:
        raise DocumentRejected("corrupted", "The PDF is damaged and could not be opened. Download or export it again.") from error
    with document:
        if document.needs_pass:
            raise DocumentRejected("password_protected", "The PDF is protected by a password. Save a copy without one and upload that.")
        if document.page_count == 0:
            raise DocumentRejected("corrupted", "The PDF is damaged: no page in it could be found. Download or export it again.")
        if document.page_count > MAX_PAGES:
            raise DocumentRejected("too_many_pages", f"The PDF has {document.page_count} pages; the limit is {MAX_PAGES}. Split it.")
        warnings: list[ExtractionWarning] = []
        if document.is_repaired:
            warnings.append(ExtractionWarning(code="repaired_file", message=(
                "The PDF was damaged and had to be repaired to open it. Pages or text may be missing. Compare it with the original.")))
        meta = _metadata(document)
        _include_form_fields(document, warnings)
        if document.embfile_count():
            warnings.append(ExtractionWarning(code="attached_files", message=(
                f"The PDF carries {document.embfile_count()} attached file(s), which were not read. Upload them separately.")))
        pictures: dict[bytes, bool] = {}  # read already -> were its words clear?
        pages = [_read_page(document, n, ocr, warnings, pictures) for n in range(document.page_count)]
    _find_margins(pages)
    sizes = [(l.size, len(l.text)) for p in pages if p.method == "pdf_text" for l in p.lines]
    usual = _usual_size(sizes)
    spacing = {m: line_spacing(to_rows(p.lines) for p in pages if p.method == m) for m in ("pdf_text", "ocr")}
    blocks: list[ExtractedBlock] = []
    for page in pages:
        blocks += _page_blocks(page, usual, spacing[page.method], warnings)
    return meta, [p.record for p in pages], blocks, warnings


# --- One page ---------------------------------------------------------------------------------

def _read_page(document: pymupdf.Document, index: int, ocr: Ocr | None, warnings: list[ExtractionWarning], pictures: dict[bytes, bool]) -> _Page:
    number = index + 1

    def warn(code: str, message: str, level: str = "warning") -> None:
        warnings.append(ExtractionWarning(code=code, message=message, level=level, page_number=number))

    try:
        page = document[index]
        turned = _turn_upright(page)
        if turned:
            warn("page_turned", f"The text on page {number} runs sideways. It was turned by {turned} degrees to read it.", "notice")
        drawings = page.get_drawings()
        lines, angled, fonts, boxed = _text_lines(page, drawings)
        record = ExtractedPage(page_number=number, status="empty", width=round(page.rect.width, 1), height=round(page.rect.height, 1),
                               turned=turned, characters=0, image_share=0)
        out = _Page(record, lines=lines, angled=angled)
        boxes = [pymupdf.Rect(i["bbox"]) & page.rect for i in page.get_image_info()]
        area = abs(page.rect) or 1
        out.pictures = [tuple(b) for b in boxes if not b.is_empty and abs(b) / area >= PICTURE_SHARE]
        record.image_share = round(min(1.0, sum(abs(b) for b in boxes if not b.is_empty) / area), 2)
        if any(d["rect"].width > 20 or d["rect"].height > 20 for d in drawings):
            out.tables = [t for t in _tables(page) if not (is_boxes(t[1].rows) and any(_overlap(b, t[0]) > 0.5 for b in boxed))]
        out.found = _letters(l.text for l in [*lines, *angled])
        chars = sum(out.found.values())
        unreadable = out.found["\ufffd"] > UNREADABLE_SHARE * max(chars, 1)
        if old := sorted({f for f in fonts if _OLD_INDIAN_FONT.search(f)}):
            warn("old_indian_font", f"Page {number} uses {', '.join(old)}, a font from before Unicode. The words printed in it are stored as unrelated "
                                    "Latin letters and cannot be used. Get a Unicode copy, or read the page by OCR in its language.")
        scan = record.image_share >= SCAN_SHARE
        if (scan and chars < SCAN_CHARS) or unreadable or (chars == 0 and (out.pictures or len(drawings) > 20)):
            _read_picture(page, out, ocr, unreadable, warn)
        elif chars:
            record.status = "extracted"
            if not scan or chars < 3 * SCAN_CHARS:  # a scan with all its text behind it is not read twice
                _read_pictures(page, out, ocr, pictures, warn)
            if scan:
                warn("text_over_picture", f"Page {number} is a picture with text stored behind it, probably from an earlier OCR by someone else. "
                                          "That text may contain reading errors that cannot be measured.")
        record.characters = sum(out.found.values())
        return out
    except Exception as error:  # one bad page must not cost the others
        warn("page_failed", f"Page {number} could not be read ({type(error).__name__}). The other pages are not affected.")
        return _Page(ExtractedPage(page_number=number, status="failed", width=0, height=0, characters=0, image_share=0))


def _read_picture(page: pymupdf.Page, out: _Page, ocr: Ocr | None, unreadable: bool, warn) -> None:
    number, what = out.record.page_number, "has text that cannot be decoded" if unreadable else "is a scan or a picture"
    out.record.status = "not_read"
    if ocr is None:
        warn("scanned_page", f"Page {number} {what}. It was NOT read, because no OCR program was used. Its content is missing.")
        return
    try:
        found = ocr(page.get_pixmap(dpi=DPI, alpha=False).tobytes("png"))
    except OcrFailed as error:
        warn("ocr_failed", f"Page {number} {what}, and reading it by OCR failed ({error}). Its content is missing.")
        return
    scale = 72 / DPI
    read = [Line(l.text, tuple(round(v * scale, 1) for v in l.box), l.size * scale, confidence=l.confidence) for l in found]
    if unreadable:
        out.lines, out.angled = [], []
    kept = [l for l in read if not any(_overlap(l.box, own.box) > 0.5 for own in out.lines)]  # typed text on the scan stays as typed
    if not kept:
        warn("ocr_found_nothing", f"Page {number} {what}. OCR found no words on it. Look at the page: its content may be missing.")
        return
    out.lines, out.tables, out.method, out.record.status = out.lines + kept, [], "ocr", "ocr"
    out.found = _letters(l.text for l in [*out.lines, *out.angled])
    warn("read_by_ocr", f"Page {number} {what} and was read by OCR. Check names, dates, amounts and clause numbers against the original.", "notice")


def _read_pictures(page: pymupdf.Page, out: _Page, ocr: Ocr | None, known: dict[bytes, bool], warn) -> None:
    """Pictures on a page of text: a banner, a declaration in another language, a stamp, a photo. Clear words
    become text; for the others the reader is told that something is there. A picture that repeats counts once."""
    number, unread, read = out.record.page_number, 0, 0
    boxes = [(pymupdf.Rect(i["bbox"]) & page.rect, i["digest"]) for i in page.get_image_info(hashes=True)] if page.get_image_info() else []
    for box, digest in boxes:
        if box.is_empty or box.width < PICTURE_SIZE[0] or box.height < PICTURE_SIZE[1] or digest in known:
            continue
        clear: list[Line] = []
        if ocr is not None and len(known) < MAX_PICTURES:
            try:
                found = ocr(page.get_pixmap(clip=box, dpi=DPI, alpha=False).tobytes("png"))
            except OcrFailed:
                found = []
            scale = 72 / DPI
            placed = [Line(l.text, tuple(round(v * scale + (box.x0, box.y0)[i % 2], 1) for i, v in enumerate(l.box)), l.size * scale,
                           confidence=l.confidence) for l in found]
            placed = [l for l in placed if not any(_overlap(l.box, own.box) > 0.3 for own in out.lines)]  # typed text printed over the picture
            if found and not placed:
                known[digest] = True
                continue
            clear = [l for l in placed if (l.confidence or 0) >= PICTURE_SCORE and len(re.findall(r"[^\W\d_]", l.text)) >= 3]
        known[digest] = bool(clear)
        if clear:
            out.picture_words.append(clear)
            read += 1
        else:
            unread += 1
    if read:
        warn("read_picture", f"Page {number} has {read} picture(s) with words, which were read by OCR.", "notice")
    if unread:
        why = "no OCR program was used" if ocr is None else "no clear words were found in them. It may be another language, handwriting, a stamp, a logo or a photo"
        warn("picture_not_read", f"Page {number} has {unread} picture(s) that were not read: {why}.", "notice")


def _turn_upright(page: pymupdf.Page) -> int:
    """Undo the page's own rotation, then turn it if most of its text still runs up or down."""
    if page.rotation:
        page.remove_rotation()
    ways: Counter = Counter()
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            ways[tuple(round(v) for v in line["dir"])] += sum(len(s["text"]) for s in line["spans"])
    way = ways.most_common(1)[0][0] if ways else (1, 0)
    turn = {(0, 1): 270, (0, -1): 90, (-1, 0): 180}.get(way, 0)
    if turn:
        page.set_rotation(turn)
        page.remove_rotation()
    return turn


def _text_lines(page: pymupdf.Page, drawings: list[dict]) -> tuple[list[Line], list[Line], set[str], list[BBox]]:
    straight, angled, fonts, seen = [], [], set(), []
    words, pieces = _unboxed(page, drawings)
    straight += [Line(w.text, tuple(round(v, 1) for v in w.box), w.size) for w in words]
    marks = tick_marks(page, drawings, words)
    for block in pieces:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"]]
            text = "".join(_raised(s, i > 0) for i, s in enumerate(spans))
            if not text.strip():
                continue
            fonts |= {s["font"] for s in spans}
            main = max(spans, key=lambda s: len(s["text"].strip()))
            bold = all(s["flags"] & pymupdf.TEXT_FONT_BOLD or "bold" in s["font"].lower() for s in spans if re.search(r"\w", s["text"]))
            box = tuple(round(v, 1) for v in union(s["bbox"] for s in spans if s["text"].strip()))
            found = Line(text, box, main["size"], bold)
            # Some programs print a word twice, a hair apart, to make it look bold.
            if any(text == t and all(abs(a - b) < 1.5 for a, b in zip(box, other)) for t, other in seen):
                continue
            seen.append((text, box))
            if len(text.strip()) == 1 and any(_overlap(box, m.box) > 0.5 for m in marks):
                continue  # the "x" in a box that is ticked with a letter: the mark says it
            (straight if abs(line["dir"][1]) < 0.05 and line["dir"][0] > 0 else angled).append(found)
    return straight + marks, angled, fonts, [w.box for w in words]


def _unboxed(page: pymupdf.Page, drawings: list[dict]) -> tuple[list, list[dict]]:
    """(words written in boxes, the other text as PyMuPDF gives it). Most pages have no boxes and are left as they are."""
    flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
    if not any(BOX[0] <= d["rect"].height <= BOX[1] for d in drawings):
        return [], page.get_text("dict", flags=flags)["blocks"]
    raw = page.get_text("rawdict", flags=flags)["blocks"]
    letters = [Letter(c["c"], tuple(c["bbox"]), s["size"]) for b in raw for l in b.get("lines", []) for s in l["spans"] for c in s["chars"] if c["c"].strip()]
    words = boxed_words(drawings, letters)
    if not words:
        return [], page.get_text("dict", flags=flags)["blocks"]
    boxed, out = set().union(*(w.letters for w in words)), []
    for block in raw:
        for line in block.get("lines", []):
            piece: list[dict] = []
            for span in line["spans"]:
                for inside, chars in groupby(span["chars"], key=lambda c: tuple(c["bbox"]) in boxed):
                    chars = list(chars)
                    if inside:  # the line is cut where a word in boxes stands in it
                        out.append({"lines": [line | {"spans": piece}]})
                        piece = []
                    else:
                        piece.append(span | {"text": "".join(c["c"] for c in chars), "bbox": union(c["bbox"] for c in chars)})
            out.append({"lines": [line | {"spans": piece}]})
    return words, out


def _raised(span: dict, inside: bool) -> str:
    """A raised number is a footnote mark. Without the ^, "5,000" with note 1 would read "5,0001"."""
    text = span["text"]
    return re.sub(r"\d+", r"^\g<0>", text, count=1) if span["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT and re.fullmatch(r"[\s\d,]+", text) and text.strip() else text


def _tables(page: pymupdf.Page) -> list[tuple[BBox, ExtractedTable]]:
    """Tables with drawn lines. A frame around text, or a single row, is not a table."""
    out = []
    for table in page.find_tables(strategy="lines_strict").tables:
        rows = [[None if c is None else c.strip() for c in row] for row in table.extract()]
        if len(rows) >= 2 and max(map(len, rows)) >= 2 and sum(bool(c) for r in rows for c in r) >= 3:
            out.append((tuple(round(v, 1) for v in table.bbox), ExtractedTable(rows=rows)))
    return out


# --- What repeats from page to page ---------------------------------------------------------------

def _find_margins(pages: list[_Page]) -> None:
    """Move headers, footers and page numbers out of the running text. They are kept, as blocks of
    their own: a line at the foot of every page can matter ("Signature of tenant")."""
    places: dict[tuple, set[int]] = defaultdict(set)
    candidates: list[tuple[_Page, str, Row, list[tuple]]] = []
    for page in pages:
        height, number = page.record.height, page.record.page_number
        rows = to_rows(page.lines)
        for i, row in enumerate(rows):
            zone = "header" if row.box[3] < MARGIN * height else "footer" if row.box[1] > (1 - MARGIN) * height else None
            words = " ".join(row.text.lower().split())
            if zone is None:  # small pages printed on large paper: the last line can be far from the edge
                if i in (0, len(rows) - 1) and re.fullmatch(r"\d{1,4}", words):
                    zone, key = "footer" if i else "header", ("number", int(words) - number)
                    places[key].add(number)
                    candidates.append((page, zone, row, [key]))
                continue
            # The same words, or the same but for a number that counts the pages ("Order, page 7"). Not just any
            # number: the citations "4 (1970) 1 SCC 248" and "7 (1994) 6 SCC 632" are not a footer.
            keys = [(zone, words), (zone, re.sub(r"\d{1,4}", lambda m: f"#{int(m.group()) - number}", words))]
            candidates.append((page, zone, row, keys))
            if len(re.findall(r"[^\W\d_]", words)) >= 3:
                for key in keys:
                    places[key].add(number)
    needed = 2 if len(pages) <= 4 else 3
    numbered = {p.record.page_number for p, _, row, _ in candidates if _PAGE_NUMBER.match(row.text.strip())}
    by_page = defaultdict(set)
    for page, _, row, _ in candidates:
        by_page[page.record.page_number].add(row.text.strip())
    # The same number on two pages in a row is a year or a reference, not a count of pages.
    repeated = {text for n, texts in by_page.items() for text in texts & by_page.get(n + 1, set())}
    for page, zone, row, keys in candidates:
        number = _PAGE_NUMBER.match(row.text.strip())
        if not (max(len(places[k]) for k in keys) >= needed or (number and keys[0][0] != "number" and (len(numbered) > 1 or not number.group(1).isalpha()))):
            continue
        page.margin.append((zone, row))
        page.lines = [l for l in page.lines if not any(l is own for own in row.lines)]
        printed = number or next((m for part in re.split(r"[\t|]", row.text) if (m := re.match(r"^page\s+(\d+)(?:\s+(?:of|/)\s*(\d+))?$", part.strip(), re.IGNORECASE))), None)
        if printed and page.record.printed_number is None and not (printed.group(2) is None and number and number.group(1) in repeated):
            page.record.printed_number = printed.group(1) + (f" of {printed.group(2)}" if printed.group(2) else "")


# --- Blocks ---------------------------------------------------------------------------------------

def _page_blocks(page: _Page, usual: float, spacing: float, warnings: list[ExtractionWarning]) -> list[ExtractedBlock]:
    number, styled = page.record.page_number, page.method == "pdf_text"

    def block(kind: str, text: str, box: BBox, **more) -> ExtractedBlock:
        return ExtractedBlock(block_id="", sequence=0, page_number=number, content_type=kind, text=text, bbox=box,
                              method=page.method, **more)

    in_table = {id(l): t for l in page.lines for t in page.tables if _overlap(l.box, t[0]) > 0.5}
    free = [l for l in page.lines if id(l) not in in_table]
    beside = _beside(free, usual) if styled else []
    free = [l for l in free if not any(l is b for b in beside)]
    notes, body = _footnotes(to_rows(free), usual) if styled else ([], to_rows(free))
    parts: list[tuple[bool, list[Row]]] = split_columns(body)
    if any(column for column, _ in parts):
        warnings.append(ExtractionWarning(code="columns", level="notice", page_number=number, message=(
            f"Page {number} has text in columns. They were read one after the other, left first. Check the order.")))
    out: list[ExtractedBlock] = []
    # a table cuts the text around it
    cuts = sorted(t[0][1] for t in page.tables)
    for column, rows in parts:
        groups: dict[int, list[Row]] = defaultdict(list)
        for row in rows:
            groups[sum(row.box[1] > c for c in cuts) if not column else 0].append(row)
        for _, group in sorted(groups.items()):
            out += [_as_block(p, usual, styled, block) for p in to_paragraphs(group, styled, spacing)]
    for box, table in page.tables:
        rows = to_rows([l for l in page.lines if in_table.get(id(l)) and in_table[id(l)][0] == box])
        text = "\n".join(r.text for r in rows)
        _place(out, block("table", text, box, table=table, basis="drawn lines"))
        missing = _letters([text]) - _letters(c or "" for r in table.rows for c in r)
        if sum(missing.values()) > 2:
            warnings.append(ExtractionWarning(code="table_incomplete", page_number=number, message=(
                f"In the table on page {number}, {sum(missing.values())} letters could not be placed in a cell. "
                "The block's text has them all; check the cells against the original.")))
    for box in page.pictures:
        _place(out, block("image", "", box))
    for words in page.picture_words:
        p = Paragraph(to_rows(words))
        kind = "heading" if heading_basis(p.text, len(p.rows)) else "paragraph"
        _place(out, block(kind, p.text, tuple(round(v, 1) for v in p.box), confidence=p.confidence, basis="words in a picture").model_copy(update={"method": "ocr"}))
    for p in to_paragraphs(to_rows(beside)):
        _place(out, block("unknown", p.text, p.box, basis="small print beside the text"))
    out += [block("footnote", p.text, p.box, basis="small print below the text") for p in notes]
    angled = [block("unknown", l.text, l.box, basis="text at an angle") for l in page.angled]
    margins = {"header": [], "footer": []}
    for zone, row in page.margin:
        margins[zone].append(block(zone, row.text, row.box, confidence=Paragraph([row]).confidence, basis="repeated in the margin, or a page number"))
    out = [*margins["header"], *out, *angled, *margins["footer"]]
    lost = page.found - _letters(b.text for b in out)
    if lost:
        warnings.append(ExtractionWarning(code="text_lost", page_number=number, message=(
            f"{sum(lost.values())} letters on page {number} did not reach any block. This is a fault in the program: compare the page.")))
    return out


def _as_block(p: Paragraph, usual: float, styled: bool, block) -> ExtractedBlock:
    basis = heading_basis(p.text, len(p.rows), larger=styled and p.size >= 1.15 * usual, bold=styled and p.bold)
    return block("heading" if basis else "paragraph", p.text, tuple(round(v, 1) for v in p.box), confidence=p.confidence, basis=basis)


def _place(blocks: list[ExtractedBlock], new: ExtractedBlock) -> None:
    """Before the first block that starts below it."""
    at = next((i for i, b in enumerate(blocks) if b.bbox[1] >= new.bbox[1]), len(blocks))
    blocks.insert(at, new)


def _beside(lines: list[Line], usual: float) -> list[Line]:
    """Small print outside the text column: the side notes of an Act ("Short title, extent and commencement").
    Read across, they would end up in the middle of its sentences."""
    text = [l for l in lines if l.size > SMALL_PRINT * usual]
    if len(text) < 5:
        return []
    left, right = min(l.box[0] for l in text), max(l.box[2] for l in text)
    return [l for l in lines if l.size <= SMALL_PRINT * usual and (l.box[0] >= right - 2 or l.box[2] <= left + 2)]


def _footnotes(rows: list[Row], usual: float) -> tuple[list[Paragraph], list[Row]]:
    """Small print at the end of the page that starts with a number or a star."""
    start = len(rows)
    while start and rows[start - 1].size <= SMALL_PRINT * usual:
        start -= 1
    while start < len(rows) and not _FOOTNOTE.match(rows[start].text):
        start += 1
    if start in (0, len(rows)):
        return [], rows
    notes: list[list[Row]] = []
    for row in rows[start:]:
        if _FOOTNOTE.match(row.text) or not notes:
            notes.append([row])
        else:
            notes[-1].append(row)
    return [Paragraph(n) for n in notes], rows[:start]


# --- Small things ---------------------------------------------------------------------------------

def _letters(texts) -> Counter:
    return Counter(c for t in texts for c in t if not c.isspace() and c != "^")


def _overlap(inner: BBox, outer: BBox) -> float:
    """Share of `inner` that lies in `outer`."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return max(0.0, width) * max(0.0, height) / area if area else 0.0


def _usual_size(sizes: list[tuple[float, int]]) -> float:
    """The letter size of most of the text."""
    return median([s for s, n in sizes for _ in range(1 + n // 10)]) if sizes else 11.0


def _include_form_fields(document: pymupdf.Document, warnings: list[ExtractionWarning]) -> None:
    """Make filled-in form fields and typed notes part of the pages, in memory only."""
    notes = sum(1 for page in document for a in page.annots() or [])
    if document.is_form_pdf or notes:
        document.bake()
        warnings.append(ExtractionWarning(code="form_or_notes", level="notice", message=(
            "The PDF has form fields or notes added on top of the text. What is visible of them was read as text. "
            "Digital signatures were not checked.")))


def _metadata(document: pymupdf.Document) -> dict:
    meta = document.metadata or {}
    return {"page_count": document.page_count, "title": meta.get("title") or None, "author": meta.get("author") or None,
            "producer": meta.get("producer") or meta.get("creator") or None,
            "created": _date(meta.get("creationDate")), "modified": _date(meta.get("modDate"))}


def _date(value: str | None) -> datetime | None:
    """"D:20240131120000+05'30'". Anything else: None."""
    m = re.match(r"D:(\d{4})(\d\d)(\d\d)(\d\d)?(\d\d)?(\d\d)?(?:([+-])(\d\d)'?(\d\d)?|Z)?", value or "")
    if not m:
        return None
    zone = timezone.utc
    if m.group(7):
        zone = timezone((1 if m.group(7) == "+" else -1) * timedelta(hours=int(m.group(8)), minutes=int(m.group(9) or 0)))
    try:
        return datetime(*(int(m.group(i) or 0) for i in range(1, 7)), tzinfo=zone)
    except ValueError:
        return None
