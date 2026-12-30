"""Document ingestion, offline: made-up legal documents (tests/document_samples.py) in, structure out.

The rule behind most of these tests: what is on the page arrives in the right order with its
numbers, and what could not be read is reported, never passed over.
"""

import random
import shutil
from collections import Counter

import docx
import pymupdf
import pytest

from src.ingestion import files, pdf
from src.ingestion.files import DocumentRejected, detect_type
from src.ingestion.layout import Line, split_columns, to_rows
from src.ingestion.numbering import Outline, parse_marker
from src.ingestion.ocr import OcrFailed, find_tesseract, parse_tsv
from src.ingestion.pipeline import extract_document, extract_file
from src.ingestion.structure import section_marker
from src.schemas.document import ExtractedDocument
from tests import document_samples as samples

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")


def codes(d: ExtractedDocument) -> set[str]:
    return {w.code for w in d.warnings}


def starting(d: ExtractedDocument, words: str):
    return next(b for b in d.blocks if b.clean_text.startswith(words))


def letters(text: str) -> Counter:
    return Counter(c for c in text if not c.isspace() and c != "^")


@pytest.fixture(scope="module")
def rent() -> ExtractedDocument:
    return extract_document(samples.rent_agreement(), "rent.pdf")


@pytest.fixture(scope="module")
def service() -> ExtractedDocument:
    return extract_document(samples.service_agreement(), "service.docx")


# --- 1, 3, 4, 7: a typed agreement -------------------------------------------------------------

def test_nested_numbers_keep_their_place(rent):
    assert rent.status == "complete"
    assert rent.path(starting(rent, "(ii) paid by a cheque").block_id) == ["2", "2.1", "(b)", "(ii)"]
    assert rent.path(starting(rent, "4.2").block_id) == ["4", "4.2"]
    assert [c.numbering.label for c in rent.children(starting(rent, "2. Rent").block_id)] == ["2.1", "2.2"]
    assert "number_skipped" not in codes(rent)


def test_text_is_kept_as_found_and_cleaned_only_on_request(rent):
    b = starting(rent, "1.1")
    assert "\n" in b.text and "\n" not in b.clean_text and "Rs. 1,50,000" in b.clean_text
    assert b.page_number == 1 and b.bbox[0] < b.bbox[2] and b.method == "pdf_text" and b.confidence is None


def test_blocks_are_in_reading_order(rent):
    assert [b.sequence for b in rent.blocks] == list(range(1, len(rent.blocks) + 1))
    order = [starting(rent, w).sequence for w in ("RENT AGREEMENT", "1. Definitions", "2.1", "(a) Rs", "2.2", "Period", "3. Deposit", "4.1", "SCHEDULE I", "ANNEXURE A", "IN WITNESS")]
    assert order == sorted(order)


def test_a_table_keeps_its_rows_and_its_place(rent):
    [table] = [b for b in rent.blocks if b.content_type == "table"]
    assert table.table.rows[2] == ["September to February", "Rs. 26,250", "5th"]
    assert rent.blocks[table.sequence - 2].numbering.label == "2.2"


def test_schedules_and_annexures_hold_their_own_paragraphs(rent):
    schedule, annexure = starting(rent, "SCHEDULE I"), starting(rent, "ANNEXURE A")
    assert (schedule.section_marker, annexure.section_marker) == ("schedule", "annexure")
    flat, fans = starting(rent, "1. Flat No. 12"), starting(rent, "1. Four ceiling fans")
    assert (flat.part_id, fans.part_id) == (schedule.block_id, annexure.block_id)
    assert flat.numbering.level == fans.numbering.level == 1 and flat.parent_id is None  # not part of clause 4
    assert starting(rent, "4.1").part_id is None and starting(rent, "IN WITNESS").section_marker == "signature"


def test_headers_and_footers_are_set_apart_but_kept(rent):
    assert [b.content_type for b in rent.blocks if b.text.startswith("Rent Agreement - Flat")] == ["header", "header"]
    assert [p.printed_number for p in rent.pages] == ["1 of 3", "2 of 3"]
    [missing] = [w for w in rent.warnings if w.code == "pages_missing"]  # the sample says 3 pages and has 2
    assert "3 pages" in missing.message


def test_citations_at_the_foot_of_the_page_are_not_a_footer():
    """Supreme Court judgments: "7 (1994) 6 SCC 632" on one page, "4 (1970) 1 SCC 248" on another."""
    p = samples.Pages(footer="{n}")
    for n in range(5):
        if n:
            p.new_page()
        p.add("The court considers the submissions of counsel at some length and turns to the precedents. " * 3)
        p.page.insert_text((72, 770), f"{n + 4} ({(1970, 1994, 1978, 1975, 1997)[n]}) {(1, 6, 1, 2, 1)[n]} SCC {(248, 632, 248, 148, 301)[n]}", fontsize=8)
    d = extract_document(p.bytes(), "j.pdf")
    assert [b.content_type for b in d.blocks if "SCC" in b.text] == ["footnote"] * 5
    assert [p.printed_number for p in d.pages] == ["1", "2", "3", "4", "5"]


# --- 2: Word --------------------------------------------------------------------------------------

def test_words_automatic_numbers_are_worked_out(service):
    """Word stores "yearly returns." and draws the "(b)" itself."""
    b = starting(service, "(b) yearly returns.")
    assert b.text == "yearly returns." and b.numbering.source == "automatic"
    assert service.path(b.block_id) == ["1", "1.2", "(b)"]
    assert starting(service, "2 Fees").numbering.level == 1
    annexure = starting(service, "ANNEXURE 1")
    assert [b.numbering.label for b in service.blocks if b.part_id == annexure.block_id and b.numbering] == ["1", "2"]  # counts again


def test_tracked_changes_are_read_as_accepted_and_reported(service):
    b = starting(service, "2.1 The Client shall pay")
    assert b.text == "The Client shall pay within 45 days of the invoice."  # python-docx would say "within  days"
    assert [(c.kind, c.text, c.author) for c in b.tracked_changes] == [("deleted", "30", "Reviewer"), ("inserted", "45", "Reviewer")]
    assert "tracked_changes" in codes(service)


def test_word_tables_controls_and_margins(service):
    [table] = [b for b in service.blocks if b.content_type == "table"]
    assert table.table.rows == [["Service", "Fee", None], ["", "Month", "Year"], ["Accounts", "Rs. 8,000", "Rs. 90,000"]]
    assert starting(service, "Start date: 1 May 2026")  # inside a content control
    assert [b.content_type for b in (service.blocks[0], service.blocks[-1])] == ["header", "footer"]
    assert starting(service, "ANNEXURE 1").page_break_before
    assert service.pages == [] and all(b.page_number is None for b in service.blocks) and "no_pages" in codes(service)
    assert service.metadata.title == "Service Agreement"


def test_word_heading_styles_give_the_hierarchy():
    d = docx.Document()
    for text, level in (("Terms", 1), ("Payment", 2), ("Late payment", 3), ("Delivery", 2)):
        d.add_heading(text, level)
    out = extract_document(samples.as_docx(d), "h.docx")
    parents = {b.text: b.parent_id and out.block(b.parent_id).text for b in out.blocks}
    assert parents == {"Terms": None, "Payment": "Terms", "Late payment": "Payment", "Delivery": "Terms"}
    assert out.blocks[0].basis.lower() == "style 'heading 1'"


# --- 5, 6: scans -----------------------------------------------------------------------------------

def test_a_scan_without_ocr_is_never_a_success():
    d = extract_document(samples.scanned(samples.judgment()), "scan.pdf")
    assert d.status == "unreadable" and [p.status for p in d.pages] == ["not_read", "not_read"]
    assert sum(w.code == "scanned_page" and w.level == "warning" for w in d.warnings) == 2


def test_a_mixed_file_is_judged_page_by_page():
    d = extract_document(samples.scanned(samples.rent_agreement(), only={2}), "mixed.pdf")
    assert d.status == "partial" and [p.status for p in d.pages] == ["extracted", "not_read"]
    assert "mixed_pages" in codes(d) and starting(d, "2.1").page_number == 1


@needs_tesseract
def test_ocr_reads_a_scan_with_the_same_structure(rent):
    d = extract_document(samples.scanned(samples.rent_agreement()), "scan.pdf", find_tesseract())
    assert d.status == "complete" and {p.status for p in d.pages} == {"ocr"} and "read_by_ocr" in codes(d)
    b = starting(d, "(ii) paid by a cheque")
    assert d.path(b.block_id) == ["2", "2.1", "(b)", "(ii)"] and b.method == "ocr" and 0.7 < b.confidence <= 1
    read, true = (sum((letters(x.text) for x in doc.blocks), Counter()) for doc in (d, rent))
    assert sum((read & true).values()) > 0.97 * sum(true.values())
    assert {"schedule", "annexure"} <= {b.section_marker for b in d.blocks}


def fake_ocr(png: bytes) -> list[Line]:
    return [Line("1. The Tenant shall pay.", (300, 600, 1500, 650), 50, confidence=0.4)]


def test_ocr_scores_are_kept_and_low_ones_reported():
    d = extract_document(samples.scanned(samples.judgment(), only={1}), "scan.pdf", fake_ocr)
    b = starting(d, "1. The Tenant")
    assert b.confidence == 0.4 and b.bbox == (72.0, 144.0, 360.0, 156.0)  # pixels at 300 dpi to points
    assert "low_confidence" in codes(d)


def test_a_failing_ocr_program_does_not_stop_the_document():
    def broken(png):
        raise OcrFailed("Tesseract stopped with code 1")
    d = extract_document(samples.scanned(samples.rent_agreement(), only={2}), "mixed.pdf", broken)
    assert d.status == "partial" and "ocr_failed" in codes(d) and starting(d, "2.1")
    nothing = extract_document(samples.scanned(samples.rent_agreement(), only={2}), "mixed.pdf", lambda png: [])
    assert nothing.status == "partial" and "ocr_found_nothing" in codes(nothing)


def test_ocr_keeps_table_cells_apart():
    def row(word, text, x):
        return f"5\t1\t1\t1\t1\t{word}\t{x}\t100\t80\t30\t96\t{text}"
    lines = parse_tsv("\n".join(["header", row(1, "April", 100), row(2, "rent", 190), row(3, "25,000", 700)]))
    assert [(l.text, l.confidence) for l in lines] == [("April rent", 0.96), ("25,000", 0.96)]


def test_a_scan_with_somebody_elses_ocr_behind_it_is_flagged():
    source = pymupdf.open(stream=samples.judgment())
    page = source[0]
    page.insert_image(page.rect, stream=page.get_pixmap(dpi=100).tobytes("png"), overlay=False)
    d = extract_document(source.tobytes(), "x.pdf")
    assert d.pages[0].status == "extracted" and "text_over_picture" in codes(d)


# --- 8: badly made documents ------------------------------------------------------------------------

def test_a_badly_formatted_notice(rent):
    d = extract_document(samples.legal_notice(), "notice.pdf")
    assert [b.numbering.label for b in d.blocks if b.numbering] == ["1)", "2)"]
    assert starting(d, "Sub: Demand").numbering is None and "Rs. 4.5 lakh" in starting(d, "Sub: Demand").text
    [w] = [w for w in d.warnings if w.code == "possible_table"]
    assert "Interest\t54,000" in "\n".join(d.block(i).text for i in w.block_ids)  # read across, not down


def test_columns_are_read_one_after_the_other():
    d = extract_document(samples.two_columns(), "gazette.pdf")
    text = " ".join(b.clean_text for b in d.blocks)
    assert text.index("left column line 12") < text.index("right column line 01") and "columns" in codes(d)


def test_names_beside_each_other_are_not_columns():
    rows = to_rows([Line(t, (x, 100 + 15 * i, x + 90, 111 + 15 * i), 11) for i in range(3) for x, t in ((72, "Owner"), (340, "Tenant"))])
    assert [column for column, _ in split_columns(rows)] == [False]


def test_a_page_stored_sideways_is_turned():
    source = pymupdf.open(stream=samples.rent_agreement())
    for page in source:
        page.set_rotation(90)
    d = extract_document(source.tobytes(), "x.pdf")
    assert starting(d, "2.1").bbox[2] > starting(d, "2.1").bbox[0] + 100 and d.pages[0].turned and "page_turned" in codes(d)


def test_side_notes_of_an_act_stay_out_of_its_sentences():
    p = samples.Pages(justify_width=330)
    for n in range(1, 6):
        y = p.y
        p.add(f"{n}. This Act extends to the whole of the example State and to every person who lives in it, whatever that person's nationality may be.")
        p.page.insert_text((440, y), "Short title and", fontsize=8)
        p.page.insert_text((440, y + 10), "extent.", fontsize=8)
    d = extract_document(p.bytes(), "act.pdf")
    assert starting(d, "3.").clean_text.endswith("whatever that person's nationality may be.")
    assert sum(b.basis == "small print beside the text" for b in d.blocks) == 5


def test_a_raised_note_number_does_not_change_an_amount():
    source = pymupdf.open()
    source.new_page().insert_htmlbox(pymupdf.Rect(72, 72, 500, 200), "<p>The fee is Rs. 5,000<sup>1</sup> for each month.</p>")
    text = extract_document(source.tobytes(), "x.pdf").blocks[0].text
    assert "5,000^1" in text and "5,0001" not in text


def test_form_fields_are_read():
    source = pymupdf.open()
    page = source.new_page()
    page.insert_text((72, 100), "Name of the tenant:")
    field = pymupdf.Widget()
    field.field_name, field.field_type, field.field_value, field.rect = "t", pymupdf.PDF_WIDGET_TYPE_TEXT, "Vikram Sample", pymupdf.Rect(200, 88, 350, 106)
    page.add_widget(field)
    d = extract_document(source.tobytes(), "form.pdf")
    assert "Vikram Sample" in " ".join(b.text for b in d.blocks) and "form_or_notes" in codes(d)


# --- 9, 10: files that cannot be read ------------------------------------------------------------------

def refused(data: bytes, name: str = "x.pdf") -> str:
    with pytest.raises(DocumentRejected) as error:
        extract_document(data, name)
    assert len(str(error.value)) > 30  # says what to do
    return error.value.code


def test_files_that_cannot_be_read_say_why():
    good, word = samples.judgment(), samples.service_agreement()
    locked = pymupdf.open(stream=good).tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    assert refused(b"") == "empty_file"
    assert refused(b"%PDF-1.7 and then nothing") == "corrupted"
    assert refused(word[: len(word) // 2], "x.docx") == "corrupted"
    assert refused(locked) == "password_protected"
    assert refused(b"just some words", "contract.pdf") == "unsupported_format"
    assert refused(b"\x89PNG\r\n", "scan.pdf") == "unsupported_format"
    assert refused(b"\xd0\xcf\x11\xe0" + b"\0" * 600, "old.doc") == "unsupported_format"
    blank = pymupdf.open()
    blank.new_page()
    assert refused(blank.tobytes()) == "empty_document" and refused(samples.as_docx(docx.Document()), "x.docx") == "empty_document"


def test_size_limits(monkeypatch):
    with pytest.raises(DocumentRejected) as error:
        detect_type(b"%PDF-1.7" + b"0" * 100, max_bytes=50)
    assert error.value.code == "too_large"
    monkeypatch.setattr(files, "MAX_UNPACKED_BYTES", 1000)
    assert refused(samples.service_agreement(), "bomb.docx") == "too_large"
    monkeypatch.setattr(pdf, "MAX_PAGES", 1)
    assert refused(samples.judgment()) == "too_many_pages"


def test_the_content_decides_the_type_not_the_name(tmp_path):
    path = tmp_path / "agreement.docx"
    path.write_bytes(samples.judgment())
    d = extract_file(path)
    assert d.metadata.file_type == "pdf" and "wrong_file_ending" in codes(d) and d.metadata.file_name == "agreement.docx"


def test_a_damaged_page_does_not_cost_the_others(monkeypatch):
    real = pdf._text_lines
    monkeypatch.setattr(pdf, "_text_lines", lambda page, *more: real(page, *more) if page.number else 1 / 0)
    d = extract_document(samples.rent_agreement(), "x.pdf")
    assert d.status == "partial" and [p.status for p in d.pages] == ["failed", "extracted"] and "page_failed" in codes(d)


# --- What must always hold ---------------------------------------------------------------------------

def test_the_same_file_always_gives_the_same_result(rent):
    data = samples.service_agreement()
    assert extract_document(data, "a.docx").model_dump(exclude={"metadata"}) == extract_document(data, "b.docx").model_dump(exclude={"metadata"})
    assert ExtractedDocument.model_validate_json(rent.model_dump_json()) == rent
    assert rent.document_id == f"doc-{rent.metadata.sha256[:16]}"


@pytest.mark.parametrize("sample", ["rent_agreement", "judgment", "legal_notice", "two_columns"])
def test_no_letter_is_lost(sample):
    """Counted against PyMuPDF's own plain text, not against our reading of the page."""
    data = getattr(samples, sample)()
    d = extract_document(data, "x.pdf")
    assert "text_lost" not in codes(d)
    source = "".join(page.get_text() for page in pymupdf.open(stream=data))
    assert letters("".join(b.text for b in d.blocks)) == letters(source)


def test_lost_text_would_be_reported(monkeypatch):
    monkeypatch.setattr(pdf, "to_paragraphs", lambda rows, *a: [])
    assert "text_lost" in codes(extract_document(samples.judgment(), "x.pdf"))


def test_odd_text_never_breaks_the_structure():
    """The Industrial Relations Code did: clause "(za)" had no reading."""
    pick = random.Random(7)
    tokens = ["(za)", "(hi)", "(i)", "( c )", "4.", "4.1(a)", "4(1)(b)", "(1)", "A.", "iv.", "1.0", "0.5", "Section 9.", "Part II", "12.05.2023", "99999", "•", "SCHEDULE |", "\t", "()", "(", "…", "१.", "Clause", "IX", "l.", "_____", "of"]
    p = samples.Pages()
    for _ in range(300):
        p.add(" ".join(pick.choice(tokens) for _ in range(pick.randint(1, 5))) or "x", after=pick.choice((0, 8)))
    d = extract_document(p.bytes(), "odd.pdf")
    ids = {b.block_id: b.sequence for b in d.blocks}
    assert all(ids[b.parent_id] < b.sequence for b in d.blocks if b.parent_id) and all(d.path(b.block_id) is not None for b in d.blocks)


# --- Numbers --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, label", [
    ("4. Termination", "4"), ("4.1 The Tenant", "4.1"), ("1.0 DEFINITIONS", "1.0"), ("(a) the rent", "(a)"), ("( c ) The Lessor", "( c )"),
    ("4.1(a) the rent", "4.1(a)"), ("Clause 7: Notices", "Clause 7"), ("ARTICLE IV", "ARTICLE IV"), ("1) That you", "1)"), ("12 In I R Coelho", "12"),
    ("4.5 lakh rupees", None), ("12.05.2023 was the date", None), ("10.30 a.m. on Monday", None), ("5 March 2026", None), ("Section 4 of the Act provides", None),
    ("A. B. Sample, Advocate", None), ("2 lakh", None), ("(hi) there", None), ("Rs. 5,000", None), ("2.5 per cent", None),
])
def test_what_is_a_paragraph_number(text, label):
    marker = parse_marker(text)
    assert (marker and marker.label) == label


def outline(*texts: str) -> list[tuple]:
    o, out = Outline(), []
    for n, text in enumerate(texts):
        marker = parse_marker(text)
        placed = marker and o.place(marker, str(n))
        out.append(placed and (placed.level, placed.parent_id and int(placed.parent_id)))
        if placed:
            o.open_inside(text[marker.end:], str(n))
    return out


def test_roman_one_and_the_letter_i():
    assert set(outline("1. x", *(f"({c}) x" for c in "abcdefghij"))[1:]) == {(2, 0)}  # (i) after (h) is a letter
    assert outline("1. x", "(a) x", "(i) x", "(ii) x", "(b) x") == [(1, None), (2, 0), (3, 1), (3, 1), (2, 0)]


def test_a_number_inside_the_first_line_opens_its_list():
    assert outline("2. (a) The term", "(b) The rent", "3. x") == [(1, None), (2, 0), (1, None)]


def test_a_list_that_starts_again_is_not_given_a_place():
    placed = outline("1. x", "2. x", "1. x", "2. x", "3. x")
    assert placed[2] == (None, None) and placed[0] == (1, None)
    assert outline("M. Nagaraj v. Union of India") == [None]


def test_skipped_numbers_are_noticed():
    d = extract_document(samples.Pages().add("1. One thing.").add("2. Two things.").add("5. Five things.").bytes(), "x.pdf")
    [w] = [w for w in d.warnings if w.code == "number_skipped"]
    assert "'5' follows '2'" in w.message


@pytest.mark.parametrize("text, marker", [
    ("SCHEDULE I", "schedule"), ("SCHEDULE ‘A’", "schedule"), ("SCHEDULE OF PROPERTY", "schedule"), ("Annexure A - List of fittings", "annexure"),
    ("THE FIRST SCHEDULE", "schedule"), ("Appendix 2: Forms", "appendix"), ("SCHEDULE |", "schedule"), ("In witness whereof the parties", "signature"),
    ("Schedule I sets out the rent.", None), ("Schedule I – Property ........ 12", None), ("Annexure A forms part of this deed", None), ("The witness said", None),
])
def test_what_opens_a_schedule(text, marker):
    assert section_marker(text) == marker
