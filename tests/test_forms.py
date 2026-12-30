"""Filled-in forms, offline: labels beside values, letters in boxes, circles to tick, words in pictures.

The sample (tests/document_samples.py, loan_file) is made up, but drawn the way a real loan file was in
which all of these went wrong.
"""

import pymupdf
import pytest

from src.ingestion.layout import Line, split_columns, to_rows
from src.ingestion.pipeline import extract_document
from tests import document_samples as samples
from tests.test_ingestion import codes, needs_tesseract, starting


@pytest.fixture(scope="module")
def form():
    return extract_document(samples.loan_file(), "loan.pdf")


def texts(d, page: int) -> list[str]:
    return [b.text for b in d.blocks if b.page_number == page]


# --- Labels and values ---------------------------------------------------------------------------

@pytest.mark.parametrize("label, value", samples.SCHEDULE_ROWS)
def test_a_value_stays_beside_its_label(form, label, value):
    assert f"{label}\t{value}" in texts(form, 2)


def test_signature_boxes_side_by_side_are_kept_apart(form):
    assert "by the within named Guarantor\tby the within named Lender" in "\n".join(texts(form, 2))


def side_by_side(left: list[str], right: list[str]) -> list[bool]:
    lines = [Line(t, (x, 100 + 15 * i, x + 200, 111 + 15 * i), 11) for x, side in ((72, left), (340, right)) for i, t in enumerate(side)]
    return [column for column, _ in split_columns(to_rows(lines))]


def test_only_running_text_is_a_column():
    running = ["The tenant shall keep the", "flat in good order and", "shall allow the owner to", "inspect it once a month."]
    assert side_by_side(running, running) == [True, True]
    assert side_by_side(["Name", "Address", "Occupation", "Income"], ["Asha Example", "Pune", "Teacher", "Rs. 40,000"]) == [False]
    assert side_by_side(["a) name", "b) address", "c) occupation", "d) income"], ["Asha", "Pune", "Teacher", "Nil"]) == [False]  # "a)" is a number, not a word
    assert side_by_side(["किरायेदार मकान को अच्छी", "हालत में रखेगा और हर माह"] * 2, ["मालिक को किराया देगा और", "रसीद लेगा यदि वह मांगे"] * 2) == [True, True]


# --- Letters in boxes --------------------------------------------------------------------------------

@pytest.mark.parametrize("page, words", [
    (2, "Effective Date\t31-05-2023"), (5, "Name of Proposer: VIKRAM SAMPLE"), (5, "Loan Tenure: 24 years"), (5, "Date of Birth: 10/10/2001 One EMI Amount: 2790")])
def test_letters_in_boxes_are_one_word(form, page, words):
    assert words in "\n".join(texts(form, page)) and not any(b.table for b in form.blocks)


def test_single_letters_without_boxes_are_left_alone():
    page_file = pymupdf.open()
    page = page_file.new_page()
    for i, letter in enumerate("ABCD"):
        page.insert_text((72 + 14 * i, 100), letter, fontsize=8)
    page.draw_rect(pymupdf.Rect(60, 80, 300, 120))
    assert extract_document(page_file.tobytes(), "x.pdf").blocks[0].clean_text == "A B C D"


def test_a_table_with_narrow_columns_stays_a_table():
    p = samples.Pages()
    p.table([["Item", "1", "2"], ["Fans", "4", "5"], ["Lamps", "6", "7"]], [80, 30, 30])
    [table] = [b for b in extract_document(p.bytes(), "x.pdf").blocks if b.table]
    assert table.table.rows[1] == ["Fans", "4", "5"]


# --- Circles and squares to tick --------------------------------------------------------------------------

def test_ticked_and_empty_circles_are_told_apart(form):
    lines = "\n".join(b.clean_text for b in form.blocks if b.page_number == 5)
    assert "Occupation: ☐ Salaried ☑ Self Employed" in lines and "Are you taking any medication? ☐ Yes ☐ No" in lines


def answered(draw) -> str:
    """Yes and No, with something drawn at x = 72 and x = 120."""
    source = pymupdf.open()
    page = source.new_page()
    page.insert_text((82, 100), "Yes", fontsize=9)
    page.insert_text((130, 100), "No", fontsize=9)
    draw(page)
    return "\n".join(b.clean_text for b in extract_document(source.tobytes(), "x.pdf").blocks)


def test_squares_can_be_ticked_too():
    def squares(page):
        for x in (70, 118):
            page.draw_rect(pymupdf.Rect(x, 92, x + 9, 101), width=0.7)
        page.insert_text((71.8, 100), "x", fontsize=10, fontname="hebo")
    assert answered(squares) == "☑ Yes ☐ No"


def test_a_faint_mark_is_not_decided():
    def faint(page):
        for x in (70, 118):
            page.draw_rect(pymupdf.Rect(x, 92, x + 9, 101), width=0.7)
        page.draw_line((73.5, 97), (75, 97), width=0.5)
    text = answered(faint)
    assert text == "[?] Yes ☐ No"


def test_a_single_dot_is_a_bullet_and_not_an_answer():
    def bullets(page):
        page.draw_circle((60, 97), 3, fill=(0, 0, 0))
    assert answered(bullets).split() == ["Yes", "No"]


# --- Words in pictures --------------------------------------------------------------------------------------

def reads(*lines):
    """An OCR program that finds the same lines in every picture, and the calls it got."""
    calls = []

    def ocr(png: bytes):
        calls.append(png)
        return [Line(text, (10, 10 + 40 * i, 400, 40 + 40 * i), 30, confidence=score) for i, (text, score) in enumerate(lines)]
    return ocr, calls


def test_clear_words_in_a_picture_become_a_block():
    ocr, calls = reads(("SCHEDULE CUM KEY FACT STATEMENT", 0.93))
    d = extract_document(samples.loan_file(), "loan.pdf", ocr)
    [first, second, *_] = [b for b in d.blocks if b.method == "ocr"]
    assert (second.content_type, second.confidence, second.page_number, second.basis) == ("heading", 0.93, 2, "words in a picture")
    assert d.blocks.index(second) < d.blocks.index(starting(d, "Effective Date")) and len(calls) == 4
    assert "read_picture" in codes(d) and d.status == "complete"


def test_a_picture_that_cannot_be_read_is_reported_and_its_noise_left_out():
    ocr, _ = reads(("QULpSSHen AS Cpenpsdr", 0.31))
    d = extract_document(samples.loan_file(), "loan.pdf", ocr)
    assert not any("QULpSSHen" in b.text for b in d.blocks)
    [w] = [w for w in d.warnings if w.code == "picture_not_read" and w.page_number == 5]
    assert "2 picture(s)" in w.message


def test_without_an_ocr_program_every_picture_is_reported(form):
    assert {w.page_number for w in form.warnings if w.code == "picture_not_read"} == {1, 2, 5}


def test_a_picture_that_repeats_is_read_once():
    p = samples.Pages()
    logo = samples._picture_of("EXAMPLE BANK", width=200)
    for n in range(4):
        p.page.insert_image(pymupdf.Rect(72, 40, 272, 66), stream=logo)
        p.add(f"Text of page number {n + 1}, which is long enough to count as a page with words of its own on it.")
        if n < 3:
            p.new_page()
    ocr, calls = reads(("EXAMPLE BANK", 0.95))
    d = extract_document(p.bytes(), "x.pdf", ocr)
    assert len(calls) == 1 and sum("EXAMPLE BANK" in b.text for b in d.blocks) == 1


@needs_tesseract
def test_a_real_ocr_program_reads_the_banners_and_not_the_scribble():
    from src.ingestion.ocr import find_tesseract
    d = extract_document(samples.loan_file(), "loan.pdf", find_tesseract("eng"))
    assert [b.clean_text for b in d.blocks if b.method == "ocr"] == ["TWO WHEELER FINANCE BOOKLET", "SCHEDULE CUM KEY FACT STATEMENT"]


# --- Notices --------------------------------------------------------------------------------------------------

def test_a_year_at_the_foot_of_every_page_is_not_its_number(form):
    assert [p.printed_number for p in form.pages] == [None] * 5


def test_lines_with_gaps_are_mentioned_once_for_the_document():
    p = samples.Pages()
    for n in range(3):
        for item in ("Rent", "Water", "Repairs", "Light"):
            p.page.insert_text((72, p.y), item)
            p.page.insert_text((300, p.y), f"{n + 1},000")
            p.y += 16
        if n < 2:
            p.new_page()
    [w] = [w for w in extract_document(p.bytes(), "x.pdf").warnings if w.code == "possible_table"]
    assert "page 1, 2, 3" in w.message
