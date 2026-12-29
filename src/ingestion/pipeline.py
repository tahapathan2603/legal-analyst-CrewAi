"""The way in: a PDF or Word file goes in, an ExtractedDocument comes out. Code only, no LLM.

  files.py      Is it a file we can read? Type by content, size, damage, password.
  pdf.py        PDF pages to blocks       (layout.py: lines to paragraphs; ocr.py: scans)
  word.py       Word files to blocks
  structure.py  numbers, hierarchy, schedules, signature parts   (numbering.py)
  quality.py    warnings about the whole document

A file that cannot be read at all raises DocumentRejected. A file that can be read in part
does not: its status says "partial" or "unreadable", and its warnings say what is missing.
"""

from pathlib import Path

from src.ingestion.files import MAX_FILE_BYTES, DocumentRejected, detect_type, fingerprint
from src.ingestion.ocr import Ocr
from src.ingestion.pdf import read_pdf
from src.ingestion.quality import check, status_of
from src.ingestion.structure import organise
from src.ingestion.word import read_word
from src.schemas.document import DocumentMetadata, ExtractedDocument, ExtractionWarning


def extract_file(path: str | Path, ocr: Ocr | None = None) -> ExtractedDocument:
    path = Path(path)
    if path.stat().st_size > MAX_FILE_BYTES:  # before reading it into memory
        detect_type(b"\0" * (MAX_FILE_BYTES + 1))
    return extract_document(path.read_bytes(), path.name, ocr)


def extract_document(data: bytes, file_name: str, ocr: Ocr | None = None) -> ExtractedDocument:
    """`ocr` reads scanned pages (src/ingestion/ocr.py: find_tesseract). Without it they are reported as not read."""
    file_type = detect_type(data)
    sha256 = fingerprint(data)
    meta, pages, blocks, warnings = read_pdf(data, ocr) if file_type == "pdf" else read_word(data)
    if not any(b.text.strip() or b.content_type == "image" for b in blocks) and all(p.status == "empty" for p in pages):
        raise DocumentRejected("empty_document", "The file opens, but there is nothing in it: no text and no pictures.")
    ending = Path(file_name).suffix.lower()
    if ending != f".{file_type}":
        warnings.insert(0, ExtractionWarning(code="wrong_file_ending", level="notice", message=(
            f"The file is named '{ending or 'without an ending'}', but its content is {file_type.upper()}. It was read as {file_type.upper()}.")))
    organise(blocks, warnings)
    for page in pages:
        page.block_ids = [b.block_id for b in blocks if b.page_number == page.page_number]
    return ExtractedDocument(
        document_id=f"doc-{sha256[:16]}",
        metadata=DocumentMetadata(file_name=Path(file_name).name, file_type=file_type, size_bytes=len(data), sha256=sha256, **meta),
        status=status_of(pages, blocks), pages=pages, blocks=blocks, warnings=warnings + check(pages, blocks))
