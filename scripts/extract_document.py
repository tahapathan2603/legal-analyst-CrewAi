"""Read a PDF or Word file and show what was found. No LLM, no network: the file stays on this computer.

    .venv/bin/python scripts/extract_document.py agreement.pdf
    .venv/bin/python scripts/extract_document.py deed.pdf --ocr eng+hin   # other languages for scanned pages
    .venv/bin/python scripts/extract_document.py agreement.docx --json out.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.files import DocumentRejected  # noqa: E402
from src.ingestion.ocr import find_tesseract  # noqa: E402
from src.ingestion.pipeline import extract_file  # noqa: E402
from src.schemas.document import ExtractedDocument  # noqa: E402


def show(d: ExtractedDocument) -> None:
    m = d.metadata
    print(f"{m.file_name} | {m.file_type} | {m.page_count or '-'} pages | {d.document_id}\nSTATUS: {d.status}")
    for w in d.warnings:
        print(f"  {'!' if w.level == 'warning' else '-'} {w.message}")
    page = None
    for b in d.blocks:
        if b.page_number != page:
            page = b.page_number
            print(f"\n--- page {page} ---")
        depth = (b.numbering.level or 1) - 1 if b.numbering else 0
        tags = [b.content_type] + ([b.section_marker] if b.section_marker else []) + ([f"OCR {b.confidence:.2f}"] if b.confidence is not None else [])
        print(f"{b.block_id} {'    ' * depth}[{', '.join(tags)}] {b.clean_text}")
        for c in b.tracked_changes:
            print(f"      {c.kind}: \"{c.text}\"")


def main() -> int:
    parser = argparse.ArgumentParser(description="Show what the ingestion pipeline reads from a document.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--ocr", default="eng", help="languages for scanned pages (default eng), or 'off'")
    parser.add_argument("--json", type=Path, help="save the whole extraction here")
    args = parser.parse_args()
    ocr = None if args.ocr == "off" else find_tesseract(args.ocr)
    if ocr is None and args.ocr != "off":
        print(f"(Tesseract with '{args.ocr}' is not installed: scanned pages will not be read)")
    try:
        document = extract_file(args.file, ocr)
    except (DocumentRejected, OSError) as error:
        print(f"Not read: {error}")
        return 1
    show(document)
    if args.json:
        args.json.write_text(document.model_dump_json(indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
