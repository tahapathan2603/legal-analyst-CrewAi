"""Show the single clauses, paragraphs or sections of a PDF or Word file, and what each is about.

Without --classify nothing leaves this computer: code finds the provisions, and sorts those whose
heading and words agree. With --classify the text of the others goes to the model provider (.env).

    .venv/bin/python -m scripts.find_provisions agreement.pdf                    # free, nothing is sent
    .venv/bin/python -m scripts.find_provisions agreement.pdf --classify         # LIVE
    .venv/bin/python -m scripts.find_provisions agreement.pdf --full --json out.json
The kind of document is taken from its title. If that is not enough, let Phase 2 find it first:
    .venv/bin/python -m scripts.understand_document order.pdf --json u.json      # LIVE
    .venv/bin/python -m scripts.find_provisions order.pdf --understanding u.json
Exit code: 0 provisions found, 1 none or not read.
"""

import argparse
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # uploaded documents are private
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from src.config.settings import get_settings  # noqa: E402
from src.ingestion.files import DocumentRejected  # noqa: E402
from src.ingestion.ocr import find_tesseract  # noqa: E402
from src.ingestion.pipeline import extract_file  # noqa: E402
from src.provisions.engine import MAX_REQUESTS, Classifier, identify_provisions  # noqa: E402
from src.schemas.provisions import Provision, ProvisionCollection  # noqa: E402
from src.schemas.understanding import DocumentUnderstanding  # noqa: E402


def about(p: Provision) -> str:
    c = p.classification
    if p.kind in ("opening", "signature"):
        return p.kind.upper()
    if not c.categories:
        return "not classified"
    how = {"heading": "heading and words", "parent": "from its parent", "model": "model"}[c.basis]
    return f"{', '.join(c.categories)}{f' ({c.subject})' if c.subject else ''} [{how}{'' if c.certain else ', NOT CERTAIN'}]"


def show(r: ProvisionCollection, full: bool) -> None:
    print(f"{r.file_name} | {r.document_id}\nTYPE: {r.document_type or 'not known from its title'}\nSTATUS: {r.status}")
    for limit in r.limitations:
        print(f"  ! {limit}")
    print()
    for p in r.provisions:
        margin = "    " * (len(r.path(p.provision_id)) - 1)
        pages = f"page {', '.join(map(str, p.page_numbers))} | " if p.page_numbers else ""
        blocks = p.source_block_ids[0] if len(p.source_block_ids) == 1 else f"{p.source_block_ids[0]}..{p.source_block_ids[-1]}"
        print(f"{margin}{p.provision_id} {p.number or '-'} {' '.join((p.heading or '(no heading)').split())[:80]}  =>  {about(p)}  <{pages}{blocks}>"
              + (f" in {p.attached_document}" if p.attached_document else ""))
        text = " ".join(p.original_text.split())
        print(f"{margin}      {text if full or len(text) <= 160 else text[:160] + ' ...'}")
        for n in p.notes:
            print(f"{margin}      ? {n.message}")
    to_sort = [p for p in r.provisions if p.kind in ("provision", "schedule")]
    counts = Counter(c for p in to_sort for c in p.classification.categories)
    by = Counter(p.classification.basis for p in to_sort)
    print(f"\n{len(to_sort)} {r.called}s and schedules: {by['heading'] + by['parent']} sorted by code or parent, {by['model']} by the model, {by[None]} not classified; "
          f"{sum(bool(p.notes) for p in r.provisions)} with something to check (?).")
    print("SUBJECTS: " + (", ".join(f"{c} {n}" for c, n in counts.most_common()) or "none"))
    if r.left_out:
        print("LEFT OUT: " + ", ".join(f"{n} x {why}" for why, n in Counter(r.left_out.values()).most_common()))
    print("Every word shown is copied from the document. Where a provision ends, and its subject, can still be wrong.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Show the clauses of a legal document and what each is about.")
    parser.add_argument("file", type=Path)
    parser.add_argument("--classify", action="store_true", help="LIVE: ask the model about those that code cannot sort (sends their text)")
    parser.add_argument("--understanding", type=Path, help="the --json file of scripts.understand_document for the same document")
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS, help=f"requests to the model at most (default {MAX_REQUESTS})")
    parser.add_argument("--full", action="store_true", help="show the whole text of each provision")
    parser.add_argument("--ocr", default="eng", help="languages for scanned pages (default eng), or 'off'")
    parser.add_argument("--json", type=Path, help="save the whole result here")
    args = parser.parse_args()
    try:
        document = extract_file(args.file, None if args.ocr == "off" else find_tesseract(args.ocr))
        understanding = DocumentUnderstanding.model_validate_json(args.understanding.read_text()) if args.understanding else None
        result = identify_provisions(document, understanding)
    except (DocumentRejected, OSError, ValueError) as error:
        print(f"Not read: {error}")
        return 1
    needed = len(Classifier(document, result, understanding).batches())
    if args.classify and needed:
        print(f"Sending text to {get_settings().provider} in {min(needed, args.max_requests)} of {needed} request(s), about one a minute ...\n")
        result = identify_provisions(document, understanding, use_model=True, max_requests=args.max_requests)
    show(result, args.full)
    if not args.classify and needed:
        print(f"\nThe rest could be sorted by the model in about {needed} request(s): add --classify."
              + ("" if result.document_type else " The kind of document is not known, so run scripts.understand_document first (see --help)."))
    if args.json:
        args.json.write_text(result.model_dump_json(indent=1))
    return 0 if result.status != "nothing_found" else 1


if __name__ == "__main__":
    raise SystemExit(main())
