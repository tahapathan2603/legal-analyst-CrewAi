"""LIVE: read a PDF or Word file and say what it is about.

The document's text is sent to the configured model provider (.env), and the model's answers are
saved in .cache/ (python -m scripts.saved_answers --clear deletes them; LLM_CACHE=off saves none).
To see only what Phase 1 reads, with nothing sent anywhere: scripts/extract_document.py.

    .venv/bin/python -m scripts.understand_document agreement.pdf
    .venv/bin/python -m scripts.understand_document judgment.pdf --max-parts 12 --json out.json
    .venv/bin/python -m scripts.understand_document agreement.pdf --dry-run    # what it would cost; sends nothing
Exit code: 0 understood (fully or in part), 1 failed or not read.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # uploaded documents are private
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from src.config.settings import get_settings  # noqa: E402
from src.flows.document_understanding_flow import MAX_PARTS, DocumentUnderstandingError, DocumentUnderstandingFlow  # noqa: E402
from src.ingestion.files import DocumentRejected  # noqa: E402
from src.ingestion.ocr import find_tesseract  # noqa: E402
from src.ingestion.pipeline import extract_file  # noqa: E402
from src.schemas.understanding import DocumentUnderstanding, Sourced  # noqa: E402
from src.understanding.reading import estimated_tokens, split_parts  # noqa: E402


def where(item: Sourced) -> str:
    pages = f", page {', '.join(map(str, item.page_numbers))}" if item.page_numbers else ""
    return f"[{', '.join(item.source_block_ids[:4])}{' ...' if len(item.sources) > 4 else ''}{pages}]"


def show(u: DocumentUnderstanding) -> None:
    c = u.classification
    print(f"{u.file_name} | {u.document_id}\nSTATUS: {u.status}")
    for limit in u.limitations:
        print(f"  ! {limit}")
    print(f"\nTYPE: {c.document_type or 'not known'} ({c.category}, {c.certainty})")
    for e in c.evidence:
        print(f"  shown by: \"{e.quote[:120]}\" [{e.block_id}]")
    for a in c.alternatives:
        print(f"  could also be: {a.document_type} ({a.reason})")
    for p in c.parts:
        print(f"  {'contains' if c.category == 'mixed' else 'also contains'}: {p.document_type} {where(p)}")
    for title, one in (("PURPOSE", u.purpose), ("SUBJECT", u.subject_matter)):
        print(f"\n{title}: {f'{one.text} {where(one)}' if one else 'not established'}")
    print("\nPARTIES")
    for p in u.parties:
        roles = ", ".join(r.role + ("" if r.basis == "stated" else " (inferred)") for r in p.roles) or "role unknown"
        print(f"  {p.name or '(not named)'}{f' (also: {chr(44).join(p.other_names)})' if p.other_names else ''}: {roles} {where(p)}")
    print("\nFACTS")
    for f in u.facts:
        extra = (f" = {f.normalised}" if f.normalised else "") + ("" if f.basis == "stated" else f" ({f.basis}{': ' + f.note if f.note else ''}{', NOT COMPARED' if f.meaning == 'not_compared' else ''})")
        print(f"  {f.field}: {f.line if f.line and len(f.value) < 40 else f.value}{extra} {where(f)}")
    print("\nNOT FOUND (which does not mean that it does not exist)")
    for m in u.missing:
        print(f"  {m.field}: {m.explanation}")
    print("\nTOPICS")
    for t in u.topics:
        print(f"  {t.topic} [{t.source_block_ids[0]} to {t.source_block_ids[-1]}]")
    print(f"\nNAMES, DATES, AMOUNTS AND REFERENCES ({len(u.entities)})")
    for e in u.entities[:60]:
        print(f"  {e.entity_type}: {e.value}{f' = {e.normalised}' if e.normalised else ''}{f' ({chr(44).join(e.roles)})' if e.roles else ''} {where(e)}{f' ! {e.note}' if e.note else ''}")
    for title, items in (("EVENTS", u.events), ("SUMMARY", u.summary.sentences), ("UNCLEAR IN THE DOCUMENT", u.uncertainties)):
        print(f"\n{title}")
        for s in items:
            print(f"  {s.text}{' (NOT COMPARED)' if s.meaning == 'not_compared' else ''} {where(s)}")
    print("\nWARNINGS")
    for w in u.warnings:
        print(f"  {'!' if w.level == 'warning' else '-'} {w.message}")
    if u.withheld:
        print("\nWITHHELD BY THE CHECKS (not part of the result)")
        for w in u.withheld:
            print(f"  {w.kind}: {w.text[:120]} | {w.reason}")
    print("\nWords, numbers and names were checked by code. What the model put in its own words was compared with the document in a second "
          "reading by the same model: that finds most misreadings, not all.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Say what a legal document is about (sends its text to the model provider).")
    parser.add_argument("file", type=Path)
    parser.add_argument("--ocr", default="eng", help="languages for scanned pages (default eng), or 'off'")
    parser.add_argument("--max-parts", type=int, default=MAX_PARTS, help=f"parts of a long document to read (default {MAX_PARTS})")
    parser.add_argument("--json", type=Path, help="save the whole result here")
    parser.add_argument("--dry-run", action="store_true", help="show the size and stop; nothing is sent")
    args = parser.parse_args()
    try:
        document = extract_file(args.file, None if args.ocr == "off" else find_tesseract(args.ocr))
    except (DocumentRejected, OSError) as error:
        print(f"Not read: {error}")
        return 1
    parts = split_parts(document)
    reading = min(len(parts), args.max_parts)
    print(f"{len(parts)} part(s), about {sum(estimated_tokens(p.text) for p in parts):,} tokens of text; {reading} would be read, "
          f"in about {reading + 2} requests, and about half as many again to compare the model's own wording with the document.")
    if args.dry_run:
        return 0
    print(f"Sending the text to {get_settings().provider} ...")
    flow = DocumentUnderstandingFlow()
    try:
        understanding = flow.kickoff(inputs={"document": document, "max_parts": args.max_parts})
    except DocumentUnderstandingError as error:
        print(f"FAILED in {flow.state.failed_step}: {error}\n  {flow.state.failure.original_error}")
        return 1
    show(understanding)
    if args.json:
        args.json.write_text(understanding.model_dump_json(indent=1))
    return 0 if understanding.status != "not_analysed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
