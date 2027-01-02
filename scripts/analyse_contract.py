"""Say what each side of a contract must do, may do and must not do, clause by clause.

    .venv/bin/python -m scripts.analyse_contract agreement.pdf --dry-run        # what it would cost; sends nothing
    .venv/bin/python -m scripts.analyse_contract agreement.pdf                  # LIVE
    .venv/bin/python -m scripts.analyse_contract agreement.pdf --understanding u.json --json out.json
The text of the clauses goes to the model provider (.env). --understanding takes the result of
scripts.understand_document: it adds the names of the parties, and it is needed if the title does
not show what the document is.
Exit code: 0 analysed (fully or in part), 1 not a contract, nothing found, or not read.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # uploaded documents are private
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from scripts.find_provisions import quiet  # noqa: E402
from src.analysis.engine import MAX_REQUESTS, analyse_contract, expected_requests  # noqa: E402
from src.config.settings import get_settings  # noqa: E402
from src.ingestion.files import DocumentRejected  # noqa: E402
from src.ingestion.ocr import find_tesseract  # noqa: E402
from src.ingestion.pipeline import extract_file  # noqa: E402
from src.provisions.engine import identify_provisions  # noqa: E402
from src.schemas.contract_analysis import ContractAnalysis  # noqa: E402
from src.schemas.understanding import DocumentUnderstanding  # noqa: E402

KINDS = (("duty", "MUST"), ("right", "MAY"), ("prohibition", "MUST NOT"))


def show(a: ContractAnalysis) -> None:
    print(f"{a.file_name}: {a.document_type or 'type not known'} | {a.status.replace('_', ' ')} | {len(a.terms)} duties, rights and prohibitions")
    for limit in a.limitations:
        print(f"  ! {limit}")
    for party in dict.fromkeys(t.party for t in a.terms):
        name = a.parties.get(party or "")
        print(f"\n{(party or 'The clause does not say who').upper()}{f' ({name})' if name else ''}")
        for kind, title in KINDS:
            if terms := a.of(party, kind):
                print(f"  {title}")
                for t in terms:
                    mark = ("  *" if t.meaning == "not_compared" else "") + ("  ?" if t.check else "")
                    print(f"    - {t.sentence}  (clause {t.number or t.provision_id}{f', page {t.page_numbers[0]}' if t.page_numbers else ''}){mark}")
    if any(t.meaning == "not_compared" for t in a.terms):
        print("\n* NOT COMPARED with its clause yet, so it is more likely to be wrong. Run the same command again later: answered requests are saved and cost nothing.")
    if marked := [t for t in a.terms if t.check]:
        print("\n? LOOK AT THE CLAUSE FIRST")
        for why in dict.fromkeys(why for t in marked for why in t.check):
            print(f"  clause {', '.join(dict.fromkeys(t.number or t.provision_id for t in marked if why in t.check))}: {why}")
    own = {i: why for i, why in a.not_analysed.items() if not why.startswith("It belongs to another")}
    if own:
        print(f"\nREAD THESE YOURSELF ({len(own)} clauses without a result)")
        for why in dict.fromkeys(own.values()):
            print(f"  {', '.join(i for i, w in own.items() if w == why)}: {why}")
    if a.withheld:
        print(f"\n{len(a.withheld)} sentence(s) were refused by the checks (in the --json file, with the reason).")
    print("\nThis says what the contract says, not whether it is valid or fair. Every sentence was written by a model and compared with its clause by a second "
          "reading. That finds most mistakes, not all, and a duty can be missing. Read the clause before you rely on it.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Duties, rights and prohibitions in a contract (sends its clauses to the model provider).")
    parser.add_argument("file", type=Path)
    parser.add_argument("--understanding", type=Path, help="saved result of scripts.understand_document for this file")
    parser.add_argument("--ocr", default="eng", help="languages for scanned pages (default eng), or 'off'")
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS, help=f"at most this many requests (default {MAX_REQUESTS})")
    parser.add_argument("--json", type=Path, help="save the whole result here")
    parser.add_argument("--dry-run", action="store_true", help="show the size and stop; nothing is sent")
    args = parser.parse_args()
    try:
        document = extract_file(args.file, None if args.ocr == "off" else find_tesseract(args.ocr))
        understanding = DocumentUnderstanding.model_validate_json(args.understanding.read_text()) if args.understanding else None
        collection = identify_provisions(document, understanding)
    except (DocumentRejected, OSError, ValueError) as error:
        print(f"Not read: {error}")
        return 1
    print(f"{len(collection.provisions)} clauses found. About {expected_requests(collection)} requests, about one a minute.")
    if args.dry_run:
        return 0
    print(f"Sending the clauses to {get_settings().provider} ...")
    out = sys.stdout
    with quiet():
        result = analyse_contract(document, collection, understanding, max_requests=args.max_requests, progress=lambda line: print(f"  {line}", file=out, flush=True))
    print()
    show(result)
    if args.json:
        args.json.write_text(result.model_dump_json(indent=1))
    return 0 if result.terms else 1


if __name__ == "__main__":
    raise SystemExit(main())
