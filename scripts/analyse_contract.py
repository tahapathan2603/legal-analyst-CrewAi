"""Explain a contract: summary, rights and obligations, money, deadlines, clause by clause.

    .venv/bin/python -m scripts.analyse_contract agreement.pdf --dry-run        # what it would cost; sends nothing
    .venv/bin/python -m scripts.analyse_contract agreement.pdf                  # LIVE; shows the summary
    .venv/bin/python -m scripts.analyse_contract agreement.pdf --full           # everything; costs nothing after the first run
    .venv/bin/python -m scripts.analyse_contract agreement.pdf --understanding u.json --json out.json
The text of the clauses goes to the model provider (.env). --understanding takes the result of
scripts.understand_document: it adds the purpose and the parties, and it is needed if the title does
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
from src.schemas.contract_analysis import ContractAnalysis, ContractFinding  # noqa: E402
from src.schemas.understanding import DocumentUnderstanding  # noqa: E402

KINDS = (("duty", "MUST"), ("right", "MAY"), ("prohibition", "MUST NOT"))


def where(f: ContractFinding) -> str:
    mark = ("  *" if f.meaning == "not_compared" else "") + ("  ?" if f.check else "")
    return f"(clause {f.number or f.provision_id}{f', page {f.page_numbers[0]}' if f.page_numbers else ''}){mark}"


def show_summary(a: ContractAnalysis) -> None:
    shown: set[str] = set()
    print("\nSUMMARY")
    for section in a.summary.sections if a.summary else []:
        print(f"\n  {section.title}")
        for line in [*section.lines, *([section.not_specified] if section.not_specified else [])]:
            print(f"    {line}")
        findings = [a.get(i) for i in section.finding_ids]
        for f in findings:
            if f.finding_id not in shown:
                print(f"    - {f.sentence}  {where(f)}")
        if again := [f.number or f.provision_id for f in findings if f.finding_id in shown]:
            print(f"    See also above: clause {', '.join(dict.fromkeys(again))}")
        shown.update(section.finding_ids)
    if a.summary and a.summary.note:
        print(f"\n  ({a.summary.note})")


def show_all(a: ContractAnalysis) -> None:
    print("\n\nRIGHTS AND OBLIGATIONS")
    for party in dict.fromkeys(f.party for f in a.findings if f.kind != "statement"):
        name = a.parties.get(party or "")
        print(f"\n  {(party or 'The clause does not say who').upper()}{f' ({name})' if name else ''}")
        for kind, title in KINDS:
            if findings := a.of(party, kind):
                print(f"    {title}")
                for f in findings:
                    print(f"      - {f.sentence}  {where(f)}")
        if owed := [x for x in a.rights if x.party == party and x.basis == "owed"] if party else []:
            print(f"    IS OWED what others must do under clause {', '.join(dict.fromkeys(a.get(x.finding_id).number or x.source_provision_id for x in owed))}")
    print("\n\nMONEY")
    for m in a.financial_commitments:
        who = " -> ".join(p or "?" for p in (m.responsible_party, m.benefiting_party)) if m.status == "must_be_paid" else m.status.replace("_", " ")
        print(f"  - {m.calculated or m.text}{f', {m.frequency}' if m.frequency else ''} | {who} | {m.description}  {where(a.get(m.finding_id))}")
    print("\n\nDEADLINES AND DATES")
    for d in a.deadlines:
        print(f"  - {d.text}{f', counted from: {d.trigger}' if d.trigger else ''} | {d.responsible_party or 'nobody named'} | {d.description}  {where(a.get(d.finding_id))}")
    print("\n\nCLAUSE BY CLAUSE")
    for p in a.provisions:
        print(f"\n  {p.number or p.provision_ids[0]} {p.heading or ''}\n    {p.explanation}")
        for t in p.terms:
            print(f"    \"{t.term}\" usually means: {t.meaning}")
        if p.ambiguity:
            print(f"    Not clear: {p.ambiguity}")


def show(a: ContractAnalysis, full: bool) -> None:
    counts = (f"{len(a.obligations)} obligations, {sum(x.basis == 'stated' for x in a.rights)} rights, {len(a.financial_commitments)} amounts, {len(a.deadlines)} time limits")
    print(f"{a.file_name}: {a.document_type or 'type not known'} | {a.status.replace('_', ' ')} | {counts}")
    for limit in a.limitations:
        print(f"  ! {limit}")
    if a.findings:
        show_summary(a)
    if a.findings and full:
        show_all(a)
    if any(f.meaning == "not_compared" for f in a.findings):
        print("\n* NOT COMPARED with its clause yet, so it is more likely to be wrong. Run the same command again later: answered requests are saved and cost nothing.")
    marked = [f for f in a.findings if f.check]
    if marked and full:
        print("\n? LOOK AT THE CLAUSE FIRST")
        for why in dict.fromkeys(why for f in marked for why in f.check):
            print(f"  clause {', '.join(dict.fromkeys(f.number or f.provision_id for f in marked if why in f.check))}: {why}")
    elif marked:
        print(f"\n? LOOK AT THE CLAUSE FIRST: {len(marked)} findings have a doubt (clause {', '.join(dict.fromkeys(f.number or f.provision_id for f in marked))}). --full says why.")
    own = {i: why for i, why in a.not_analysed.items() if not why.startswith("It belongs to another")}
    if own:
        print(f"\nREAD THESE YOURSELF ({len(own)} clauses without a result)")
        for why in dict.fromkeys(own.values()):
            print(f"  {', '.join(i for i, w in own.items() if w == why)}: {why}")
    if a.withheld:
        print(f"\n{len(a.withheld)} sentence(s) were refused by the checks (in the --json file, with the reason).")
    if a.findings and not full:
        print("\nThis is the summary. --full adds every right, obligation, amount and deadline, clause by clause. Running it again costs nothing.")
    print("\nThis says what the contract says, not whether it is valid or fair. A model wrote the sentences and a second reading compared them with the clauses. "
          "That finds most mistakes, not all, and something can be missing. Read the clause before you rely on it.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summary, rights, obligations, money and deadlines of a contract (sends its clauses to the model provider).")
    parser.add_argument("file", type=Path)
    parser.add_argument("--understanding", type=Path, help="saved result of scripts.understand_document for this file")
    parser.add_argument("--ocr", default="eng", help="languages for scanned pages (default eng), or 'off'")
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS, help=f"at most this many requests (default {MAX_REQUESTS})")
    parser.add_argument("--json", type=Path, help="save the whole result here")
    parser.add_argument("--full", action="store_true", help="show everything, not only the summary")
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
    show(result, args.full)
    if args.json:
        args.json.write_text(result.model_dump_json(indent=1))
    return 0 if result.findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
