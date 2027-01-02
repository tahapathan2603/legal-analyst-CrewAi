"""What Indian law says about the clauses of a contract.

    .venv/bin/python -m scripts.analyse_contract agreement.pdf --json analysis.json     # Phase 4, first
    .venv/bin/python -m scripts.interpret_contract analysis.json --dry-run              # what it would cost; sends nothing
    .venv/bin/python -m scripts.interpret_contract analysis.json                        # LIVE
    .venv/bin/python -m scripts.interpret_contract analysis.json --clause 9.2           # only this clause, whether or not it looks remarkable
Clauses and questions go to the model provider (.env). The law comes from India Code.
--understanding takes the result of scripts.understand_document: place and date can decide which law applies.
Exit code: 0 at least one clause was interpreted, or none needs it; 1 otherwise.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # uploaded documents are private
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from scripts.find_provisions import quiet  # noqa: E402
from src.config.settings import get_settings  # noqa: E402
from src.flows.legal_interpretation_flow import MAX_ISSUES, interpret_contract  # noqa: E402
from src.interpretation.issues import issue_batches  # noqa: E402
from src.schemas.contract_analysis import ContractAnalysis  # noqa: E402
from src.schemas.legal_interpretation import LegalFinding, LegalInterpretationReport  # noqa: E402
from src.schemas.understanding import DocumentUnderstanding  # noqa: E402

STATUS = {"interpreted": "", "no_law_found": "NO LAW FOUND", "research_failed": "NOT RESEARCHED", "not_interpreted": "NOT INTERPRETED"}


def show_finding(f: LegalFinding) -> None:
    print(f"\n\n{f.finding_id}. {f.issue.issue.upper()}  (clause {', '.join(f.issue.numbers)})")
    print(f"  The contract: {f.explanation[:600]}")
    print(f"  The question: {f.issue.question}")
    if f.status != "interpreted":
        print(f"  {STATUS[f.status]}")
    for title, points in (("What the law says", f.legal_position), ("What that means for this clause", f.analysis), ("What may follow", f.implications)):
        if points:
            print(f"\n  {title}")
            for p in points:
                print(f"    - {p.text}  [{', '.join(p.source_ids)}]{'  *' if p.meaning == 'not_compared' else ''}")
    if f.applicability:
        print(f"\n  Does this law apply? {f.applicability}")
    if f.missing_facts:
        print("\n  Facts that could change this")
        for m in f.missing_facts:
            print(f"    - {m.fact} ({m.why})")
    if used := {i for p in (*f.legal_position, *f.analysis, *f.implications) for i in p.source_ids}:
        print("\n  The law, word for word")
        for s in f.sources:
            if s.source_id in used:
                text = " ".join(s.text.split())
                print(f"    [{s.source_id}] {s.label}: \"{text[:400]}{' [...]' if len(text) > 400 else ''}\"\n         {s.url or ''}")
    if f.limitations:
        print("\n  Be careful")
        for limit in f.limitations[:6]:
            print(f"    - {limit}")
        if len(f.limitations) > 6:
            print(f"    - and {len(f.limitations) - 6} more in the --json file")


def show(r: LegalInterpretationReport) -> None:
    done = sum(f.status == "interpreted" for f in r.findings)
    print(f"{r.file_name}: {r.document_type or 'type not known'} | {r.status.replace('_', ' ')} | {len(r.issues)} questions of law, {done} answered")
    for f in r.findings:
        show_finding(f)
    if r.not_examined:
        print("\n\nFOUND, NOT RESEARCHED")
        for i in r.issues:
            if why := r.not_examined.get(i.issue_id):
                print(f"  - {i.issue} (clause {', '.join(i.numbers)}): {why}")
    if withheld := sum(len(f.withheld) for f in r.findings):
        print(f"\n{withheld} sentence(s) were refused by the checks (in the --json file, with the reason).")
    if any(p.meaning == "not_compared" for f in r.findings for p in f.legal_position):
        print("\n* Not compared with its passage a second time, so it is more likely to be wrong.")
    print("\n\nWHAT THIS DOES NOT COVER")
    for limit in r.limitations:
        print(f"  - {limit}")


def main() -> int:
    parser = argparse.ArgumentParser(description="What Indian law says about the clauses of a contract (sends clauses to the model provider).")
    parser.add_argument("analysis", type=Path, help="saved result of scripts.analyse_contract --json")
    parser.add_argument("--understanding", type=Path, help="saved result of scripts.understand_document for the same file")
    parser.add_argument("--clause", action="append", default=[], help="a clause number or id, as in the analysis; can be repeated")
    parser.add_argument("--max-issues", type=int, default=MAX_ISSUES, help=f"questions to research in one run (default {MAX_ISSUES})")
    parser.add_argument("--json", type=Path, help="save the whole result here")
    parser.add_argument("--dry-run", action="store_true", help="show the size and stop; nothing is sent")
    args = parser.parse_args()
    try:
        analysis = ContractAnalysis.model_validate_json(args.analysis.read_text())
        understanding = DocumentUnderstanding.model_validate_json(args.understanding.read_text()) if args.understanding else None
    except (OSError, ValueError) as error:
        print(f"Not read: {str(error)[:300]}")
        return 1
    wanted = [next((p.provision_ids[0] for p in analysis.provisions if c in (p.number, *p.provision_ids)), None) for c in args.clause]
    if None in wanted:
        print(f"No such clause in the analysis: {args.clause[wanted.index(None)]}. It has: {', '.join(p.number or p.provision_ids[0] for p in analysis.provisions)}")
        return 1
    if not analysis.provisions:
        print("The analysis has no clauses. Run scripts.analyse_contract again until it has.")
        return 1
    most = len(wanted) or args.max_issues
    print(f"{len(analysis.provisions)} clauses. {1 if wanted else len(issue_batches(analysis.provisions))} request(s) to find the questions of law, "
          f"then about 4 requests and 20,000 tokens for each of at most {most} questions.")
    if args.dry_run:
        return 0
    print(f"Sending clauses to {get_settings().provider} ...")
    out = sys.stdout
    with quiet():
        report = interpret_contract(analysis, understanding, wanted, max(most, 1), progress=lambda line: print(f"  {line}", file=out, flush=True))
    print()
    show(report)
    if args.json:
        args.json.write_text(report.model_dump_json(indent=1))
    return 0 if report.status == "nothing_to_examine" or any(f.status == "interpreted" for f in report.findings) else 1


if __name__ == "__main__":
    raise SystemExit(main())
