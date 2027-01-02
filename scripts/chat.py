"""Ask questions about a contract.

    .venv/bin/python -m scripts.chat add agreement.pdf --analysis analysis.json     # once. The analysis comes from scripts.analyse_contract
    .venv/bin/python -m scripts.chat ask --as Employee                              # LIVE; the newest contract, until you enter nothing
    .venv/bin/python -m scripts.chat ask --question "What is the notice period?"    # LIVE; one question
    .venv/bin/python -m scripts.chat list
    .venv/bin/python -m scripts.chat remove DOCUMENT                                # with its vectors, its law and its conversations
Questions and the clauses that fit them go to the model provider (.env). Everything else stays in data/assistant on this
computer. A question about the contract costs about 10,000 tokens, a new question about the law about 30,000.
Exit code: 0 done, 1 not found, not read or not possible.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")  # uploaded documents are private
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from scripts.find_provisions import quiet  # noqa: E402
from src.analysis.engine import analyse_contract  # noqa: E402
from src.conversation.assistant import Assistant  # noqa: E402
from src.conversation.library import NotFound  # noqa: E402
from src.conversation.vectors import SearchUnavailable  # noqa: E402
from src.ingestion.files import DocumentRejected  # noqa: E402
from src.ingestion.ocr import find_tesseract  # noqa: E402
from src.ingestion.pipeline import extract_file  # noqa: E402
from src.provisions.engine import identify_provisions  # noqa: E402
from src.schemas.contract_analysis import ContractAnalysis  # noqa: E402
from src.schemas.conversation import Answer  # noqa: E402
from src.schemas.legal_interpretation import LegalInterpretationReport  # noqa: E402
from src.schemas.understanding import DocumentUnderstanding  # noqa: E402


def show(a: Answer) -> None:
    label = {e.evidence_id: e.label for e in a.evidence}
    if a.understood_as != a.question and a.status != "ask_back":
        print(f"\n(Understood as: {a.understood_as})")
    print()
    for s in a.sentences:
        print(f"  {s.text}  [{'; '.join(dict.fromkeys(label[i] for i in s.evidence_ids))}]{'' if s.compared else ' *'}")
    notes = [f"  {'' if a.status in ('ask_back', 'not_in_contract', 'no_answer') else '! '}{note}" for note in a.notes]
    if a.status == "clauses_only":  # first why there is no answer, then what to read instead
        print("\n".join(notes) + "\n")
        for e in a.evidence:
            print(f"  {e.label}\n    {' '.join(e.text.split())}")
            if e.plain:
                print(f"    In plain words: {e.plain}")
    else:
        print("\n".join(notes))
    if quotes := list(dict.fromkeys((q.label, q.text, q.url) for e in a.evidence for q in e.quotes)):
        print("\n  The law, word for word")
        for name, text, url in quotes:
            text = " ".join(text.split())
            print(f"    {name}: \"{text[:400]}{' [...]' if len(text) > 400 else ''}\"\n      {url or ''}")
    if any(not s.compared for s in a.sentences):
        print("\n  * Not compared with its source a second time, so it is more likely to be wrong.")


def add(assistant: Assistant, args) -> int:
    document = extract_file(args.file, None if args.ocr == "off" else find_tesseract(args.ocr))
    understanding = DocumentUnderstanding.model_validate_json(args.understanding.read_text()) if args.understanding else None
    collection = identify_provisions(document, understanding)
    if args.analysis:
        analysis = ContractAnalysis.model_validate_json(args.analysis.read_text())
    else:
        print(f"Analysing {len(collection.provisions)} clauses first (LIVE). Answers that are saved already cost nothing.")
        out = sys.stdout
        with quiet():
            analysis = analyse_contract(document, collection, understanding, progress=lambda line: print(f"  {line}", file=out, flush=True))
    report = LegalInterpretationReport.model_validate_json(args.report.read_text()) if args.report else None
    document_id = assistant.add(collection, analysis, understanding, report, args.replaces)
    print(f"Added {collection.file_name} as {document_id}: {len(collection.provisions)} clauses, {len(analysis.provisions)} with an explanation.")
    if analysis.parties or any(f.party for f in analysis.findings):
        print(f"Its parties: {', '.join(analysis.parties or dict.fromkeys(f.party for f in analysis.findings if f.party))}. Say which one you are with: ask --as ...")
    return 0


def ask(assistant: Assistant, args) -> int:
    if args.conversation:
        conversation = assistant.library.conversation(assistant.owner, args.conversation)
    else:
        documents = assistant.library.documents(assistant.owner)
        if not documents:
            print("No contract yet. Add one first: python -m scripts.chat add FILE")
            return 1
        conversation = assistant.start(args.document or documents[-1][0], args.speaker)
    name = assistant.library.document(assistant.owner, conversation.document_id).collection.file_name
    print(f"About {name}. Conversation {conversation.conversation_id} (continue it later with --conversation). Enter nothing to stop.")
    while question := (args.question or input("\nYou: ")).strip():
        with quiet():
            answer = assistant.ask(conversation.conversation_id, question)
        show(answer)
        if args.question:
            break
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about a contract (sends them, and the clauses that fit, to the model provider).")
    parts = parser.add_subparsers(dest="what", required=True)
    p = parts.add_parser("add", help="add a contract, or its newest analysis")
    p.add_argument("file", type=Path)
    p.add_argument("--analysis", type=Path, help="saved result of scripts.analyse_contract --json. Without it the contract is analysed now (LIVE)")
    p.add_argument("--understanding", type=Path, help="saved result of scripts.understand_document")
    p.add_argument("--report", type=Path, help="saved result of scripts.interpret_contract --json: its law is not researched again")
    p.add_argument("--replaces", help="id of an older version of this contract, which is removed")
    p.add_argument("--ocr", default="eng", help="languages for scanned pages (default eng), or 'off'")
    p = parts.add_parser("ask", help="ask questions (LIVE)")
    p.add_argument("document", nargs="?", help="its id; the newest contract if left out")
    p.add_argument("--as", dest="speaker", help="which party you are, in the contract's word, such as Employee or Lessor")
    p.add_argument("--conversation", help="continue this one")
    p.add_argument("--question", help="ask only this")
    parts.add_parser("list", help="contracts and conversations")
    p = parts.add_parser("remove", help="delete a contract with everything that belongs to it")
    p.add_argument("document")
    args = parser.parse_args()
    out = sys.stdout
    assistant = Assistant(progress=lambda line: print(f"  {line}", file=out, flush=True))
    try:
        if args.what == "add":
            return add(assistant, args)
        if args.what == "ask":
            return ask(assistant, args)
        if args.what == "remove":
            assistant.remove(args.document)
            print("Removed, with its vectors, its law and its conversations.")
        else:
            for document_id, name in assistant.library.documents(assistant.owner):
                print(f"{document_id}  {name}")
                for conversation_id, questions in assistant.library.conversations(assistant.owner, document_id):
                    print(f"    conversation {conversation_id}: {questions} question(s)")
        return 0
    except (NotFound, SearchUnavailable, DocumentRejected, OSError, ValueError) as error:
        print(f"Not possible: {str(error)[:300]}")
        return 1
    except (EOFError, KeyboardInterrupt):
        print()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
