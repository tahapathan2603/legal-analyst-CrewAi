"""Phase 10.5: the warnings on every finding saved from a live run, then and now. Offline.

    .venv/bin/python -m evaluation.check_conditions            # counts
    .venv/bin/python -m evaluation.check_conditions --show q05 # the findings of matching runs
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from src.guardrails.conditions import condition_clauses, mentions
from src.guardrails.findings_review import reasoning_notes

ROOT = Path(__file__).resolve().parents[1]


def saved_findings():
    """(run, question, finding, all findings of the question) of every saved report."""
    for path in sorted((ROOT / "evaluation_runs").rglob("state.json")):
        report = json.loads(path.read_text()).get("findings")
        for q in (report or {}).get("question_results", []):
            for f in q["findings"]:
                yield str(path.parent.relative_to(ROOT / "evaluation_runs")), q["question_id"], f, q["findings"]


def said(f: dict) -> str:
    return " ".join([f["statement"], *f.get("conditions", [])])


def notes_now(f: dict, question: list[dict] = ()):
    passages = [(f["section"], f["supporting_excerpt"])] + [(p["section"], p["text"]) for p in f.get("further_passages", [])]
    # Whether the whole section was shown is not needed here: those checks did not change.
    lookups = {s: SimpleNamespace(result=SimpleNamespace(requested_section=s), text_complete=True, omitted=(), passages=())
               for s, _ in passages}
    return reasoning_notes(f["statement"], [(lookups[s], SimpleNamespace(text=t, evidence_id="", part="")) for s, t in passages],
                           f.get("conditions", []),
                           [said(o) for o in question if o is not f and {o["supporting_excerpt"], *(p["text"] for p in o.get("further_passages", []))}
                            & {t for _, t in passages}])


def coverage(rows) -> str:
    """Per run: the conditions in the cited passages, each counted once per question, and how
    many of them a finding of that question mentions. A reader sees those findings together."""
    out = ["| Run | Findings | Conditions in the cited text | Mentioned |", "|---|---|---|---|"]
    for run in dict.fromkeys(r[0] for r in rows):
        mentioned: dict[tuple[str, str], bool] = {}
        mine = [r for r in rows if r[0] == run]
        for _, qid, f, _ in mine:
            text = "\n".join([f["supporting_excerpt"], *(p["text"] for p in f.get("further_passages", []))])
            for c in condition_clauses(text):
                mentioned[qid, c] = mentioned.get((qid, c), False) or mentions(said(f), c, text)
        out.append(f"| {run} | {len(mine)} | {len(mentioned)} | {sum(mentioned.values())} |")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--show", help="print the findings of runs whose folder has this in its name")
    args = parser.parse_args()
    rows = [(run, qid, f, notes_now(f, near)) for run, qid, f, near in saved_findings()]
    before = Counter(n["code"] for _, _, f, _ in rows for n in f.get("notes", []))
    now = Counter(n.code for *_, notes in rows for n in notes)
    print(f"{len(rows)} findings in {len({r[0] for r in rows})} runs\n\n| Warning | Saved | Now |\n|---|---|---|")
    for code in sorted({*before, *now}):
        print(f"| {code} | {before[code]} | {now[code]} |")
    print("\n" + coverage(rows))
    for run, qid, f, notes in rows:
        if args.show and args.show in run:
            print(f"\n{run} {qid} s. {f['section']}: {f['statement']}")
            print("\n".join(f"  ! {n.code}: {n.message}" for n in notes) or "  (no warning)")


if __name__ == "__main__":
    main()
