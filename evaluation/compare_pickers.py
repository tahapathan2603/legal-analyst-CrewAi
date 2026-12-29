"""How many of the needed sections does the section picker find?

It gets the saved Phase 8 plans and is scored against evaluation/cases/, next to the choice
code makes by shared words when the model cannot answer. The lookup queue it replaced
found 14 of 24 (evaluation_runs/phase10_picker/REPORT.md; removed in Phase 10.7).

    .venv/bin/python -m evaluation.compare_pickers --ask run2  # LIVE: one model request per case
    .venv/bin/python -m evaluation.compare_pickers             # score what is saved, offline

Replies are saved in evaluation_runs/phase10_picker/NAME/ and never overwritten; those
without a "provider" came from Groq. run1 and
the held-out runs ending in "titles" showed the model titles only.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import NamedTuple

from evaluation.score import Case, _of, load_cases, section_scores
from src.config.llm_errors import LLMCallBudget, LLMStopped
from src.config.settings import get_settings
from src.legislation.registry import saved_registry
from src.legislation.resolver import resolve_plan_acts
from src.legislation.store import ActStore
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import ActReplacement
from src.tasks.legal_research import TEXT_BUDGET_CHARS, shown_results
from src.tasks.section_picker import (
    MAX_ADDED,
    MAX_PICKED,
    ActContents,
    PickerRecord,
    SectionPicks,
    accept_picks,
    ask_picker,
    create_picker_llm,
    load_contents,
    picked_retrieval,
    picker_messages,
    picks_by_words,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
HELD_OUT = ROOT / "evaluation" / "held_out_cases.json"
RUNS = ROOT / "evaluation_runs" / "phase10_picker"
PACE_SECONDS = 25  # Groq's free tier: 8,000 tokens a minute


class Item(NamedTuple):
    case: Case
    plan: ResearchPlan
    contents: list[ActContents]
    record: PickerRecord


def load_saved_plans() -> dict[str, Item]:
    replaced = json.loads((FIXTURES / "phase8_replacements.json").read_text())  # as recorded on India Code
    # q09 should stop and ask for facts, so it has nothing to pick.
    return {c.id: load(c, replaced.get(c.id, [])) for c in load_cases().values() if c.fact_decision == "proceed"}


def load(case: Case, replacements: list[dict]) -> Item:
    plan = ResearchPlan.model_validate(json.loads((FIXTURES / "phase8" / f"{case.id}.json").read_text())["plan"])
    plan, resolved = resolve_plan_acts(plan, saved_registry())
    found = {}
    for r in map(ActReplacement.model_validate, replacements):
        found.setdefault(r.old_act, []).append(r)
    contents, record = load_contents(plan, resolved, ActStore(), lambda name: found.get(name, []))
    return Item(case, plan, contents, record)


def load_held_out() -> dict[str, Item]:
    """Cases written before the model was asked about them. They have questions but no saved
    analyst plan."""
    items = {}
    for raw in json.loads(HELD_OUT.read_text()):
        case = Case.model_validate({k: v for k, v in raw.items() if k != "questions"})
        plan = ResearchPlan.model_validate({
            "original_query": case.query, "jurisdiction": "India", "jurisdiction_basis": "inferred_from_query", "jurisdiction_reason": "",
            "areas_of_law": [], "facts_provided": [], "assumptions": [], "information_gaps": [], "key_concepts": [],
            "legal_issues": [{"issue_id": "I1", "issue": case.query, "why_it_matters": ""}],
            "provision_leads": [{"act": a.act, "section": None, "origin": "analyst_suggestion", "verification_status": "unverified",
                                 "confidence": "high", "reason": ""} for a in case.acts],
            "research_questions": [{"question_id": f"Q{n}", "question": q, "related_issue_ids": ["I1"], "priority": "high",
                                    "source_types": ["statute"]} for n, q in enumerate(raw["questions"], start=1)]})
        plan, resolved = resolve_plan_acts(plan, saved_registry())
        items[case.id] = Item(case, plan, *load_contents(plan, resolved, ActStore()))
    return items


def ask(run: Path, questions: dict[str, tuple[ResearchPlan, list[ActContents]]]) -> None:
    run.mkdir(parents=True, exist_ok=True)
    first = True
    for case_id, (plan, contents) in questions.items():
        path = run / f"{case_id}.json"
        if path.exists():
            continue
        if not first:
            time.sleep(PACE_SECONDS)
        first = False
        llm, calls, started = create_picker_llm(), LLMCallBudget(), time.monotonic()
        try:
            picks = ask_picker(llm, plan, contents, calls).model_dump()
        except LLMStopped as stopped:
            print(case_id, "failed:", stopped.failure.kind, [c.outcome for c in calls.calls], flush=True)
            if stopped.failure.kind == "quota_exhausted":
                break  # every further case would fail the same way
            continue
        usage = llm.get_token_usage_summary()
        path.write_text(json.dumps({
            "picks": picks, "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
            "seconds": round(time.monotonic() - started, 1), "requests": len(calls.calls),
            "provider": get_settings().provider, "outcomes": [c.outcome for c in calls.calls]}, indent=1) + "\n")
        print(case_id, "asked", usage.prompt_tokens, usage.completion_tokens, flush=True)


def score(item: Item, picks: SectionPicks, cap: int = MAX_PICKED, by: str = "model") -> tuple[list[str], list[str], int, int]:
    """(needed sections read, needed sections shown to the analyst, useful sections read, sections read)"""
    record = accept_picks(item.plan, item.contents, picks, item.record).model_copy(update={"chosen_by": by})
    results = picked_retrieval(item.plan, item.contents, record, cap).results
    found, useful, read = section_scores(item.case, [(r.act_name, r.section_number) for r in results if r.source_type == "section"])
    shown = [s.result for s in shown_results(item.plan, results, TEXT_BUDGET_CHARS).values() if s.text]
    seen = section_scores(item.case, [(r.act_name, r.section_number) for r in shown if r.source_type == "section"])[0]
    return found, seen, useful, read


def compare(run: Path, items: dict[str, Item], cap: int = MAX_PICKED) -> str:
    rows = [f"## {run.name}, at most {cap} sections, and up to {MAX_ADDED} added by words", "",
            "| Case | Needed | Model found | Shown to the analyst | Model useful | Words found | Words useful | Tokens | Missed by the model |",
            "|---|---|---|---|---|---|---|---|---|"]
    totals = [0] * 8
    for case_id, item in items.items():
        if not (run / f"{case_id}.json").exists():
            continue
        saved = json.loads((run / f"{case_id}.json").read_text())
        found, seen, useful, read = score(item, SectionPicks.model_validate(saved["picks"]), cap)
        by_words, _, words_useful, words_read = score(item, picks_by_words(item.plan, item.contents), cap, "words")
        core = [f"{a.act} s.{s}" for a in item.case.acts for s in a.core]
        tokens = saved["prompt_tokens"] + saved["completion_tokens"]
        row = (len(core), len(found), len(seen), useful, read, len(by_words), words_useful, words_read)
        totals = [t + v for t, v in zip(totals, row)]
        rows.append(f"| {case_id} | {row[0]} | {row[1]} | {row[2]} | {_of(useful, read)} | {row[5]} | {_of(words_useful, words_read)} | "
                    f"{tokens} | " + ("; ".join(c for c in core if c not in found) or "-") + " |")
    n, found, seen, useful, read, by_words, words_useful, words_read = totals
    rows.append(f"| **All** | {n} | **{found}** | {seen} | {_of(useful, read)} | **{by_words}** | {_of(words_useful, words_read)} | | |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the section picker's saved choices.")
    parser.add_argument("--ask", metavar="NAME", help="LIVE: ask the model and save the replies under this name")
    parser.add_argument("--held-out", action="store_true", help="the cases of held_out_cases.json instead")
    parser.add_argument("--no-hints", action="store_true", help="titles only (with --ask or --sizes)")
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--cap", type=int, default=MAX_PICKED, help="most sections to read")
    parser.add_argument("--sizes", action="store_true", help="print the prompt sizes and stop")
    args = parser.parse_args()
    items = {k: v for k, v in (load_held_out() if args.held_out else load_saved_plans()).items()
             if not args.only or k in args.only.split(",")}
    if args.ask or args.sizes:
        for item in items.values():
            if args.no_hints:
                for act in item.contents:
                    act.hints.clear()
    if args.sizes:
        for case_id, item in items.items():
            print(case_id, sum(len(m["content"]) for m in picker_messages(item.plan, item.contents)), "chars", item.record.offered, item.record.unread_acts)
        return
    if args.ask:
        os.environ.setdefault("LLM_CACHE", "off")  # a live test must not be a replay
        ask(RUNS / args.ask, {k: (v.plan, v.contents) for k, v in items.items()})
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir() and any((p / f"{k}.json").exists() for k in items)):
        print(compare(run, items, args.cap))


if __name__ == "__main__":
    main()
