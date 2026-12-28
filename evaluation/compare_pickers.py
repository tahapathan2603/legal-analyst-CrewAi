"""Phase 10.3: does choosing from the contents list beat the old lookup queue?

Both get the same saved Phase 8 plans and are scored against evaluation/cases/.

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
from src.schemas.discovery import PlanDiscovery
from src.schemas.research_plan import ResearchPlan
from src.tasks.legal_research import TEXT_BUDGET_CHARS, shown_results
from src.tasks.retrieval_queue import build_retrieval_queue
from src.tasks.section_picker import (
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
    discovery: PlanDiscovery | None = None


def load_saved_plans() -> dict[str, Item]:
    discoveries = json.loads((FIXTURES / "phase8_discoveries.json").read_text())
    # q09 should stop and ask for facts, so it has nothing to pick.
    return {c.id: load(c, discoveries) for c in load_cases().values() if c.fact_decision == "proceed"}


def load(case: Case, discoveries: dict) -> Item:
    plan = ResearchPlan.model_validate(json.loads((FIXTURES / "phase8" / f"{case.id}.json").read_text())["plan"])
    plan, resolved = resolve_plan_acts(plan, saved_registry())
    discovery = PlanDiscovery.model_validate(discoveries[str(int(case.id[1:]))])
    found = {}
    for r in discovery.replacements:
        found.setdefault(r.old_act, []).append(r)
    contents, record = load_contents(plan, resolved, ActStore(), lambda name: found.get(name, []))
    return Item(case, plan, contents, record, discovery)


def load_held_out() -> dict[str, Item]:
    """Cases written before the model was asked about them. They have questions but no saved
    analyst plan, so they test the picker, not the old queue."""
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


def compare(run: Path, items: dict[str, Item], cap: int = MAX_PICKED) -> str:
    rows = [f"## {run.name}, at most {cap} sections", "",
            "| Case | Needed | Old queue found | Picker found | Picker: shown to the analyst | Old useful | Picker useful | Tokens | Missed by the picker |",
            "|---|---|---|---|---|---|---|---|---|"]
    totals = [0] * 8
    for case_id, item in items.items():
        if not (run / f"{case_id}.json").exists():
            continue
        case, plan, saved = item.case, item.plan, json.loads((run / f"{case_id}.json").read_text())
        old = ([], 0, 0)  # a held-out case has no saved discovery, so there is no old queue to score
        if item.discovery is not None:
            old = section_scores(case, [(l.act_name, l.section) for l in build_retrieval_queue(plan, item.discovery).lookups])
        record = accept_picks(plan, item.contents, SectionPicks.model_validate(saved["picks"]), item.record)
        picked = picked_retrieval(plan, item.contents, record, cap)
        new = section_scores(case, [(r.act_name, r.section_number) for r in picked.results if r.source_type == "section"])
        shown = shown_results(plan, picked.results, TEXT_BUDGET_CHARS, None).values()
        seen = section_scores(case, [(s.result.act_name, s.result.section_number) for s in shown if s.text and s.result.source_type == "section"])
        core = [f"{a.act} s.{s}" for a in case.acts for s in a.core]
        tokens = saved["prompt_tokens"] + saved["completion_tokens"]
        totals = [t + v for t, v in zip(totals, (len(core), len(old[0]), len(new[0]), len(seen[0]), *old[1:], *new[1:]))]
        has_old = item.discovery is not None
        rows.append(f"| {case_id} | {len(core)} | {len(old[0]) if has_old else '-'} | {len(new[0])} | {len(seen[0])} | "
                    f"{_of(*old[1:]) if has_old else '-'} | {_of(*new[1:])} | {tokens} | "
                    + ("; ".join(c for c in core if c not in new[0]) or "-") + " |")
    n, old_found, new_found, seen_found, old_useful, old_all, new_useful, new_all = totals
    rows.append(f"| **All** | {n} | {f'**{old_found}**' if old_all else '-'} | **{new_found}** | {seen_found} | "
                f"{_of(old_useful, old_all) if old_all else '-'} | {_of(new_useful, new_all)} | | |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the section picker with the old lookup queue.")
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
