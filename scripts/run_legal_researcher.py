"""LIVE demo of the research steps without the Flow (Groq + India Code).

Query Analyst (LLM) -> ResearchPlan -> India Code discovery (code) -> statute
retrieval queue (code) -> Legal Researcher findings (LLM, no tools). The same
functions the Flow runs (scripts/run_legal_research_flow.py is the usual entry
point); this script is for working from a saved plan or watching each step.

Run from the project root:
    .venv/bin/python -m scripts.run_legal_researcher                       # default query
    .venv/bin/python -m scripts.run_legal_researcher "your legal question"
    .venv/bin/python -m scripts.run_legal_researcher --plan plan.json      # skip the analyst
Options: --facts TEXT, --proceed-anyway, --save-plan FILE, --save-findings FILE,
         --no-discovery, --fresh (do not use saved answers), --verbose
Exit code: 0 findings, 1 failed, 2 more facts needed.
Offline tests: tests/test_legal_researcher.py, tests/test_retrieval_queue.py.
"""

import argparse
import os
from pathlib import Path

from src.agents.legal_researcher import create_legal_researcher
from src.agents.query_analyst import create_query_analyst
from src.config.llm_errors import LLMCallBudget, LLMStopped, redact
from src.legislation.registry import saved_registry
from src.legislation.resolver import resolve_plan_acts
from src.legislation.store import ActStore
from src.schemas.discovery import PlanDiscovery
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.schemas.statute import cite
from src.tasks.fact_check import clarification, decide_facts, fact_limitations, with_added_facts
from src.tasks.legal_research import FindingsRejectedError, run_legal_research
from src.tasks.provision_discovery import discover_for_plan
from src.tasks.query_analysis import create_query_analysis_task
from src.tasks.retrieval_queue import retrieve_for_plan
from src.tasks.section_check import check_suggested_sections
from src.tools.india_code_index import IndiaCodeIndex
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

DEFAULT_QUERY = (
    "I paid a builder in Pune an advance of Rs 10 lakh for a flat in 2021. "
    "Possession was promised by December 2023 but the project is still "
    "incomplete. Can I get my money back with interest?"
)


def make_plan(query: str, verbose: bool, calls: LLMCallBudget) -> ResearchPlan:
    analyst = create_query_analyst(verbose=verbose)
    task = create_query_analysis_task(analyst)
    task.interpolate_inputs_and_add_conversation_history({"query": query})
    return calls.run("analyse_query", task.execute_sync).pydantic


def show_plan(plan: ResearchPlan) -> None:
    print(f"  {len(plan.legal_issues)} issues, {len(plan.research_questions)} questions | facts: {decide_facts(plan).reason}")
    for lead in plan.provision_leads:
        print(f"    lead: {lead.reference} [UNVERIFIED, {lead.origin}, confidence {lead.confidence}]")


def show_questions(questions: list[str]) -> None:
    print("\n  MORE FACTS NEEDED: there is too little to tell which law to research. Nothing was looked up.")
    for question in questions:
        print(f"    ? {question}")
    print('  Run again with --facts "your answers", or with --proceed-anyway.')


def show_notes(notes: list, indent: str) -> None:
    for note in notes:
        print(f"{indent}{note.outcome} ({note.layer}): {note.message}")


def show_findings(f: ResearchFindings) -> None:
    print("\n  PROVISIONS LOOKED UP")
    for p in f.provisions:
        print(f"    - {cite(p.act_name, p.section)}: {p.retrieval_status} ({p.verification_status})")
        if p.section_title:
            print(f"        title : {p.section_title}")
        if p.source_url:
            print(f"        source: {p.source_url}")
        print(f"        origin: {p.origin} - {p.provenance}")
        if p.coverage:
            shown = ", ".join(p.shown_units) if p.coverage == "partial" else ""
            print(f"        shown : {p.coverage}" + (f" | shown: {shown}" if shown else "")
                  + (f" | NOT shown: {', '.join(p.omitted_units)}" if p.omitted_units else ""))
        for footnote in p.footnotes:
            print(f"        footnote: {footnote}")
        print(f"        note  : {p.note}")
    print("\n  RESEARCH QUESTIONS")
    for q in f.question_results:
        print(f"    {q.question_id} [{q.status}] {q.question}")
        for finding in q.findings:
            print(f"        FINDING : {finding.statement}")
            for condition in finding.conditions:
                print(f"        DEPENDS : {condition}")
            part = f", {finding.source_part}" if finding.source_part else ""
            print(f"        QUOTE   : \"{finding.supporting_excerpt}\" ({cite(finding.act_name, finding.section)}{part})")
            for passage in finding.further_passages:
                print(f"        ALSO    : \"{passage.text}\" ({cite(passage.act_name, passage.section)}, {passage.part})")
            show_notes(finding.notes, "        ")
        if q.unanswered_reason:
            print(f"        GAP     : {q.unanswered_reason}")
        show_notes(q.notes, "        ")
    if f.withheld:
        print("\n  WITHHELD BY THE INTEGRITY CHECKS (not findings)")
        for w in f.withheld:
            print(f"    - {w.question_id}: {w.statement}")
            for reason in w.reasons:
                print(f"        because: {reason}")
    print("\n  LIMITATIONS")
    for limitation in f.limitations:
        print(f"    - {limitation}")
    print(f"\n  CHECKS BY CODE: {f.outcome}. They cover sources and quotes, not whether the law is read correctly.")


def show_discovery(discovery: PlanDiscovery) -> None:
    print(f"    sections named by the user: {discovery.explicit_lookups} (lookup budget {discovery.lookup_budget})")
    if not discovery.leads:
        print("    (nothing to discover)")
    for lead in discovery.leads:
        print(f"    Act: {lead.lead_act}")
        print(f"      search terms (from the plan): {lead.terms}")
        if lead.result is None:
            print(f"      SKIPPED: {lead.skipped_reason}")
            continue
        r = lead.result
        print(f"      status: {r.discovery_status} | {r.message}")
        print(f"      India Code act: {r.act_id} | {r.act_name}")
        print(f"      query sent: {r.query_sent}")
        for c in r.candidates:
            print(f"      - rank {c.rank}: s.{c.section_number} {c.section_title} | matched {c.matched_terms} "
                  f"| title_match {c.title_match} | {c.verification_status}")
            print(f"        {c.source_url}")
            print(f"        snippet: {c.snippet[:160]!r}...")
        print(f"      offered to the retrieval queue: {lead.selected_sections or 'none'}")
    for t in discovery.suggested_titles:
        print(f"    suggested section checked: {t.act_name}, s.{t.section}: {t.outcome} | {t.title or 'no such section'}")
    for r in discovery.replacements:
        print(f"    repealed: {r.old_act}, by {r.new_act}, s.{r.repeal_section} | {r.source_url}")
    for error in discovery.index_errors:
        print(f"    NOT CHECKED: {error}")


def show_retrieval(run: RetrievalRun) -> None:
    """The retrieval queue code built, in the order it was run, and what was left out."""
    for o in run.outcomes:
        q = o.lookup
        origin = q.origin if q.discovery_rank is None else f"{q.origin} (India Code rank {q.discovery_rank})"
        check = f" | analyst's reason vs title: {q.suggestion_check}" if q.suggestion_check else ""
        if o.result is None:
            outcome = f"ERROR: {o.error}"
        else:
            outcome = o.result.retrieval_status + (f" | duplicate of lookup {o.duplicate_of}" if o.duplicate_of else "")
        print(f"    {q.position}. {cite(q.act_name, q.section)} | {origin}{check} | {outcome}")
        if q.priority:
            print(f"       priority: {q.priority}")
        if o.result is not None and o.result.source_url:
            print(f"       {o.result.source_url}")
    for skip in run.queue.skipped:
        print(f"    not looked up: {skip.act_name}, s.{skip.section} ({skip.origin}): {skip.reason}")
    for s in run.schedules:
        print(f"    {s.act_name}, {s.title}: {s.outcome} | {s.source_url}")
    if run.picker is not None:
        print(f"    offered to the model: {run.picker.offered}")
        if run.picker.not_on_the_list:
            print(f"    ids the model made up, dropped: {run.picker.not_on_the_list}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--plan", type=Path, help="Use a saved ResearchPlan JSON instead of running the analyst")
    parser.add_argument("--facts", default="", help="Facts to add to the query, e.g. answers to the questions asked")
    parser.add_argument("--proceed-anyway", action="store_true", help="Research even if the facts are insufficient")
    parser.add_argument("--save-plan", type=Path)
    parser.add_argument("--save-findings", type=Path)
    parser.add_argument("--no-discovery", action="store_true", help="Look up only the plan's own sections")
    parser.add_argument("--fresh", action="store_true", help="Ask the model again instead of using a saved answer")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.fresh:
        os.environ["LLM_CACHE"] = "fresh"
    if args.plan and args.facts:
        parser.error("--facts changes the query, so it needs a new plan: leave out --plan")
    calls = LLMCallBudget()  # one limit on requests and waiting for the whole run
    try:
        return research(args, calls)
    except (LLMStopped, FindingsRejectedError) as error:
        print(f"\n  FAILED: {redact(str(error))}")
        print(f"  model requests made: {calls.sent}")
        return 1


def research(args: argparse.Namespace, calls: LLMCallBudget) -> int:
    query = with_added_facts(args.query, args.facts)
    if args.plan:
        print(f"=== Loading research plan from {args.plan}")
        plan = ResearchPlan.model_validate_json(args.plan.read_text())  # validated on load
        plan = plan.model_copy(update={"original_query": plan.original_query or query})
    else:
        print(f"=== Query Analyst: {query}")
        plan = make_plan(query, args.verbose, calls)
        plan = plan.model_copy(update={"original_query": query})  # the user's words, not the model's copy
    plan, resolved = resolve_plan_acts(plan, saved_registry())
    show_plan(plan)
    for act in resolved:
        print(f"    Act name: {act.requested}: {act.status}" + (f" | {act.act.title}" if act.act else f" | {act.note}"))
    if args.save_plan:
        args.save_plan.write_text(plan.model_dump_json(indent=2))
    facts = decide_facts(plan)
    if not facts.enough and not args.proceed_anyway:
        show_questions(clarification(plan, facts, query).questions)
        return 2

    index = IndiaCodeIndex()
    discovery = None
    if not args.no_discovery:
        print("\n=== India Code discovery (code, no LLM)")
        discovery = discover_for_plan(plan, index=index)
        show_discovery(discovery)

    print("\n=== Statute retrieval queue (code, no LLM)")
    tool = StatuteRetrievalTool()
    retrieval = retrieve_for_plan(plan, tool, discovery, store=ActStore(), resolved=resolved)
    show_retrieval(retrieval)
    for check in check_suggested_sections(plan, retrieval):
        print(f"    section check: {check.act_name}, s.{check.section}: {check.outcome} | {check.message}")

    print("\n=== Legal Researcher findings (LLM, no tools)")
    researcher = create_legal_researcher(verbose=args.verbose)
    run = run_legal_research(researcher, plan, discovery=discovery, retrieval=retrieval, tool=tool,
                             calls=calls, limitations=fact_limitations(plan))
    print(f"  answers: {', '.join(a.outcome for a in run.diagnostics)}; model requests: {calls.sent}, saved answers used: {calls.reused}; "
          f"statutory text budget {run.text_budget} characters")
    show_findings(run.findings)
    if args.save_findings:
        args.save_findings.write_text(run.findings.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
