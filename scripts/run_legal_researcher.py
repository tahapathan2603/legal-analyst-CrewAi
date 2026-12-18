"""LIVE demo: Query Analyst -> ResearchPlan -> Legal Researcher (+ India Code).

The researcher runs two tasks: retrieval (with the tool) then findings (no tools).

Uses Groq (both agents) and India Code (the statute tool). Offline tests are in
tests/test_legal_researcher.py.

Run from the project root:
    .venv/bin/python -m scripts.run_legal_researcher                       # default query
    .venv/bin/python -m scripts.run_legal_researcher "your legal question"
    .venv/bin/python -m scripts.run_legal_researcher --plan plan.json      # skip the analyst
Options: --save-plan FILE, --save-findings FILE, --verbose
"""

import argparse
from pathlib import Path

from src.agents.legal_researcher import create_legal_researcher
from src.agents.query_analyst import create_query_analyst
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.tasks.legal_research import run_legal_research
from src.tasks.query_analysis import create_query_analysis_task

DEFAULT_QUERY = (
    "I paid a builder in Pune an advance of Rs 10 lakh for a flat in 2021. "
    "Possession was promised by December 2023 but the project is still "
    "incomplete. Can I get my money back with interest?"
)


def make_plan(query: str, verbose: bool) -> ResearchPlan:
    analyst = create_query_analyst(verbose=verbose)
    task = create_query_analysis_task(analyst)
    task.interpolate_inputs_and_add_conversation_history({"query": query})
    return task.execute_sync().pydantic


def show_plan(plan: ResearchPlan) -> None:
    print(f"  {len(plan.legal_issues)} issues, {len(plan.research_questions)} questions")
    for lead in plan.provision_leads:
        print(f"    lead: {lead.reference} [UNVERIFIED, {lead.origin}, confidence {lead.confidence}]")


def show_findings(f: ResearchFindings) -> None:
    print("\n  PROVISIONS LOOKED UP")
    for p in f.provisions:
        print(f"    - {p.act_name}, s. {p.section}: {p.retrieval_status} ({p.verification_status})")
        if p.section_title:
            print(f"        title : {p.section_title}")
        if p.source_url:
            print(f"        source: {p.source_url}")
        print(f"        note  : {p.note}")
    print("\n  RESEARCH QUESTIONS")
    for q in f.question_results:
        print(f"    {q.question_id} [{q.status}] {q.question}")
        for finding in q.findings:
            print(f"        FINDING : {finding.statement}")
            print(f"        QUOTE   : \"{finding.supporting_excerpt}\" ({finding.act_name}, s. {finding.section})")
        if q.unanswered_reason:
            print(f"        GAP     : {q.unanswered_reason}")
    print("\n  LIMITATIONS")
    for limitation in f.limitations:
        print(f"    - {limitation}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--plan", type=Path, help="Use a saved ResearchPlan JSON instead of running the analyst")
    parser.add_argument("--save-plan", type=Path)
    parser.add_argument("--save-findings", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.plan:
        print(f"=== Loading research plan from {args.plan}")
        plan = ResearchPlan.model_validate_json(args.plan.read_text())  # validated on load
    else:
        print(f"=== Query Analyst: {args.query}")
        plan = make_plan(args.query, args.verbose)
    show_plan(plan)
    if args.save_plan:
        args.save_plan.write_text(plan.model_dump_json(indent=2))

    print("\n=== Legal Researcher, task 1: retrieval (statute_retrieval -> India Code)")
    researcher = create_legal_researcher(verbose=args.verbose)
    tool = researcher.tools[0]
    run = run_legal_research(researcher, plan)
    print(f"  tool calls: {tool.current_usage_count}")
    print("  --- retrieval report (task 1 output, passed to task 2 as context) ---")
    print("  " + run.retrieval.raw.replace("\n", "\n  "))

    print("\n=== Legal Researcher, task 2: structured findings (no tools)")
    print(f"  guardrail retries: {run.findings_task.retry_count}")
    findings = run.findings
    show_findings(findings)
    if args.save_findings:
        args.save_findings.write_text(findings.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
