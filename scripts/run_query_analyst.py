"""Phase 2 check: run the Legal Query Analyst on sample queries.

Run from the project root:
    .venv/bin/python -m scripts.run_query_analyst            # all sample queries
    .venv/bin/python -m scripts.run_query_analyst "your query"
Add --verbose to see the agent's prompt/response trace.
"""

import sys

from src.agents.query_analyst import create_query_analyst
from src.schemas.research_plan import ResearchPlan
from src.tasks.query_analysis import create_query_analysis_task

SAMPLE_QUERIES = [
    # Statute named explicitly by the user.
    "Explain the legal principles governing reasonable compensation under "
    "Section 74 of the Indian Contract Act, 1872.",
    # Facts given, statute not named, jurisdiction implied by place and currency.
    "I paid a builder in Pune an advance of Rs 10 lakh for a flat in 2021. "
    "Possession was promised by December 2023 but the project is still "
    "incomplete. Can I get my money back with interest?",
    # No jurisdiction at all: the analyst should say so, not assume.
    "Can my employer stop me from joining a competitor after I resign?",
]


def check_plan(plan: ResearchPlan, query: str) -> list[str]:
    """Checks Pydantic can't express: cross-references and non-empty essentials."""
    problems = []
    if plan.original_query.strip() != query.strip():
        problems.append("original_query does not match the input query")
    if not plan.legal_issues:
        problems.append("no legal issues identified")
    if not plan.research_questions:
        problems.append("no research questions produced")

    issue_ids = [i.issue_id for i in plan.legal_issues]
    if len(issue_ids) != len(set(issue_ids)):
        problems.append(f"duplicate issue ids: {issue_ids}")
    for q in plan.research_questions:
        unknown = set(q.related_issue_ids) - set(issue_ids)
        if unknown:
            problems.append(f"{q.question_id} references unknown issues {unknown}")
        if not q.related_issue_ids:
            problems.append(f"{q.question_id} is not linked to any issue")
    return problems


def summarise(plan: ResearchPlan) -> None:
    print(f"  Jurisdiction : {plan.jurisdiction} ({plan.jurisdiction_basis})")
    print(f"  Areas of law : {', '.join(plan.areas_of_law)}")
    print(f"  Facts        : {plan.facts_provided}")
    print(f"  Assumptions  : {plan.assumptions}")
    print(f"  Gaps         : {plan.information_gaps}")
    print("  Issues       :")
    for i in plan.legal_issues:
        print(f"    {i.issue_id}: {i.issue}")
    print(f"  Concepts     : {plan.key_concepts}")
    print("  Provisions   :")
    for p in plan.candidate_provisions:
        print(f"    - {p.reference} [{p.origin}]")
    print("  Research questions:")
    for q in plan.research_questions:
        print(f"    {q.question_id} ({q.priority}) -> {q.related_issue_ids} "
              f"{q.source_types}\n       {q.question}")


def run(query: str, verbose: bool) -> bool:
    agent = create_query_analyst(verbose=verbose)
    task = create_query_analysis_task(agent)
    task.interpolate_inputs_and_add_conversation_history({"query": query})

    output = task.execute_sync()  # runs the task with its own agent, no Crew
    plan = output.pydantic

    if not isinstance(plan, ResearchPlan):
        print(f"  FAIL: expected ResearchPlan, got {type(plan).__name__}")
        print(f"  Raw output: {output.raw[:500]}")
        return False

    summarise(plan)
    problems = check_plan(plan, query)
    for p in problems:
        print(f"  FAIL: {p}")
    print("  PASS" if not problems else "  FAILED CHECKS")
    return not problems


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--verbose"]
    verbose = "--verbose" in sys.argv
    queries = args or SAMPLE_QUERIES

    results = []
    for n, query in enumerate(queries, 1):
        print(f"\n=== Query {n}: {query}")
        results.append(run(query, verbose))

    print(f"\n{sum(results)}/{len(results)} queries passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
