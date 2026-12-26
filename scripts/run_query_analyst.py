"""Live evaluation of the Legal Query Analyst against Groq.

Structural validity is guaranteed by the ResearchPlan schema (a bad shape
raises before we get here). This script checks *semantic quality*: does each
plan meet the expectations we set for its query?

Run from the project root:
    .venv/bin/python -m scripts.run_query_analyst            # all evaluation cases
    .venv/bin/python -m scripts.run_query_analyst "your query"
Add --verbose to see the agent's prompt/response trace.
Offline unit tests (no Groq):  .venv/bin/python -m pytest
"""

import sys
from dataclasses import dataclass, field

from src.agents.query_analyst import create_query_analyst
from src.schemas.research_plan import ResearchPlan
from src.tasks.query_analysis import create_query_analysis_task


@dataclass
class Case:
    label: str
    query: str
    expect_basis: set[str] | None = None  # allowed jurisdiction_basis values
    expect_user_sections: set[str] = field(default_factory=set)  # must be mentioned_by_user
    min_issues: int = 1
    expect_suggested_leads: bool = False


CASES = [
    Case(
        "straightforward Indian question",
        "Explain the legal principles governing reasonable compensation under "
        "Section 74 of the Indian Contract Act, 1872.",
        expect_basis={"stated_by_user", "inferred_from_query"},
        expect_user_sections={"74"},
    ),
    Case(
        "multiple legal issues",
        "I worked for a private company in Bengaluru for 6 years. Last month they "
        "dismissed me without notice, they still haven't paid my last two months' "
        "salary or my gratuity, and they refuse to give me a relieving letter. "
        "What can I do?",
        expect_basis={"inferred_from_query"},
        min_issues=3,
    ),
    Case(
        "unspecified jurisdiction",
        "Can my employer stop me from joining a competitor after I resign?",
        expect_basis={"unknown"},
    ),
    Case(
        "model suggests provisions",
        "I paid a builder in Pune an advance of Rs 10 lakh for a flat in 2021. "
        "Possession was promised by December 2023 but the project is still "
        "incomplete. Can I get my money back with interest?",
        expect_basis={"inferred_from_query"},
        expect_suggested_leads=True,
    ),
]


def semantic_checks(plan: ResearchPlan, case: Case) -> list[str]:
    problems = []
    if plan.original_query.strip() != case.query.strip():
        problems.append("original_query is not the verbatim query")
    if case.expect_basis and plan.jurisdiction_basis not in case.expect_basis:
        problems.append(f"jurisdiction_basis {plan.jurisdiction_basis!r}, expected {sorted(case.expect_basis)}")
    if len(plan.legal_issues) < case.min_issues:
        problems.append(f"{len(plan.legal_issues)} issues, expected at least {case.min_issues}")
    for section in case.expect_user_sections:
        labels = [l.origin for l in plan.provision_leads if l.section and l.section.startswith(section)]
        if "mentioned_by_user" not in labels:
            problems.append(f"user-named s.{section} not labelled mentioned_by_user (got {labels or 'missing'})")
    if case.expect_suggested_leads and not any(
        l.origin == "analyst_suggestion" for l in plan.provision_leads
    ):
        problems.append("expected at least one analyst_suggestion lead")
    return problems


def summarise(plan: ResearchPlan) -> None:
    print(f"  Jurisdiction : {plan.jurisdiction} ({plan.jurisdiction_basis}) - {plan.jurisdiction_reason}")
    print(f"  Facts        : {plan.facts_provided}")
    print(f"  Assumptions  : {plan.assumptions}")
    print(f"  Key facts    : {plan.key_facts.model_dump()}")
    print(f"  Gaps         : {plan.information_gaps}")
    print("  Issues       :")
    for i in plan.legal_issues:
        print(f"    {i.issue_id}: {i.issue}")
    print("  Provision leads (all unverified):")
    for l in plan.provision_leads:
        print(f"    - {l.reference} [{l.origin}, {l.verification_status}, confidence {l.confidence}]")
    print("  Research questions:")
    for q in plan.research_questions:
        print(f"    {q.question_id} ({q.priority}) -> {q.related_issue_ids}: {q.question}")


def run(case: Case, verbose: bool) -> bool:
    agent = create_query_analyst(verbose=verbose)
    task = create_query_analysis_task(agent)
    task.interpolate_inputs_and_add_conversation_history({"query": case.query})

    try:
        output = task.execute_sync()  # runs the task with its own agent, no Crew
    except Exception as e:  # schema or guardrail failure after all retries
        print(f"  FAIL: task did not produce a valid plan: {str(e)[:300]}")
        return False

    plan = output.pydantic
    summarise(plan)
    print(f"  Guardrail retries: {task.retry_count}")
    problems = semantic_checks(plan, case)
    for p in problems:
        print(f"  FAIL: {p}")
    print("  PASS" if not problems else "  FAILED CHECKS")
    return not problems


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--verbose"]
    verbose = "--verbose" in sys.argv
    cases = [Case("custom query", q) for q in args] or CASES

    results = []
    for n, case in enumerate(cases, 1):
        print(f"\n=== Case {n}: {case.label}\n    {case.query}")
        results.append(run(case, verbose))

    print(f"\n{sum(results)}/{len(results)} cases passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
