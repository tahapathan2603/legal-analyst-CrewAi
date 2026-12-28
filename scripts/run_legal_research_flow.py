"""LIVE demo of the Legal Research Flow (Groq + India Code).

One kickoff runs: Query Analyst -> ResearchPlan -> enough facts? -> sections chosen from
the Acts' contents lists (LLM) and read (code) -> Legal Researcher.
Offline tests are in tests/test_legal_research_flow.py.

Run from the project root:
    .venv/bin/python -m scripts.run_legal_research_flow                     # default query
    .venv/bin/python -m scripts.run_legal_research_flow "your legal question"
Options: --facts TEXT, --proceed-anyway, --old-search (keyword search instead of the choice), --save-state FILE (final flow state as JSON),
         --fresh (do not use saved answers), --verbose
Exit code: 0 findings, 1 failed, 2 more facts needed.
"""

import argparse
import os
import time
from pathlib import Path

from scripts.run_legal_researcher import (
    DEFAULT_QUERY,
    show_discovery,
    show_findings,
    show_plan,
    show_questions,
    show_retrieval,
)
from src.flows.legal_research_flow import LegalResearchFlow, LegalResearchFlowError
from src.schemas.failure import FailureReport


def show_failure(failure: FailureReport) -> None:
    print(f"\n  FAILED in step '{failure.step}': {failure.kind}")
    print(f"    {failure.explanation}")
    print(f"    original error: {failure.original_error}")
    if failure.can_retry_later:
        wait = f" (the service asked for {failure.retry_after_seconds:.0f}s)" if failure.retry_after_seconds else ""
        print(f"    trying again later can help{wait}")
    for i, call in enumerate(failure.calls, 1):
        waited = f", then waited {call.waited_seconds:.0f}s" if call.waited_seconds else ""
        print(f"    request {i} ({call.step}): {call.outcome}{waited}")
    print(f"    done before the failure: {', '.join(failure.completed_steps) or 'nothing'}")
    print(f"    sections already retrieved: {'; '.join(failure.evidence_retrieved) or 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--facts", default="", help="Facts to add to the query, e.g. answers to the questions asked")
    parser.add_argument("--proceed-anyway", action="store_true", help="Research even if the facts are insufficient")
    parser.add_argument("--old-search", action="store_true", help="Find sections by keyword search, as before Phase 10.3")
    parser.add_argument("--save-state", type=Path)
    parser.add_argument("--fresh", action="store_true", help="Ask the model again instead of using a saved answer")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.fresh:
        os.environ["LLM_CACHE"] = "fresh"

    flow = LegalResearchFlow(verbose_agents=args.verbose, use_picker=False if args.old_search else None)
    print(f"=== Legal Research Flow (state id {flow.state.id})\n  query: {args.query}")
    started = time.perf_counter()
    try:
        flow.kickoff(inputs={"query": args.query, "clarifications": args.facts,
                             "proceed_without_clarification": args.proceed_anyway})
    except LegalResearchFlowError:
        pass  # details are in flow.state, printed below
    finally:
        if args.save_state:
            args.save_state.write_text(flow.state.model_dump_json(indent=2))

    state = flow.state
    print(f"\n=== Flow finished in {time.perf_counter() - started:.1f}s: status={state.status}, "
          f"statute lookups={state.statute_lookups}, model requests={flow.calls.sent}, saved answers used={flow.calls.reused}")
    if state.plan:
        print("\n  RESEARCH PLAN (from analyse_query)")
        show_plan(state.plan)
    if state.picker_problem:
        print(f"\n  SECTIONS COULD NOT BE CHOSEN FROM THE CONTENTS LISTS: {state.picker_problem}")
    if state.discovery or state.discovery_error:
        print("\n  INDIA CODE DISCOVERY (from discover_provisions)")
        if state.discovery:
            show_discovery(state.discovery)
        if state.discovery_error:
            print(f"    ERROR: {state.discovery_error}")
    if state.retrieval:
        print("\n  STATUTE RETRIEVAL (from retrieve_provisions, code only)")
        show_retrieval(state.retrieval)
        for check in state.section_checks:
            print(f"    section check: {check.act_name}, s.{check.section}: {check.outcome} | {check.message}")
    if state.findings:
        print("\n  RESEARCH FINDINGS (from research_plan)")
        show_findings(state.findings)
    if state.status == "needs_clarification":
        show_questions(state.clarification.questions)
        return 2
    if state.status == "failed":
        show_failure(state.failure)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
