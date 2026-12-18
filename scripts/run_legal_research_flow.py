"""LIVE demo of the Legal Research Flow (Groq + India Code).

One kickoff runs both agents: Query Analyst -> ResearchPlan -> Legal Researcher.
Offline tests are in tests/test_legal_research_flow.py.

Run from the project root:
    .venv/bin/python -m scripts.run_legal_research_flow                     # default query
    .venv/bin/python -m scripts.run_legal_research_flow "your legal question"
Options: --save-state FILE (final flow state as JSON), --verbose
"""

import argparse
from pathlib import Path

from scripts.run_legal_researcher import DEFAULT_QUERY, show_findings, show_plan
from src.flows.legal_research_flow import LegalResearchFlow, LegalResearchFlowError


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--save-state", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    flow = LegalResearchFlow(verbose_agents=args.verbose)
    print(f"=== Legal Research Flow (state id {flow.state.id})\n  query: {args.query}")
    try:
        flow.kickoff(inputs={"query": args.query})
    except LegalResearchFlowError:
        pass  # details are in flow.state, printed below
    finally:
        if args.save_state:
            args.save_state.write_text(flow.state.model_dump_json(indent=2))

    state = flow.state
    print(f"\n=== Flow finished: status={state.status}, statute lookups={state.statute_lookups}")
    if state.plan:
        print("\n  RESEARCH PLAN (from analyse_query)")
        show_plan(state.plan)
    if state.findings:
        print("\n  RESEARCH FINDINGS (from research_plan)")
        show_findings(state.findings)
    if state.status == "failed":
        print(f"\n  FAILED in step '{state.failed_step}': {state.error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
