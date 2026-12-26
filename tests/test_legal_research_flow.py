"""Offline tests for the Legal Research Flow. No Groq, no India Code.

The real flow runs the real CrewAI agents and tasks. One scripted model plays
both agents in order:
  1. Query Analyst  -> returns a ResearchPlan object (what Groq's structured
                       output gives CrewAI for a task with output_pydantic)
  2. Researcher     -> returns the findings JSON
Between them, code discovers and retrieves the provisions (no LLM).
India Code is mocked HTTP, as in the Phase 4 and 5 tests.
"""

import pytest

from src.flows.legal_research_flow import LegalResearchFlow, LegalResearchFlowError, LegalResearchState
from src.guardrails.research_plan import find_semantic_problems
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.tools.statute_retrieval_tool import StatuteRetrievalTool
from tests.test_legal_researcher import (
    S74_URL,
    ScriptedLLM,
    final,
    findings_dict,
    s74_plan,  # noqa: F401  (pytest fixture)
)
from tests.test_statute_retrieval import mock_client

ANALYST_TASK = "legal_query_analysis"
RESEARCH_TASKS = {"legal_findings"}


class FlowLLM(ScriptedLLM):
    """ScriptedLLM that can also fail: an Exception reply is raised (and stays
    queued, so CrewAI's own agent retries fail the same way)."""

    def call(self, messages, *args, **kwargs):
        if self._replies and isinstance(self._replies[0], Exception):
            self.calls.append({"task": getattr(kwargs.get("from_task"), "name", None)})
            raise self._replies[0]
        return super().call(messages, *args, **kwargs)


def make_flow(replies, client=None) -> tuple[LegalResearchFlow, FlowLLM, StatuteRetrievalTool]:
    llm = FlowLLM(replies)
    tool = StatuteRetrievalTool(http_client=client or mock_client())
    flow = LegalResearchFlow(llm=llm, statute_tool=tool, suppress_flow_events=True)
    return flow, llm, tool


def happy_replies(plan: ResearchPlan) -> list:
    return [plan, final(findings_dict())]


def tasks_called(llm: FlowLLM) -> list[str]:
    return [c["task"] for c in llm.calls]


def test_scripted_plan_is_valid(s74_plan):
    assert find_semantic_problems(s74_plan) == []  # so the analyst's guardrail accepts it


# --- Initialisation -------------------------------------------------------------

def test_flow_initialises_with_empty_typed_state():
    flow = LegalResearchFlow()
    assert isinstance(flow.state, LegalResearchState)
    assert flow.state.status == "pending" and flow.state.id
    assert flow.state.query == "" and flow.state.plan is None and flow.state.findings is None


def test_query_must_be_text():
    flow, llm, tool = make_flow([])
    with pytest.raises(ValueError, match="Invalid inputs for structured state"):
        flow.kickoff(inputs={"query": 123})
    assert llm.calls == []


# --- Happy path -------------------------------------------------------------------

def test_flow_returns_structured_findings_and_keeps_state(s74_plan):
    flow, llm, tool = make_flow(happy_replies(s74_plan))
    result = flow.kickoff(inputs={"query": s74_plan.original_query})

    assert isinstance(result, ResearchFindings)                 # kickoff returns the last step's output
    state = flow.state
    assert state.status == "completed" and state.error is None
    assert state.query == s74_plan.original_query
    assert state.plan == s74_plan                               # step 1's output kept in state
    assert state.findings is result                             # step 2's output kept in state
    assert state.statute_lookups == 1 and tool.current_usage_count == 1
    assert state.findings.provisions[0].source_url == S74_URL
    assert state.findings.provisions[0].verification_status == "unverified"


def test_steps_run_in_order_analyst_then_researcher(s74_plan):
    flow, llm, tool = make_flow(happy_replies(s74_plan))
    flow.kickoff(inputs={"query": s74_plan.original_query})
    assert tasks_called(llm) == [ANALYST_TASK, "legal_findings"]  # retrieval needs no LLM
    assert [o.lookup.section for o in flow.state.retrieval.outcomes] == ["74"]


def test_query_is_passed_to_the_query_analyst(s74_plan):
    flow, llm, tool = make_flow(happy_replies(s74_plan))
    flow.kickoff(inputs={"query": s74_plan.original_query})
    assert s74_plan.original_query in llm.prompts[0]


def test_the_analyst_gets_the_form_once(s74_plan):
    """As response_format only, not pasted into the prompt as well."""
    flow, llm, _ = make_flow(happy_replies(s74_plan))
    flow.kickoff(inputs={"query": s74_plan.original_query})
    assert llm.calls[0]["response_model"] is ResearchPlan
    assert "OpenAPI schema" not in llm.prompts[0]


def test_plan_is_passed_to_the_legal_researcher(s74_plan):
    flow, llm, tool = make_flow(happy_replies(s74_plan))
    flow.kickoff(inputs={"query": s74_plan.original_query})
    researcher_prompt = llm.prompts[1]
    assert "What does the text of section 74 provide?" in researcher_prompt   # plan question
    assert "Indian Contract Act, 1872, s. 74 (" in researcher_prompt  # plan lead
    assert "When a contract has been broken" in researcher_prompt            # retrieved by code


# --- Failures ---------------------------------------------------------------------

def test_empty_query_fails_before_any_llm_call():
    flow, llm, tool = make_flow([])
    with pytest.raises(LegalResearchFlowError, match="No legal query"):
        flow.kickoff(inputs={"query": "   "})
    assert (flow.state.status, flow.state.failed_step) == ("failed", "analyse_query")
    assert llm.calls == []


def test_invalid_plan_from_analyst_stops_the_flow(s74_plan):
    """The analyst keeps returning something that is not a ResearchPlan: its
    guardrail rejects every attempt, the step fails, the researcher never runs."""
    not_a_plan = ResearchFindings.model_validate(findings_dict())
    flow, llm, tool = make_flow([not_a_plan] * 5)
    with pytest.raises(LegalResearchFlowError, match="Query Analyst failed"):
        flow.kickoff(inputs={"query": s74_plan.original_query})
    assert (flow.state.status, flow.state.failed_step) == ("failed", "analyse_query")
    assert flow.state.plan is None and flow.state.findings is None
    assert set(tasks_called(llm)) == {ANALYST_TASK}
    assert tool.current_usage_count == 0


def test_missing_plan_is_rejected_by_the_research_step():
    flow, llm, tool = make_flow([])
    with pytest.raises(LegalResearchFlowError, match="No valid research plan"):
        flow.research_plan(None)
    assert (flow.state.status, flow.state.failed_step) == ("failed", "research_plan")
    assert llm.calls == []


def test_researcher_failure_stops_the_flow_and_keeps_the_plan(s74_plan):
    groq_error = RuntimeError("Error code: 400 - tool_use_failed")
    flow, llm, tool = make_flow([s74_plan, groq_error])
    with pytest.raises(LegalResearchFlowError, match="Legal Researcher failed: .*tool_use_failed"):
        flow.kickoff(inputs={"query": s74_plan.original_query})
    state = flow.state
    assert (state.status, state.failed_step) == ("failed", "research_plan")
    assert state.plan == s74_plan          # work done before the failure is kept
    assert state.findings is None
    assert "tool_use_failed" in state.error
    assert set(tasks_called(llm)) & RESEARCH_TASKS  # the researcher was reached
