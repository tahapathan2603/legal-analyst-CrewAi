"""Phase 9: a query with too few facts stops with questions instead of a guess. Offline."""

import json

import pytest
from openai.lib._pydantic import to_strict_json_schema

from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.tasks.fact_check import ClarificationRequest, settle_fact_sufficiency
from tests.test_flow_discovery import make_flow
from tests.test_legal_research_flow import tasks_called
from tests.test_legal_researcher import final, findings_dict, s74_plan  # noqa: F401

VAGUE = "They cheated me and won't pay. What can I do?"
ASKED = ["Who are they, and what was agreed?", "What was not paid?", "When did this happen?", "Where?"]


@pytest.fixture
def vague_plan(s74_plan) -> ResearchPlan:  # noqa: F811
    return s74_plan.model_copy(update={
        "original_query": VAGUE, "fact_sufficiency": "insufficient", "clarification_questions": ASKED,
        "provision_leads": [s74_plan.provision_leads[0].model_copy(update={"origin": "analyst_suggestion"})]})


def test_insufficient_facts_stop_before_any_research(vague_plan):
    flow, llm, tool = make_flow([vague_plan])
    result = flow.kickoff(inputs={"query": VAGUE})
    assert isinstance(result, ClarificationRequest)
    assert result.questions == ASKED[:3]  # never more than three
    state = flow.state
    assert (state.status, state.findings, state.retrieval, state.discovery) == ("needs_clarification", None, None, None)
    assert state.clarification == result and state.failure is None
    assert tasks_called(llm) == ["legal_query_analysis"] and tool.current_usage_count == 0


def test_added_facts_reach_the_analyst_and_the_run_continues(s74_plan):  # noqa: F811
    flow, llm, tool = make_flow([s74_plan, final(findings_dict())])
    result = flow.kickoff(inputs={"query": VAGUE, "clarifications": "A supplier broke a written contract naming Rs 50,000."})
    assert isinstance(result, ResearchFindings) and flow.state.status == "completed"
    assert "A supplier broke a written contract naming Rs 50,000." in llm.prompts[0]
    assert flow.state.query == VAGUE  # the query itself is kept as asked
    assert VAGUE in flow.state.plan.original_query and "Rs 50,000" in flow.state.plan.original_query


def test_the_user_can_go_ahead_anyway_and_the_report_says_so(vague_plan):
    flow, llm, tool = make_flow([vague_plan, final(findings_dict())])
    result = flow.kickoff(inputs={"query": VAGUE, "proceed_without_clarification": True})
    assert isinstance(result, ResearchFindings)
    assert any("not enough to tell which law applies" in l for l in result.limitations)
    assert any("Facts not given" in l and ASKED[0] in l for l in result.limitations)


def test_partly_sufficient_facts_go_ahead_with_the_gaps_reported(s74_plan):  # noqa: F811
    plan = s74_plan.model_copy(update={"fact_sufficiency": "partially_sufficient", "clarification_questions": [],
                                       "information_gaps": ["Whether a sum was named."]})
    flow, llm, tool = make_flow([plan, final(findings_dict())])
    result = flow.kickoff(inputs={"query": s74_plan.original_query})
    assert flow.state.status == "completed"
    assert any("Whether a sum was named." in l for l in result.limitations)


@pytest.mark.parametrize("change", [
    {"clarification_questions": []},                                            # nothing to ask
    {"original_query": "Explain section 74 of the Indian Contract Act, 1872"},  # names the section
    {"original_query": "Did they breach the Indian Contract Act?"},             # names the Act
])
def test_code_overrules_insufficient_when_research_is_possible(vague_plan, change):
    assert settle_fact_sufficiency(vague_plan).fact_sufficiency == "insufficient"
    assert settle_fact_sufficiency(vague_plan.model_copy(update=change)).fact_sufficiency == "partially_sufficient"


def test_plans_saved_before_these_fields_still_load(plan_data):
    assert "fact_sufficiency" not in plan_data
    assert ResearchPlan.model_validate(plan_data).fact_sufficiency == "partially_sufficient"  # it lists gaps
    assert ResearchPlan.model_validate(plan_data | {"information_gaps": []}).fact_sufficiency == "sufficient"
    assert ResearchPlan.model_validate_json(json.dumps(plan_data)).clarification_questions == []


def test_the_model_must_always_give_both_fields():
    schema = to_strict_json_schema(ResearchPlan)
    assert {"fact_sufficiency", "clarification_questions"} <= set(schema["required"])
    assert "default" not in schema["properties"]["fact_sufficiency"]
