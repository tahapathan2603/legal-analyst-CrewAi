"""A query with too few facts stops with questions instead of a guess. Code decides, from the
user's own words (Phase 10.4). Offline: the quotes are what a model could plausibly return."""

import json

import pytest
from openai.lib._pydantic import to_strict_json_schema

from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import KeyFacts, ResearchPlan
from src.tasks.fact_check import ALWAYS_ASKED, EVENT, QUESTIONS, RELATIONSHIP, ClarificationRequest, decide_facts, telling_words
from tests.test_flow_discovery import make_flow
from tests.test_legal_research_flow import tasks_called
from tests.test_legal_researcher import final, findings_dict, s74_plan  # noqa: F401

VAGUE = "They cheated me and won't pay. What can I do?"
ASKED = [QUESTIONS[RELATIONSHIP], QUESTIONS[EVENT], ALWAYS_ASKED]


@pytest.fixture
def vague_plan(s74_plan) -> ResearchPlan:  # noqa: F811
    return s74_plan.model_copy(update={
        "original_query": VAGUE, "information_gaps": ["Who they are."],
        "key_facts": KeyFacts(relationship="They", event="cheated me and won't pay", topic=None),
        "provision_leads": [s74_plan.provision_leads[0].model_copy(update={"origin": "analyst_suggestion"})]})


def test_insufficient_facts_stop_before_any_research(vague_plan):
    flow, llm, tool = make_flow([vague_plan])
    result = flow.kickoff(inputs={"query": VAGUE})
    assert isinstance(result, ClarificationRequest)
    assert result.questions == ASKED
    state = flow.state
    assert (state.status, state.findings, state.retrieval, state.discovery) == ("needs_clarification", None, None, None)
    assert state.clarification == result and state.failure is None
    assert tasks_called(llm) == ["legal_query_analysis"] and tool.current_usage_count == 0


def test_added_facts_reach_the_analyst_and_the_run_continues(s74_plan):  # noqa: F811
    plan = s74_plan.model_copy(update={"key_facts": KeyFacts(relationship="A supplier", event="broke a written contract", topic=None)})
    flow, llm, tool = make_flow([plan, final(findings_dict())])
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
    assert any("Facts not given" in l and "Who they are." in l for l in result.limitations)


def test_enough_facts_go_ahead_with_the_gaps_reported(s74_plan):  # noqa: F811
    plan = s74_plan.model_copy(update={"information_gaps": ["Whether a sum was named."]})
    flow, llm, tool = make_flow([plan, final(findings_dict())])
    result = flow.kickoff(inputs={"query": s74_plan.original_query})
    assert flow.state.status == "completed"
    assert any("Whether a sum was named." in l for l in result.limitations)


def decide(plan, query, relationship=None, event=None, topic=None):
    return decide_facts(plan.model_copy(update={
        "original_query": query, "key_facts": KeyFacts(relationship=relationship, event=event, topic=topic)}))


Q09 = "Someone treated me unfairly and caused me financial loss. Can I take legal action?"


@pytest.mark.parametrize("query, quotes, missing", [
    (Q09, {}, [RELATIONSHIP, EVENT]),
    # the model quotes vague words as if they were facts
    (Q09, {"relationship": "Someone", "event": "treated me unfairly and caused me financial loss", "topic": "legal action"},
     [RELATIONSHIP, EVENT]),
    # the model fills in what the user never said
    (Q09, {"relationship": "contractual relationship with an employer", "event": "breach of contract", "topic": "consumer law"},
     [RELATIONSHIP, EVENT]),
    ("My landlord is causing me trouble.", {"relationship": "My landlord", "event": "causing me trouble"}, [EVENT]),
    ("I have a problem with a company.", {"relationship": "I and the company", "event": "have a problem with a company",
                                          "topic": "company dispute"}, [EVENT]),  # seen live, without the topic
    ("He will not return my deposit.", {"event": "will not return my deposit"}, [RELATIONSHIP]),
    # seen live: a lease, a job and a sale are all agreements
    ("We had an agreement and the other side did not follow it.", {"event": "did not follow it", "topic": "agreement"},
     [RELATIONSHIP, EVENT]),
])
def test_what_is_missing_is_asked_for(vague_plan, query, quotes, missing):
    decision = decide(vague_plan, query, **quotes)
    assert (decision.enough, decision.missing) == (False, missing)


@pytest.mark.parametrize("query, quotes, why", [
    ("Someone borrowed money from me and has not returned it.",
     {"relationship": "borrowed money from me", "event": "has not returned it"}, "borrowed"),  # q05: "someone" is enough here
    ("My bike was stolen.", {"event": "My bike was stolen"}, "stole"),  # nobody knows the thief
    ("How do I get bail?", {"topic": "bail"}, "bail"),
    ("How can I get divorced?", {"topic": "divorce"}, "divorce"),
    ("Is a spoken agreement binding?", {"topic": "spoken agreement"}, "spoken"),
    ("My employer fired me.", {"relationship": "My employer", "event": "fired me"}, "fired"),
    ("Explain section 74 of the Indian Contract Act, 1872", {}, "names an Act or a section"),
    ("Did they breach the Indian Contract Act?", {}, "names an Act or a section"),
])
def test_research_goes_ahead_and_says_why(vague_plan, query, quotes, why):
    decision = decide(vague_plan, query, **quotes)
    assert decision.enough and why in decision.reason and decision.missing == []


def test_only_the_users_own_words_count():
    assert telling_words("My EMPLOYER", "I've told my employer’s manager") == ["employer"]
    assert telling_words("My employer", "They won't pay me") == [] == telling_words(None, "anything")


def test_the_ten_saved_queries_are_decided_as_expected():
    """Without quotes the whole query is read, which is less strict: only q09 stops even so."""
    from evaluation.score import load_cases
    for case in load_cases().values():
        plan = ResearchPlan.model_validate({**EMPTY, "original_query": case.query})
        assert decide_facts(plan).enough == (case.fact_decision == "proceed"), case.id


EMPTY = {"jurisdiction": "India", "jurisdiction_basis": "inferred_from_query", "jurisdiction_reason": "", "areas_of_law": [],
         "facts_provided": [], "assumptions": [], "information_gaps": [], "key_concepts": [], "provision_leads": [],
         "legal_issues": [{"issue_id": "I1", "issue": "?", "why_it_matters": ""}],
         "research_questions": [{"question_id": "Q1", "question": "?", "related_issue_ids": ["I1"], "priority": "high",
                                 "source_types": ["statute"]}]}


def test_plans_saved_before_these_fields_still_load(plan_data):
    assert "key_facts" not in plan_data
    old = plan_data | {"fact_sufficiency": "sufficient", "clarification_questions": []}  # fields of Phase 9
    plan = ResearchPlan.model_validate_json(json.dumps(old))
    assert plan.key_facts.topic == plan.original_query and decide_facts(plan).enough


def test_the_model_quotes_and_never_rates():
    schema = to_strict_json_schema(ResearchPlan)
    assert "key_facts" in schema["required"] and set(schema["$defs"]["KeyFacts"]["required"]) == {"relationship", "event", "topic"}
    assert "sufficien" not in json.dumps(schema)
