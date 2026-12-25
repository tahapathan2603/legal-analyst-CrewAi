"""Semantic validation: the task guardrail's checks and its CrewAI contract."""

import pytest
from crewai.tasks.task_output import TaskOutput

from src.guardrails.research_plan import (
    _has_word,
    find_semantic_problems,
    research_plan_guardrail,
    sections_cited,
    user_explicit_leads,
)
from src.schemas.research_plan import ResearchPlan

S74_QUERY = (
    "Explain the legal principles governing reasonable compensation under "
    "Section 74 of the Indian Contract Act, 1872."
)


def _lead(act, section, origin):
    return {
        "act": act,
        "section": section,
        "origin": origin,
        "verification_status": "unverified",
        "confidence": "high",
        "reason": "test",
    }


def _output(plan: ResearchPlan) -> TaskOutput:
    return TaskOutput(description="test", raw=plan.model_dump_json(), pydantic=plan, agent="test")


def test_clean_plan_has_no_problems(plan_data):
    assert find_semantic_problems(ResearchPlan.model_validate(plan_data)) == []


def test_user_named_section_marked_as_suggestion_is_flagged(plan_data):
    plan_data["original_query"] = S74_QUERY
    plan_data["provision_leads"] = [_lead("Indian Contract Act, 1872", "74", "analyst_suggestion")]
    problems = find_semantic_problems(ResearchPlan.model_validate(plan_data))
    assert len(problems) == 1 and "must be mentioned_by_user" in problems[0]


def test_user_named_section_correctly_labelled_passes(plan_data):
    plan_data["original_query"] = S74_QUERY
    plan_data["provision_leads"] = [_lead("Indian Contract Act, 1872", "74", "mentioned_by_user")]
    assert find_semantic_problems(ResearchPlan.model_validate(plan_data)) == []


def test_suggestion_falsely_marked_as_user_mentioned_is_flagged(plan_data):
    plan_data["provision_leads"][0]["origin"] = "mentioned_by_user"  # RERA s.18, not in query
    problems = find_semantic_problems(ResearchPlan.model_validate(plan_data))
    assert len(problems) == 1 and "does not name it" in problems[0]


def test_user_abbreviation_is_not_falsely_flagged(plan_data):
    """'RERA section 18' doesn't contain the Act's full name; don't complain."""
    plan_data["original_query"] = "Under RERA section 18 can I get a refund?"
    plan_data["provision_leads"][0]["origin"] = "mentioned_by_user"
    assert find_semantic_problems(ResearchPlan.model_validate(plan_data)) == []


def test_matching_uses_whole_words():
    """'really' must not count as the RERA keyword 'real'; '118' is not '18'."""
    assert not _has_word("real", "i really want my money")
    assert not _has_word("18", "flat no. 118")
    assert _has_word("18", "under section 18, can i")


def _unknown_jurisdiction(plan_data):
    plan_data["jurisdiction"] = "Unknown"
    plan_data["jurisdiction_basis"] = "unknown"
    plan_data["jurisdiction_reason"] = "No place or law is mentioned."


def test_unknown_jurisdiction_with_leads_needs_explicit_assumption(plan_data):
    _unknown_jurisdiction(plan_data)
    plan_data["assumptions"] = ["The employee signed a contract."]
    problems = find_semantic_problems(ResearchPlan.model_validate(plan_data))
    assert len(problems) == 1 and "Jurisdiction is Unknown" in problems[0]


def test_unknown_jurisdiction_with_stated_assumption_passes(plan_data):
    _unknown_jurisdiction(plan_data)
    plan_data["assumptions"] = ["Assumed Indian law applies because the user asked an Indian legal assistant."]
    assert find_semantic_problems(ResearchPlan.model_validate(plan_data)) == []


def test_guardrail_accepts_clean_plan(plan_data):
    output = _output(ResearchPlan.model_validate(plan_data))
    ok, result = research_plan_guardrail(output)
    assert ok is True and result is output


def test_guardrail_returns_feedback_on_problem(plan_data):
    plan_data["provision_leads"][0]["origin"] = "mentioned_by_user"
    ok, feedback = research_plan_guardrail(_output(ResearchPlan.model_validate(plan_data)))
    assert ok is False and feedback.startswith("Fix these problems")


def test_guardrail_rejects_non_plan_output():
    ok, feedback = research_plan_guardrail(TaskOutput(description="t", raw="hello", agent="t"))
    assert ok is False and "not a valid ResearchPlan" in feedback


@pytest.mark.parametrize("query,cited", [
    ("Explain Section 73 of the Contract Act", {"73"}),
    ("ss. 73 and 74, and u/s 18(1) of RERA", {"73", "74", "18"}),
    ("Sections 18(1)(a), 19 & sec. 25f", {"18", "19", "25F"}),
    ("possession is 18 months late and I paid 73 lakh", set()),
    ("the builder's 18 flats, flat no. 73", set()),
    ("under section 18 and 24 months of delay", {"18"}),
])
def test_only_numbers_cited_as_sections_count(query, cited):
    assert sections_cited(query) == cited


def _explicit(plan_data, query, *leads):
    plan_data["original_query"], plan_data["provision_leads"] = query, list(leads)
    plan = ResearchPlan.model_validate(plan_data)
    return [plan.provision_leads[i].reference for i in sorted(user_explicit_leads(plan))]


def test_user_explicit_needs_a_citation_in_the_query(plan_data):
    ica, rera = "Indian Contract Act, 1872", "Real Estate (Regulation and Development) Act, 2016"
    # named and labelled; only the Act named; abbreviation + label
    assert _explicit(plan_data, S74_QUERY, _lead(ica, "74", "mentioned_by_user")) == [f"{ica}, s. 74"]
    assert _explicit(plan_data, f"Refund under the {rera}?", _lead(rera, "18", "mentioned_by_user")) == []
    assert _explicit(plan_data, "Refund under RERA section 18?", _lead(rera, "18", "mentioned_by_user")) == [f"{rera}, s. 18"]
    # the same number suggested for another Act is not the user's
    both = _lead(ica, "74", "mentioned_by_user"), _lead(rera, "74", "analyst_suggestion")
    assert _explicit(plan_data, S74_QUERY + f" And the {rera}?", *both) == [f"{ica}, s. 74"]
    # a mislabelled suggestion the user did name in full still counts
    assert _explicit(plan_data, S74_QUERY, _lead(ica, "74", "analyst_suggestion")) == [f"{ica}, s. 74"]
