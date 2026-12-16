"""Structural validation: what Pydantic accepts and rejects."""

import pytest
from pydantic import ValidationError

from src.schemas.research_plan import ResearchPlan


def test_valid_plan_parses(plan_data):
    plan = ResearchPlan.model_validate(plan_data)
    assert plan.provision_leads[0].reference == (
        "Real Estate (Regulation and Development) Act, 2016, s. 18"
    )


def test_round_trip_through_json(plan_data):
    """What one component writes, the next can read back identically."""
    plan = ResearchPlan.model_validate(plan_data)
    assert ResearchPlan.model_validate_json(plan.model_dump_json()) == plan


def test_missing_field_rejected(plan_data):
    del plan_data["information_gaps"]
    with pytest.raises(ValidationError, match="information_gaps"):
        ResearchPlan.model_validate(plan_data)


def test_wrong_type_rejected(plan_data):
    plan_data["legal_issues"] = "contract breach"
    with pytest.raises(ValidationError, match="legal_issues"):
        ResearchPlan.model_validate(plan_data)


def test_value_outside_enum_rejected(plan_data):
    plan_data["research_questions"][0]["priority"] = "urgent"
    with pytest.raises(ValidationError, match="priority"):
        ResearchPlan.model_validate(plan_data)


def test_empty_research_questions_rejected(plan_data):
    plan_data["research_questions"] = []
    with pytest.raises(ValidationError, match="research_questions must not be empty"):
        ResearchPlan.model_validate(plan_data)


def test_blank_question_text_rejected(plan_data):
    plan_data["research_questions"][0]["question"] = "   "
    with pytest.raises(ValidationError, match="must not be blank"):
        ResearchPlan.model_validate(plan_data)


def test_question_linked_to_unknown_issue_rejected(plan_data):
    plan_data["research_questions"][0]["related_issue_ids"] = ["I9"]
    with pytest.raises(ValidationError, match="unknown issues"):
        ResearchPlan.model_validate(plan_data)


def test_question_without_issue_link_rejected(plan_data):
    plan_data["research_questions"][0]["related_issue_ids"] = []
    with pytest.raises(ValidationError, match="not linked to any issue"):
        ResearchPlan.model_validate(plan_data)


def test_duplicate_issue_ids_rejected(plan_data):
    plan_data["legal_issues"][1]["issue_id"] = "I1"
    with pytest.raises(ValidationError, match="duplicate issue_id"):
        ResearchPlan.model_validate(plan_data)


@pytest.mark.parametrize(
    ("jurisdiction", "basis"),
    [("India", "unknown"), ("Unknown", "inferred_from_query")],
)
def test_jurisdiction_inconsistent_with_basis_rejected(plan_data, jurisdiction, basis):
    plan_data["jurisdiction"] = jurisdiction
    plan_data["jurisdiction_basis"] = basis
    with pytest.raises(ValidationError, match="inconsistent"):
        ResearchPlan.model_validate(plan_data)


def test_lead_cannot_claim_to_be_verified(plan_data):
    plan_data["provision_leads"][0]["verification_status"] = "verified"
    with pytest.raises(ValidationError, match="verification_status"):
        ResearchPlan.model_validate(plan_data)


def test_act_only_lead_allowed(plan_data):
    plan_data["provision_leads"][1]["section"] = None
    plan = ResearchPlan.model_validate(plan_data)
    assert plan.provision_leads[1].reference == "Indian Contract Act, 1872"
