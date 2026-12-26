"""Structured output of the Legal Query Analyst: a research plan.

Two layers of validation live here:

1. The JSON schema (types, Literal choices, descriptions). CrewAI sends it to
   the LLM as a *strict* response_format, so generation is constrained to this
   shape. Strict mode requires every property, so no field has a default;
   "nothing to report" is an empty list and "no section" is null.

2. Python validators (AfterValidator / @model_validator). These are NOT sent
   to the LLM; Pydantic runs them after the JSON arrives. A failure here makes
   CrewAI retry the LLM call *without* telling the model what was wrong, so
   they guard only structural rules a capable model rarely breaks.
   Semantic checks that benefit from feedback live in the task guardrail
   (src/guardrails/research_plan.py).
"""

from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, model_validator

# Literal types become JSON-schema enums: the model can only pick these values.
SourceType = Literal[
    "statute",
    "case_law",
    "regulation_or_rules",
    "government_notification",
    "secondary_commentary",
]
Priority = Literal["high", "medium", "low"]
JurisdictionBasis = Literal["stated_by_user", "inferred_from_query", "unknown"]
LeadOrigin = Literal["mentioned_by_user", "analyst_suggestion"]
Confidence = Literal["high", "medium", "low"]
FactSufficiency = Literal["sufficient", "partially_sufficient", "insufficient"]
MAX_CLARIFICATION_QUESTIONS = 3


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value.strip()


# A reusable "non-empty text" type. The AfterValidator runs in Python after
# parsing; the JSON schema sent to the LLM still just says "string".
NonBlankStr = Annotated[str, AfterValidator(_not_blank)]


class LegalIssue(BaseModel):
    issue_id: NonBlankStr = Field(description="Short unique id such as 'I1', 'I2'.")
    issue: NonBlankStr = Field(description="The legal issue, phrased as a question.")
    why_it_matters: str = Field(
        description="Why resolving this issue is needed to answer the query."
    )


def _null_if_no_section(value: Any) -> Any:
    """The model sometimes writes the word "null" where it means no section."""
    if isinstance(value, str) and value.strip().lower() in ("", "null", "none", "n/a"):
        return None
    return value


class ProvisionLead(BaseModel):
    """A statutory reference recalled from model knowledge.

    Always an UNVERIFIED research lead: it tells the researcher where to look,
    not what the law says. Verification happens in later components.
    """

    act: NonBlankStr = Field(
        description="Full name and year of the Act, e.g. 'Indian Contract Act, 1872'."
    )
    section: Annotated[str | None, BeforeValidator(_null_if_no_section)] = Field(
        description=(
            "Section number such as '74' or '18(1)', or null if only the Act "
            "is suggested. Recalled from memory, so it may be wrong."
        )
    )
    origin: LeadOrigin = Field(
        description=(
            "'mentioned_by_user' only if the user's query names this Act or "
            "section; otherwise 'analyst_suggestion'."
        )
    )
    verification_status: Literal["unverified"] = Field(
        description=(
            "Always 'unverified': this reference has not been checked against "
            "an official source."
        )
    )
    confidence: Confidence = Field(
        description=(
            "Your confidence that this Act/section exists and is relevant. "
            "This is a recall estimate, NOT a verification."
        )
    )
    reason: str = Field(description="Why this provision may be relevant.")

    @property
    def reference(self) -> str:
        return f"{self.act}, s. {self.section}" if self.section else self.act


class ResearchQuestion(BaseModel):
    question_id: NonBlankStr = Field(description="Short unique id such as 'Q1', 'Q2'.")
    question: NonBlankStr = Field(description="A specific, researchable question.")
    related_issue_ids: list[str] = Field(
        description="issue_id values from legal_issues this question helps resolve."
    )
    priority: Priority
    source_types: list[SourceType] = Field(
        description="Kinds of sources most likely to answer this question."
    )


class ResearchPlan(BaseModel):
    original_query: str = Field(description="The user's query, copied verbatim.")
    jurisdiction: str = Field(
        description="e.g. 'India'. Use exactly 'Unknown' when not stated or clearly implied."
    )
    jurisdiction_basis: JurisdictionBasis
    jurisdiction_reason: str = Field(
        description="One sentence: what in the query determines the jurisdiction, or why it is unknown."
    )
    areas_of_law: list[str] = Field(description="e.g. 'Contract law', 'Tenancy law'.")
    facts_provided: list[str] = Field(
        description="Facts the user explicitly stated. Nothing inferred."
    )
    assumptions: list[str] = Field(
        description=(
            "Everything you assumed that the user did not state, including the "
            "jurisdiction you planned for if it was not stated."
        )
    )
    information_gaps: list[str] = Field(
        description="Missing facts or clarifications that could change the answer."
    )
    fact_sufficiency: FactSufficiency = Field(
        description=(
            "sufficient: the law to research is clear. partially_sufficient: it is clear, but missing facts "
            "could change the answer. insufficient: so little is stated that you cannot tell which area of "
            "law or which Acts to research."
        )
    )
    clarification_questions: list[str] = Field(
        description=(
            "At most 3 short questions to the user, most important first, whose answers would change what "
            "to research. Required if insufficient; empty if sufficient."
        )
    )
    legal_issues: list[LegalIssue]
    key_concepts: list[str] = Field(
        description="Legal doctrines or concepts to research, e.g. 'liquidated damages'."
    )
    provision_leads: list[ProvisionLead] = Field(
        description="Unverified statutory leads for the researcher to check."
    )
    research_questions: list[ResearchQuestion]

    @model_validator(mode="before")
    @classmethod
    def accept_older_plans(cls, data: Any) -> Any:
        """Plans saved before these two fields existed still load. The schema sent to
        the model keeps both required."""
        if isinstance(data, dict):
            gaps = data.get("information_gaps")
            data = {"fact_sufficiency": "partially_sufficient" if gaps else "sufficient",
                    "clarification_questions": []} | data
        return data

    @model_validator(mode="after")
    def check_structure(self) -> Self:
        if not self.legal_issues:
            raise ValueError("legal_issues must not be empty")
        if not self.research_questions:
            raise ValueError("research_questions must not be empty")

        issue_ids = [i.issue_id for i in self.legal_issues]
        if len(issue_ids) != len(set(issue_ids)):
            raise ValueError(f"duplicate issue_id values: {issue_ids}")
        question_ids = [q.question_id for q in self.research_questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError(f"duplicate question_id values: {question_ids}")

        for q in self.research_questions:
            if not q.related_issue_ids:
                raise ValueError(f"{q.question_id} is not linked to any issue")
            unknown = set(q.related_issue_ids) - set(issue_ids)
            if unknown:
                raise ValueError(f"{q.question_id} links to unknown issues {sorted(unknown)}")

        is_unknown = self.jurisdiction.strip().lower() == "unknown"
        if is_unknown != (self.jurisdiction_basis == "unknown"):
            raise ValueError(
                f"jurisdiction {self.jurisdiction!r} is inconsistent with "
                f"jurisdiction_basis {self.jurisdiction_basis!r}"
            )
        return self
