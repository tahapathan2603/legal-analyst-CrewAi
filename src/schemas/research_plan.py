"""Structured output of the Legal Query Analyst: a research plan.

Every field is required (no defaults) because the schema is sent to the LLM
as a *strict* JSON schema, and strict mode requires all properties to be
present. "Nothing to report" is expressed as an empty list, not a missing key.
"""

from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal[
    "statute",
    "case_law",
    "regulation_or_rules",
    "government_notification",
    "secondary_commentary",
]


class LegalIssue(BaseModel):
    issue_id: str = Field(description="Short id such as 'I1', 'I2'.")
    issue: str = Field(description="The legal issue, phrased as a question.")
    why_it_matters: str = Field(
        description="Why resolving this issue is needed to answer the query."
    )


class CandidateProvision(BaseModel):
    reference: str = Field(
        description="Statute and section, e.g. 'Indian Contract Act, 1872, s. 74'."
    )
    origin: Literal["mentioned_by_user", "analyst_suggestion"] = Field(
        description="Whether the user named it, or the analyst proposes it as a lead."
    )
    reason: str = Field(description="Why this provision may be relevant.")


class ResearchQuestion(BaseModel):
    question_id: str = Field(description="Short id such as 'Q1', 'Q2'.")
    question: str = Field(description="A specific, researchable question.")
    related_issue_ids: list[str] = Field(
        description="issue_id values from legal_issues this question helps resolve."
    )
    priority: Literal["high", "medium", "low"]
    source_types: list[SourceType] = Field(
        description="Kinds of sources most likely to answer this question."
    )


class ResearchPlan(BaseModel):
    original_query: str = Field(description="The user's query, verbatim.")
    jurisdiction: str = Field(description="e.g. 'India', or 'Unknown'.")
    jurisdiction_basis: Literal["stated_by_user", "inferred", "unknown"]
    areas_of_law: list[str] = Field(description="e.g. 'Contract law', 'Tenancy law'.")
    facts_provided: list[str] = Field(
        description="Facts the user explicitly stated. Nothing inferred."
    )
    assumptions: list[str] = Field(
        description="Assumptions the analyst made that the user did not state."
    )
    information_gaps: list[str] = Field(
        description="Missing facts or clarifications that could change the answer."
    )
    legal_issues: list[LegalIssue]
    key_concepts: list[str] = Field(
        description="Legal doctrines or concepts to research, e.g. 'liquidated damages'."
    )
    candidate_provisions: list[CandidateProvision] = Field(
        description=(
            "Provisions to verify during research. These are unverified leads, "
            "not conclusions. Omit anything you are not confident exists."
        )
    )
    research_questions: list[ResearchQuestion]
