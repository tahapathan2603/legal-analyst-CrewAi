"""Structured output of the Legal Researcher.

Design rule: retrieved statutory text and the researcher's interpretation are
kept in separate fields. A Finding pairs an interpretation (`statement`) with a
verbatim quote (`supporting_excerpt`) from a section the tool retrieved, so
every claim can be traced back to official text and its source_url.

All fields are required (strict structured output, as in Phase 3). The
consistency rules (quotes really come from retrieved text, every plan question
is covered, ...) live in src/guardrails/research_findings.py, because they
need the plan and the actual retrieval results, and because a guardrail can
tell the model what to fix.
"""

from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.statute import RetrievalStatus

QuestionStatus = Literal["answered", "partially_answered", "unanswered"]

# One flat Literal (Python flattens the nested one), so the JSON schema is a
# single "enum". Written as `RetrievalStatus | Literal["not_attempted"]` it
# became anyOf[enum, const], which Groq's structured-output validator
# mishandles: it rejected "retrieved" with "value must be 'not_attempted'".
ProvisionStatus = Literal[RetrievalStatus, "not_attempted"]


class ProvisionResult(BaseModel):
    """One statutory lead and what happened when the researcher looked it up."""

    act_name: str = Field(description="Act name exactly as passed to statute_retrieval.")
    section: str = Field(description="Section number exactly as passed to statute_retrieval.")
    from_plan: bool = Field(description="True if this was one of the plan's provision leads.")
    retrieval_status: ProvisionStatus = Field(
        description="Copied from the retrieved material, or 'not_attempted' if it was not looked up."
    )
    text_complete: bool = Field(
        description=(
            "true only if you were shown the whole section text; false if the text was "
            "marked INCOMPLETE, or if nothing was retrieved."
        )
    )
    verification_status: Literal["unverified"] = Field(
        description="Always 'unverified': retrieval is not legal verification."
    )
    source_url: str | None = Field(description="Copied exactly from the retrieved material; null if none.")
    section_title: str | None = Field(description="Copied from the retrieved material; null if none.")
    note: str = Field(
        description="Why it was retrieved, the tool's failure message, or why it was not attempted."
    )


class Finding(BaseModel):
    statement: str = Field(
        description="Your interpretation: what the quoted text establishes for this question."
    )
    act_name: str = Field(description="Act of the retrieved section being quoted.")
    section: str = Field(description="Section number being quoted.")
    supporting_excerpt: str = Field(
        description=(
            "An exact, verbatim quote from that section's retrieved text: the shortest "
            "unbroken passage that supports the statement (usually one sentence)."
        )
    )


class QuestionResult(BaseModel):
    question_id: str
    question: str
    related_issue_ids: list[str]
    status: QuestionStatus
    findings: list[Finding] = Field(description="Empty if unanswered.")
    unanswered_reason: str | None = Field(
        description=(
            "REQUIRED when status is partially_answered or unanswered: which part of the "
            "question the retrieved text does not answer, and why (e.g. needs case law, "
            "rules or a section that was not retrieved). null only when status is answered."
        )
    )


class ResearchFindings(BaseModel):
    original_query: str
    question_results: list[QuestionResult] = Field(
        description="Exactly one entry per research question in the plan."
    )
    provisions: list[ProvisionResult] = Field(
        description="Every provision you looked up, plus plan leads you did not attempt."
    )
    limitations: list[str]
