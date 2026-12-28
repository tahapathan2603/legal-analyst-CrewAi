"""Structured output of the Legal Researcher.

Two shapes:
  * ResearcherAnswer is what the MODEL returns: statements and the ids of the
    passages that support them (E1, E2, ...). It never copies statutory text,
    URLs or retrieval records, so it cannot get them wrong, and the answer is short.
  * ResearchFindings is the REPORT: code looks the ids up, inserts the verbatim
    passages and the retrieval records, and reviews every finding
    (src/guardrails/findings_review.py).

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

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, model_validator

from src.schemas.retrieval import PROVENANCE_EXPLANATIONS
from src.schemas.statute import RetrievalStatus

QuestionStatus = Literal["answered", "partially_answered", "unanswered"]

# One flat Literal (Python flattens the nested one), so the JSON schema is a
# single "enum". Written as `RetrievalStatus | Literal["not_attempted"]` it
# became anyOf[enum, const], which Groq's structured-output validator
# mishandles: it rejected "retrieved" with "value must be 'not_attempted'".
ProvisionStatus = Literal[RetrievalStatus, "not_attempted"]


# Why a question is not (fully) answered. The model picks one; code words the consequence.
GapType = Literal[
    "none", "not_in_text_shown", "section_not_retrieved", "needs_case_law", "needs_rules_or_notifications", "needs_facts",
]


class AnswerFinding(BaseModel):
    statement: str = Field(description="What the cited passages establish for this question, in your own words.")
    evidence_ids: list[str] = Field(description="Ids of the passages that support the statement, e.g. ['E3'].")
    conditions: list[str] = Field(
        description="Every condition, time limit, proviso and exception in the cited passages on which the statement "
        "depends, one short phrase each. Empty only if they have none.")

    @model_validator(mode="before")
    @classmethod
    def accept_older_answers(cls, data: Any) -> Any:
        """Answers saved before Phase 10.5 still load. The schema sent to the model keeps it required."""
        return {"conditions": []} | data if isinstance(data, dict) else data


class AnswerQuestion(BaseModel):
    question_id: str
    status: QuestionStatus
    findings: list[AnswerFinding] = Field(description="Empty if unanswered.")
    gap_type: GapType = Field(description="Main reason the question is not fully answered; 'none' if answered.")
    gap: str | None = Field(description="One sentence: which part is not answered. null only if answered.")


class ResearcherAnswer(BaseModel):
    """What the Legal Researcher returns (the response_format sent to Groq)."""

    question_results: list[AnswerQuestion] = Field(description="Exactly one entry per research question.")


class ProvisionReport(BaseModel):
    """One statutory lead and what happened when it was looked up, as the
    researcher reports it. Provenance is NOT part of this: code adds it
    (ProvisionResult), so the model cannot misreport where a lead came from
    or why it was or was not looked up."""

    act_name: str = Field(description="Act name exactly as passed to statute_retrieval.")
    section: str = Field(description="Section number exactly as passed to statute_retrieval.")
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


# Where a provision came from. Decided by code from the plan and discovery results.
ProvisionOrigin = Literal["user_explicit", "analyst_suggestion", "india_code_discovery", "section_picker", "schedule_match", "plan_lead",
                          "other"]
# How much of a provision's text the researcher was shown. Decided by code.
EvidenceCoverage = Literal["complete", "partial", "not_retrieved", "not_attempted"]


class ProvisionResult(ProvisionReport):
    """A reported provision plus its provenance, which code derives deterministically
    (src/guardrails/research_findings.py: attach_provenance)."""

    from_plan: bool = Field(description="True if this was one of the plan's provision leads (set by code).")
    origin: ProvisionOrigin | None = Field(
        default=None, description="Where the section came from (set by code); plan_lead is an Act-only lead."
    )
    discovery_rank: int | None = Field(
        default=None, description="India Code's rank, for a discovered provision (set by code)."
    )
    note: str = Field(default="", description="What happened to the lookup, e.g. why it was not made (set by code).")
    # Evidence coverage, set by code from what Task 2 was actually shown, so a
    # complete provision, one shown in part, one not retrieved and one not
    # attempted can never be confused.
    coverage: EvidenceCoverage | None = Field(
        default=None, description="complete: the whole section was shown; partial: only the parts in shown_units; "
        "not_retrieved: no text; not_attempted: never looked up (set by code)."
    )
    shown_units: list[str] = Field(default_factory=list, description="Parts of the section shown (set by code).")
    omitted_units: list[str] = Field(default_factory=list, description="Parts of the section not shown (set by code).")
    footnotes: list[str] = Field(
        default_factory=list, description="India Code's amendment footnotes for the whole section, verbatim; ^n in a "
        "quote refers to footnote n (set by code; not shown to the researcher).")

    @computed_field
    @property
    def provenance(self) -> str | None:
        """Always derived from origin, so the two cannot contradict each other."""
        return PROVENANCE_EXPLANATIONS[self.origin] if self.origin else None


class QuotedPassage(BaseModel):
    """A verbatim, unbroken passage of a retrieved section, inserted by code."""

    evidence_id: str
    act_name: str
    section: str
    part: str = Field(description="Where it is in the section, e.g. 'sub-section (4)'.")
    text: str


class ReviewNote(BaseModel):
    """One thing code noticed about a finding or question. Deterministic checks
    only: none of them says whether the interpretation is legally right."""

    layer: Literal["integrity", "reasoning", "completeness"]
    outcome: Literal["WARNING", "REJECT"]
    code: str
    message: str


class WithheldFinding(BaseModel):
    """A statement the integrity checks refused. Kept for review, not a finding."""

    question_id: str
    statement: str
    evidence_ids: list[str] = Field(default_factory=list)
    reasons: list[str]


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
    further_passages: list[QuotedPassage] = Field(
        default_factory=list, description="Other passages cited for the same statement (inserted by code).")
    evidence_ids: list[str] = Field(default_factory=list)
    source_part: str = Field(default="", description="Which part of the section is quoted (set by code).")
    source_url: str | None = Field(default=None, description="Set by code from the retrieval record.")
    conditions: list[str] = Field(default_factory=list, description="What the statement depends on, in the model's words.")
    notes: list[ReviewNote] = Field(default_factory=list, description="Warnings from the review (set by code).")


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
    gap_type: GapType = "none"
    notes: list[ReviewNote] = Field(default_factory=list, description="From the review (set by code).")


class ResearchFindingsDraft(BaseModel):
    """The report as code assembles it from a ResearcherAnswer, before provenance
    is added. find_evidence_problems checks it against the retrieval records."""

    original_query: str
    question_results: list[QuestionResult] = Field(
        description="Exactly one entry per research question in the plan."
    )
    provisions: list[ProvisionReport] = Field(
        description="Every provision you looked up, plus plan leads you did not attempt."
    )
    limitations: list[str]


class ResearchFindings(BaseModel):
    original_query: str
    question_results: list[QuestionResult] = Field(
        description="Exactly one entry per research question in the plan."
    )
    provisions: list[ProvisionResult] = Field(
        description="Every provision you looked up, plus plan leads you did not attempt."
    )
    limitations: list[str]
    # Set by the review (src/guardrails/findings_review.py).
    outcome: Literal["PASS", "WARNING", "REJECT"] | None = Field(
        default=None, description="Of the deterministic checks only; never a statement that the law is right.")
    withheld: list[WithheldFinding] = Field(default_factory=list)
