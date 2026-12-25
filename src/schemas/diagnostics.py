"""Development diagnostics: the findings step (Task 2) and suggested sections.

Kept apart from ResearchFindings: these records explain how the findings were
produced (or why they were not), for debugging, and are never part of the
legal answer. They hold the model's own output, guardrail feedback and
evidence identifiers (Act, section, source URL), never API keys, settings or
request headers. The user's query is not copied into them.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.schemas.failure import CallRecord


class EvidenceRef(BaseModel):
    """One provision shown to Task 2 (identifiers only, no statutory text)."""

    act_name: str
    section: str
    retrieval_status: str
    source_url: str | None
    text_complete: bool
    origin: str | None = Field(default=None, description="As in ResearchFindings (decided by code).")
    # Evidence coverage (src/tasks/evidence_selection.py): what of the section was shown.
    total_chars: int | None = Field(default=None, description="Length of the section text retrieved.")
    shown_chars: int | None = Field(default=None, description="Length of the statutory text shown to Task 2.")
    shown_units: list[str] = Field(default_factory=list, description="Parts shown, by name, e.g. 'sub-section (4)'.")
    omitted_units: list[str] = Field(default_factory=list, description="Parts not shown, by name.")
    selection_reason: str | None = Field(default=None, description="Why these parts were chosen (code's words).")
    question_ids: list[str] = Field(default_factory=list, description="Plan questions the shown text speaks to.")
    structure_known: bool | None = Field(default=None, description="False if the numbering was not understood.")


class SectionCheck(BaseModel):
    """Does a section the analyst suggested look like what the analyst said it is?
    A word comparison made by code after retrieval; a warning, never a verdict on
    the statutory text (src/tasks/section_check.py)."""

    act_name: str
    section: str
    analyst_reason: str
    section_title: str | None
    outcome: Literal["title_matches", "text_matches", "possible_mismatch", "not_checked"]
    shared_words: list[str] = Field(default_factory=list)
    message: str


class FindingsAttempt(BaseModel):
    """One answer asked of the researcher, with every request it took."""

    attempt: int = Field(ge=1, description="1 = first answer; 2 = the one corrected retry.")
    outcome: Literal["accepted", "partly_accepted", "rejected", "failed"] = Field(
        description="accepted: every finding passed the integrity checks; partly_accepted: some were withheld; "
        "rejected: unreadable, or no finding passed; failed: the request itself failed.")
    estimated_tokens: int = Field(ge=0, description="Estimated prompt size, schema included.")
    text_budget: int = Field(ge=0, description="Characters of statutory text in the request.")
    evidence: list[EvidenceRef] = Field(default_factory=list)
    corrections_sent: list[str] = Field(
        default_factory=list, description="Feedback included in this attempt's request."
    )
    feedback: list[str] = Field(default_factory=list, description="What the checks refused in this attempt.")
    rejected_output: Any = Field(
        default=None, description="The answer, if any of it was refused (parsed JSON, or raw text)."
    )
    calls: list[CallRecord] = Field(default_factory=list, description="The requests made, retries included.")
    error: str | None = None
