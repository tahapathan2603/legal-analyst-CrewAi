"""Contracts for legal source discovery: finding candidate sections of a central
Act on India Code from keywords, when only the Act's name is known.

A candidate is a pointer, not evidence:
  * its section number comes from an India Code search result, never from an LLM;
  * origin is always "india_code_search" and verification_status "unverified";
  * the snippet only explains why it was found. Findings still need the section
    retrieved with statute_retrieval and checked by the evidence guardrail.

These models are built by code (not sent to an LLM). Validation is strict, so
incomplete or inconsistent discovery data is rejected rather than passed on.
"""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, Field, StringConstraints, model_validator

DiscoveryStatus = Literal[
    "candidates_found",    # the Act was found and its sections matched the terms
    "no_candidates",       # the Act was found, but no section matched
    "invalid_input",       # unusable Act name or terms, or India Code rejected the query (HTTP 422)
    "act_not_found",       # no central Act on India Code has this name
    "ambiguous",           # several central Acts match the name; refused to guess
    "source_unavailable",  # network error, timeout or HTTP error from India Code
    "malformed_response",  # India Code answered, but not in the expected shape
]

MAX_TERMS = 8
MAX_CANDIDATES = 5
SNIPPET_MAX_CHARS = 300
ITEM_URL_PATTERN = r"^https://indiacode\.gov\.in/server/api/core/items/[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$"


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value.strip()


NonBlankStr = Annotated[str, AfterValidator(_not_blank)]
# Already sanitised for India Code's query syntax: lowercase letters and digits
# only, so user text can never inject quotes, brackets, colons or operators.
SearchTerm = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]{2,40}$")]
SectionNumber = Annotated[str, StringConstraints(pattern=r"^\d+[A-Za-z]{0,3}$")]


def _unique(values: list[str], what: str) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError(f"{what} must not repeat")
    return values


class DiscoveryRequest(BaseModel):
    """Find candidate sections of one Act. Built by code from the research plan."""

    act_name: NonBlankStr = Field(max_length=200, description="An Act-only lead from the plan.")
    terms: list[SearchTerm] = Field(min_length=1, max_length=MAX_TERMS)
    question_ids: list[NonBlankStr] = Field(default_factory=list, description="Plan questions it serves.")
    max_candidates: int = Field(default=2, ge=1, le=MAX_CANDIDATES)

    @model_validator(mode="after")
    def check_unique(self) -> "DiscoveryRequest":
        _unique(self.terms, "terms")
        _unique(self.question_ids, "question_ids")
        return self


class ProvisionCandidate(BaseModel):
    """One section India Code's search returned for the request."""

    act_name: NonBlankStr = Field(description="Act name as India Code records it.")
    act_id: NonBlankStr
    section_number: SectionNumber
    section_title: str | None
    rank: int = Field(ge=1, description="1 = first in India Code's relevance order.")
    matched_terms: list[SearchTerm] = Field(
        description="Request terms found in the section's title or text (may be empty if "
        "India Code matched a stemmed form only)."
    )
    title_match: bool = Field(description="True if a matched term is in the section title.")
    snippet: NonBlankStr = Field(
        max_length=SNIPPET_MAX_CHARS,
        description="Verbatim extract of the section text around a match. Not evidence.",
    )
    source_url: Annotated[str, StringConstraints(pattern=ITEM_URL_PATTERN)] = Field(
        description="India Code API record the candidate came from."
    )
    origin: Literal["india_code_search"] = "india_code_search"
    verification_status: Literal["unverified"] = "unverified"

    @model_validator(mode="after")
    def check_consistency(self) -> "ProvisionCandidate":
        _unique(self.matched_terms, "matched_terms")
        if self.title_match and not (self.section_title or "").strip():
            raise ValueError("title_match requires a section_title")
        return self


class DiscoveryResult(BaseModel):
    """What discovery returns, on success and on every kind of failure."""

    requested_act: str = Field(description="The Act name as given, even if invalid.")
    request: DiscoveryRequest | None = Field(
        description="The validated request; None only if the input itself was unusable."
    )
    discovery_status: DiscoveryStatus
    query_sent: str | None = Field(
        description="The section search sent to India Code, for audit; None if discovery "
        "stopped before searching sections."
    )
    act_name: str | None = Field(description="The Act's title on India Code, once found.")
    act_id: str | None
    candidates: list[ProvisionCandidate] = Field(default_factory=list)
    verification_status: Literal["unverified"] = "unverified"
    message: NonBlankStr
    limitations: list[str] = Field(default_factory=list)
    discovered_at: datetime

    @model_validator(mode="after")
    def check_consistency(self) -> "DiscoveryResult":
        status = self.discovery_status
        if self.discovered_at.tzinfo is None:
            raise ValueError("discovered_at must be timezone-aware")
        if self.request is None and status != "invalid_input":
            raise ValueError("only an invalid_input result may lack a validated request")

        if status in ("candidates_found", "no_candidates"):
            if not self.act_id or not self.query_sent:
                raise ValueError(f"{status} requires the act_id and the query_sent")
        if status in ("act_not_found", "ambiguous") and (self.act_id or self.query_sent):
            raise ValueError(f"{status} means no single Act was found, so no act_id or section query")

        if status != "candidates_found":
            if self.candidates:
                raise ValueError(f"{status} must not carry candidates")
            return self

        limit = self.request.max_candidates
        if not 1 <= len(self.candidates) <= limit:
            raise ValueError(f"candidates_found needs 1 to {limit} candidates")
        ranks = [c.rank for c in self.candidates]
        if ranks != sorted(set(ranks)):
            raise ValueError("candidate ranks must be unique and in ascending order")
        _unique([c.section_number.upper() for c in self.candidates], "candidate sections")
        allowed_terms = set(self.request.terms)
        for c in self.candidates:
            if c.act_id != self.act_id:
                raise ValueError(f"candidate s.{c.section_number} belongs to another Act ({c.act_id})")
            if not set(c.matched_terms) <= allowed_terms:
                raise ValueError(f"candidate s.{c.section_number} matched terms that were not requested")
        return self


# --- One research run's discovery (Phase 7, step 4) -------------------------------


class DiscoveredProvision(BaseModel):
    """A candidate chosen for retrieval, with the plan lead it was found for.

    Built by code from a DiscoveryResult, never by an LLM, so its provenance
    (India Code search, rank, matched terms, item URL) cannot be invented.
    """

    lead_act: NonBlankStr = Field(description="The Act-only plan lead this was discovered for.")
    question_ids: list[NonBlankStr] = Field(default_factory=list)
    candidate: ProvisionCandidate
    replaces: str | None = Field(default=None, description="The plan's Act, if this section is from the Act that "
                                 "repealed it (lead_act is then the newer Act).")


class ActReplacement(BaseModel):
    """A central Act whose "Repeal and savings" section lists an Act of the plan as
    repealed. Found by code on India Code (src/tools/india_code_index.py)."""

    old_act: str
    new_act: str
    new_act_id: str
    repeal_section: str
    source_url: str


class ScheduleNotice(BaseModel):
    """An Act has a Schedule on India Code, and what was done with its text."""

    act_name: str
    act_id: str
    title: str
    source_url: str = Field(description="The official PDF, or India Code's record if there is none.")
    outcome: Literal["shown", "none_matched", "not_read", "unavailable"] = Field(
        default="not_read", description="shown: some entries were given to the researcher; none_matched: read, but no "
        "entry shares enough words with the plan; not_read: no text, or a layout the program cannot split safely.")
    entry_word: str = ""  # "article" or "item"
    entries: int = 0
    shown: list[int] = Field(default_factory=list)
    chosen_by: Literal["words", "model"] = "words"
    note: str = ""


class SuggestedTitle(BaseModel):
    """An analyst-suggested section compared, before any lookup, with its official title."""

    act_name: str
    section: str
    title: str | None = Field(description="None if the Act has no such section.")
    outcome: Literal["verified", "weak", "mismatch", "no_such_section"] = Field(
        description="verified: the title agrees with the analyst's reason (words, not law); weak: one shared word, or "
        "nothing to compare; mismatch: no shared word.")


class CandidateDecision(BaseModel):
    """Why a discovered candidate was offered to the retrieval queue or held back."""

    section_number: str
    rank: int = Field(ge=1)
    retained: bool
    reason: NonBlankStr


class LeadDiscovery(BaseModel):
    """What happened for one Act-only plan lead."""

    lead_act: NonBlankStr
    terms: list[str] = Field(description="Search terms generated from the plan (may be invalid).")
    result: DiscoveryResult | None = Field(description="None when discovery was skipped.")
    skipped_reason: str | None = None
    selected_sections: list[str] = Field(
        default_factory=list, description="Candidates offered to the retrieval queue after filtering and deduplication."
    )
    decisions: list[CandidateDecision] = Field(
        default_factory=list, description="The relevance decision for every candidate India Code returned."
    )

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        if (self.result is None) == (self.skipped_reason is None):
            raise ValueError("give either a result or a skipped_reason")
        return self


class PlanDiscovery(BaseModel):
    """Discovery for a whole research plan: per-lead outcomes and the
    provisions offered to the retrieval queue, in discovery order. The queue
    (src/tasks/retrieval_queue.py) shares out the lookups and records the rest."""

    leads: list[LeadDiscovery] = Field(default_factory=list)
    provisions: list[DiscoveredProvision] = Field(default_factory=list)
    explicit_lookups: int = Field(ge=0, description="Distinct sections the user named (looked up first).")
    lookup_budget: int = Field(ge=0)
    suggested_titles: list[SuggestedTitle] = Field(default_factory=list)
    replacements: list[ActReplacement] = Field(
        default_factory=list, description="For Acts India Code does not list: every Act that says it repealed them. "
        "Followed only when there is exactly one.")
    index_errors: list[str] = Field(default_factory=list, description="India Code checks that could not be made.")
