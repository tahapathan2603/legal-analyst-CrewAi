"""Deterministic statute retrieval: the lookup queue and what each lookup returned.

Built and run by code (src/tasks/retrieval_queue.py), not by the Legal
Researcher: the model only analyses the results. Every queued lookup keeps its
provenance, and every lead that was not looked up keeps the reason.
"""

from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.discovery import ActReplacement, ScheduleNotice
from src.schemas.statute import StatuteRetrievalResult

MAX_RETRIEVALS = 5

LookupOrigin = Literal[
    "user_explicit",         # the user's query cites this section (checked by code): guaranteed priority
    "analyst_suggestion",    # the Query Analyst recalled it: a candidate, not guaranteed
    "india_code_discovery",  # India Code search found it: a candidate
    "section_picker",        # the model chose it from the Act's contents list
    "schedule_match",        # an entry of an Act's Schedule, picked by shared words
]

# How each origin is explained, wherever it is shown (Task 2, findings, diagnostics).
# The model never writes this: it is always looked up from the origin code decided.
PROVENANCE_EXPLANATIONS = {
    "user_explicit": "Explicitly identified in the user's query.",
    "analyst_suggestion": "Suggested by the query analyst.",
    "india_code_discovery": "Identified through India Code section discovery.",
    "section_picker": "Chosen by the model from the Act's own list of sections.",
    "schedule_match": "Picked from the Act's Schedule because it shares words with the question.",
    "plan_lead": "An Act named in the research plan without a section number.",
    "other": "Not part of the research plan or of discovery.",
}


class QueuedLookup(BaseModel):
    position: int = Field(ge=1, description="Order of retrieval: user-explicit sections, then one "
                          "candidate per Act, then further candidates.")
    act_name: str = Field(description="Act name passed to statute retrieval.")
    section: str = Field(description="Section passed to statute retrieval.")
    origin: LookupOrigin
    lead_act: str | None = Field(default=None, description="The Act-only plan lead, for a discovered section.")
    act_id: str | None = Field(default=None, description="India Code act_id, when already known (discovery).")
    discovery_rank: int | None = None
    analyst_suggested: bool = Field(default=False, description="The Query Analyst suggested this section too "
                                    "(with origin india_code_discovery: found by both).")
    suggestion_check: Literal["consistent", "mismatch", "unknown"] | None = Field(
        default=None, description="For a section both suggested and discovered: whether the analyst's reason "
        "agrees with India Code's title and snippet (src/tasks/section_check.py). A mismatch loses the "
        "combined-support priority.")
    user_named_act: bool = Field(default=False, description="The user's query names this Act (checked by code); "
                                 "Acts the analyst added on its own rank after it.")
    priority: str = Field(default="", description="Why it was queued where it was, in code's words.")


class SkippedLookup(BaseModel):
    act_name: str
    section: str
    origin: LookupOrigin
    reason: str


class RetrievalQueue(BaseModel):
    lookups: list[QueuedLookup] = Field(default_factory=list)
    skipped: list[SkippedLookup] = Field(default_factory=list)
    max_lookups: int = Field(ge=0)


class LookupOutcome(BaseModel):
    lookup: QueuedLookup
    result: StatuteRetrievalResult | None = Field(description="None only if the tool itself failed.")
    error: str | None = Field(default=None, description="Unexpected tool error, if any.")
    duplicate_of: int | None = Field(
        default=None, description="Position of an earlier lookup that returned the same India Code section."
    )


class PickedSection(BaseModel):
    pick_id: str
    act_name: str
    section: str
    question_ids: list[str]
    level: Literal["core", "supporting"]


class PickerRecord(BaseModel):
    """What the model was offered and what it chose (src/tasks/section_picker.py)."""

    offered: dict[str, int] = Field(default_factory=dict, description="Act -> sections and Schedule entries listed.")
    shortened: dict[str, int] = Field(default_factory=dict, description="Acts too long to list whole -> sections they have.")
    picked: list[PickedSection] = Field(default_factory=list, description="In reading order, before the limit is applied.")
    not_on_the_list: list[str] = Field(default_factory=list, description="Ids the model made up. Dropped.")
    unread_acts: dict[str, str] = Field(default_factory=dict, description="Act of the plan -> why it was not offered.")
    replacements: list[ActReplacement] = Field(default_factory=list)


class RetrievalRun(BaseModel):
    queue: RetrievalQueue
    outcomes: list[LookupOutcome] = Field(default_factory=list)
    schedules: list[ScheduleNotice] = Field(default_factory=list, description="Schedules of the plan's Acts, "
                                            "and what was done with each.")
    picker: PickerRecord | None = Field(default=None, description="Set if the sections were chosen from contents lists.")

    @property
    def results(self) -> list[StatuteRetrievalResult]:
        """One result per distinct lookup, in retrieval order (failures included)."""
        return [o.result for o in self.outcomes if o.result is not None and o.duplicate_of is None]

    @property
    def lookups_made(self) -> int:
        """Sections looked up. Schedule entries come from the store and use no lookup."""
        return sum(o.result is None or o.result.source_type != "schedule" for o in self.outcomes)
