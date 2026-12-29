"""Which sections were read, why, and what was left out.

Built by code (src/tasks/section_picker.py) from the sections the user named and those
chosen from the Acts' own contents lists. Every section read keeps its provenance, and
every one that was not read keeps the reason.
"""

from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.statute import StatuteRetrievalResult

LookupOrigin = Literal[
    "user_explicit",   # the user's query cites this section (checked by code): always read
    "section_picker",  # the model chose it from the Act's contents list
    "word_match",      # code chose it by shared words: the model could not choose, or passed it over
]

# How each origin is explained, wherever it is shown (findings, diagnostics).
# The model never writes this: it is always looked up from the origin code decided.
PROVENANCE_EXPLANATIONS = {
    "user_explicit": "Explicitly identified in the user's query.",
    "section_picker": "Chosen by the model from the Act's own list of sections.",
    "word_match": "Taken from the Act's own list of sections because it shares words with the question.",
    "plan_lead": "An Act named in the research plan without a section number.",
    "other": "Not part of the research plan or of the sections chosen.",
}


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


class QueuedLookup(BaseModel):
    position: int = Field(ge=1, description="Reading order: the user's sections, then the chosen ones.")
    act_name: str
    section: str
    origin: LookupOrigin
    act_id: str | None = None
    priority: str = Field(default="", description="Why it was read, in code's words.")


class SkippedLookup(BaseModel):
    act_name: str
    section: str
    origin: LookupOrigin
    reason: str


class RetrievalQueue(BaseModel):
    lookups: list[QueuedLookup] = Field(default_factory=list)
    skipped: list[SkippedLookup] = Field(default_factory=list)
    max_lookups: int = Field(ge=0, description="Of the sections named and picked. A few more may be added by words.")


class LookupOutcome(BaseModel):
    lookup: QueuedLookup
    result: StatuteRetrievalResult


class PickedSection(BaseModel):
    pick_id: str
    act_name: str
    section: str
    question_ids: list[str]
    level: Literal["core", "supporting"]


class PickerRecord(BaseModel):
    """What was offered and what was chosen (src/tasks/section_picker.py)."""

    offered: dict[str, int] = Field(default_factory=dict, description="Act -> sections and Schedule entries listed.")
    shortened: dict[str, int] = Field(default_factory=dict, description="Acts too long to list whole -> sections they have.")
    picked: list[PickedSection] = Field(default_factory=list, description="In reading order, before the limit is applied.")
    added: list[PickedSection] = Field(default_factory=list, description="Read besides the model's choice, because "
                                       "they share the most words with the questions.")
    not_on_the_list: list[str] = Field(default_factory=list, description="Ids the model made up. Dropped.")
    unread_acts: dict[str, str] = Field(default_factory=dict, description="Act of the plan -> why it was not offered.")
    replacements: list[ActReplacement] = Field(default_factory=list)
    chosen_by: Literal["model", "words"] = Field(default="model", description="words: the model could not choose, so code "
                                                 "took the sections sharing the most words with the questions.")
    problem: str = Field(default="", description="Why the model could not choose, or why nothing could be offered.")


class RetrievalRun(BaseModel):
    queue: RetrievalQueue
    outcomes: list[LookupOutcome] = Field(default_factory=list)
    schedules: list[ScheduleNotice] = Field(default_factory=list, description="Schedules of the plan's Acts, "
                                            "and what was done with each.")
    picker: PickerRecord = Field(default_factory=PickerRecord)

    @property
    def results(self) -> list[StatuteRetrievalResult]:
        return [o.result for o in self.outcomes]

    @property
    def lookups_made(self) -> int:
        """Sections read, without Schedule entries."""
        return sum(o.result.source_type != "schedule" for o in self.outcomes)
