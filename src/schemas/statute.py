"""Input and output contracts for statute retrieval.

Three ideas are kept separate in the result:
  retrieval_status   - did we obtain the section's text? ("retrieved" or why not)
  source_identified  - did we locate the Act's official record on India Code?
  verification_status - has the legal content been checked? Always "unverified"
                        here: a successful HTTP request proves where the text came
                        from, not that it is current, complete or correctly applied.
"""

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RetrievalStatus = Literal[
    "retrieved",           # section text obtained from India Code
    "invalid_input",       # act or section unusable before any request was made
    "act_not_found",       # no central Act on India Code matches the name
    "section_not_found",   # Act found, but it has no such section
    "ambiguous",           # more than one record matched; refused to guess
    "source_unavailable",  # network error, timeout or HTTP error from India Code
    "malformed_response",  # India Code answered, but not in the expected shape
]

# "74", "18(1)", "25F", "2(oo)", optionally prefixed "Section"/"Sec."/"s."
_SECTION_PATTERN = re.compile(
    r"^(?:section|sec\.?|s\.)?\s*(?P<base>\d+[A-Za-z]{0,3})\s*(?P<sub>\(.+\))?$",
    re.IGNORECASE,
)


def cite(act: str, section: str) -> str:
    """"Limitation Act, 1963, s. 18" or "Limitation Act, 1963, Schedule, article 19"."""
    return f"{act}, s. {section}" if section[:1].isdigit() else f"{act}, {section}"


class StatuteRetrievalInput(BaseModel):
    """The statutory section to retrieve from India Code."""

    # Note: this docstring and the Field descriptions below are sent to the
    # agent as the tool's argument schema, so they are written for the agent.

    act_name: str = Field(
        description="Full name of a central Indian Act, ideally with its year, e.g. 'Indian Contract Act, 1872'."
    )
    section: str = Field(
        description="Section number, e.g. '74', '25F' or '18(1)'. Whole sections are returned."
    )

    @field_validator("act_name")
    @classmethod
    def act_name_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("act_name must not be blank")
        if len(value) > 200:
            raise ValueError("act_name is too long")
        return value

    @field_validator("section")
    @classmethod
    def section_well_formed(cls, value: str) -> str:
        value = value.strip()
        if not _SECTION_PATTERN.match(value):
            raise ValueError(
                "section must be a section number such as '74', '25F' or '18(1)'"
            )
        return value

    @property
    def section_base(self) -> str:
        """The section number India Code indexes: '18(1)' -> '18', 's. 25f' -> '25F'."""
        return _SECTION_PATTERN.match(self.section).group("base").upper()

    @property
    def subsection(self) -> str | None:
        return _SECTION_PATTERN.match(self.section).group("sub")


class StatuteRetrievalResult(BaseModel):
    """What the tool returns, on success and on every kind of failure."""

    requested_act: str
    requested_section: str
    retrieval_status: RetrievalStatus
    source_identified: bool = Field(
        description="True if the Act's official India Code record was located."
    )
    verification_status: Literal["unverified"] = "unverified"
    message: str = Field(description="Plain-language summary of what happened.")
    source_type: Literal["section", "schedule"] = "section"
    # Set when code or the section picker chose this from the Act's own contents, rather
    # than looking up a section the plan or a search named.
    selected_by: Literal["schedule_match", "section_picker"] | None = None
    for_questions: list[str] = Field(default_factory=list, description="The questions it was picked for.")
    plan_act: str | None = Field(default=None, description="The plan's name for this Act, if this Act replaced it.")

    act_name: str | None = None
    act_id: str | None = None
    section_number: str | None = None
    section_title: str | None = None
    text: str | None = Field(
        default=None,
        description="Statutory text exactly as published, converted from HTML. ^n marks amendment footnote n.",
    )
    footnotes: list[str] = Field(default_factory=list)
    jurisdiction: str | None = Field(default=None, description="India Code's state field, e.g. 'CENTRAL'.")
    source_institution: str | None = None
    source_url: str | None = Field(
        default=None, description="India Code API record the text was retrieved from."
    )
    web_url: str | None = Field(
        default=None, description="Human-viewable India Code page (not fetched by the tool)."
    )
    retrieved_at: datetime | None = None
    limitations: list[str] = Field(default_factory=list)
