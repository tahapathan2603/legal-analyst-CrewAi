"""What Indian law says about the clauses of a contract (Contract Intelligence, Phase 5).

  LegalInterpretationReport
    issues        the clauses that raise a question of law, and the question. Never an answer
    findings      one for each issue that was researched: law, analysis, what it may mean, what is missing
    not_examined  issues that were found and not researched, with the reason
    limitations   what this report does not cover. Always there

A finding holds the whole chain: clause (Phase 4) -> question -> ResearchFindings of the Legal Research
Engine, unchanged -> passages of the law -> sentences about them. Every sentence names its passages.
"""

from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator

from src.schemas.research_findings import ResearchFindings
from src.schemas.statute import cite
from src.schemas.understanding import Meaning


class ContractIssue(BaseModel):
    """A question of law that a clause raises. That it was raised says nothing about the clause."""

    issue_id: str
    provision_ids: list[str] = Field(min_length=1, description="Phase 3 ids. The first is the main one.")
    numbers: list[str] = Field(default_factory=list, description="As printed: '9.2'.")
    issue: str = Field(description="A short name: 'Work for a competitor after the job ends'.")
    question: str
    reason: str = Field(description="Why the law may matter here.")
    requested: bool = Field(default=False, description="The user asked about this clause.")


class LegalSource(BaseModel):
    """A passage of the law, copied by the Legal Research Engine from India Code."""

    source_id: str
    kind: Literal["statute", "judgment"] = Field(default="statute", description="'judgment' has no source yet: court decisions are not searched.")
    act_name: str
    section: str
    title: str | None = None
    part: str = ""
    text: str
    url: str | None = None

    @property
    def label(self) -> str:
        return cite(self.act_name, self.section) + (f", {self.part}" if self.part else "")


class Point(BaseModel):
    text: str
    source_ids: list[str] = Field(min_length=1)
    meaning: Meaning | None = Field(default=None, description="For a statement of the law: was it compared with its passage? None: an interpretation.")


class MissingFact(BaseModel):
    fact: str
    why: str = Field(description="How it could change the answer.")


class RefusedPoint(BaseModel):
    text: str
    reason: str


class LegalFinding(BaseModel):
    finding_id: str
    issue: ContractIssue
    clause_text: str = Field(description="From Phase 3, unchanged.")
    explanation: str = Field(description="From Phase 4.")
    status: Literal["interpreted", "no_law_found", "research_failed", "not_interpreted"] = Field(
        description="Anything but 'interpreted' has no legal position, and `limitations` says why.")
    legal_position: list[Point] = Field(default_factory=list, description="What the passages say.")
    applicability: str | None = Field(default=None, description="Why this law applies to this contract, or what decides it.")
    analysis: list[Point] = Field(default_factory=list, description="How the clause stands to that law: an interpretation.")
    implications: list[Point] = Field(default_factory=list, description="What that may mean for the parties: an interpretation.")
    missing_facts: list[MissingFact] = Field(default_factory=list)
    sources: list[LegalSource] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    withheld: list[RefusedPoint] = Field(default_factory=list)
    research_query: str = ""
    research: ResearchFindings | None = Field(default=None, description="The complete result of the Legal Research Engine.")

    @computed_field
    @property
    def applicable_law(self) -> list[str]:
        """The sections that the statements of law rest on."""
        used = {i for p in self.legal_position for i in p.source_ids}
        return list(dict.fromkeys(cite(s.act_name, s.section) for s in self.sources if s.source_id in used))

    @model_validator(mode="after")
    def _traceable(self):
        known = {s.source_id for s in self.sources}
        if unknown := [i for p in (*self.legal_position, *self.analysis, *self.implications) for i in p.source_ids if i not in known]:
            raise ValueError(f"These sources do not exist: {unknown}")
        if (self.analysis or self.implications) and not self.legal_position:
            raise ValueError("An interpretation needs a legal position to rest on")
        return self


class LegalInterpretationReport(BaseModel):
    document_id: str
    file_name: str
    document_type: str | None
    status: Literal["complete", "partial", "nothing_to_examine", "not_possible"] = Field(
        description="'complete': every issue that was found has an interpretation. Issues can have been missed.")
    issues: list[ContractIssue] = Field(default_factory=list)
    findings: list[LegalFinding] = Field(default_factory=list)
    not_examined: dict[str, str] = Field(default_factory=dict, description="Issue id and why.")
    limitations: list[str] = Field(default_factory=list)


# --- What the model returns. Code checks it (src/interpretation/checks.py) ---------------------------------------


class IssueAnswer(BaseModel):
    clauses: list[str] = Field(description="Ids like P0012 of the clauses that raise it, the main one first.")
    issue: str = Field(description="A name of at most 8 words.")
    question: str = Field(description="One complete question for a researcher who has not seen the contract.")
    reason: str = Field(description="One sentence: why the law may matter here. No answer.")


class IssueAnswers(BaseModel):
    issues: list[IssueAnswer] = Field(description="The most important first. Empty if no clause raises one.")


class PointAnswer(BaseModel):
    text: str = Field(description="One or two plain sentences.")
    sources: list[str] = Field(description="Ids like L1 of the passages it rests on.")


class InterpretationAnswer(BaseModel):
    legal_position: list[PointAnswer] = Field(description="What the passages say that matters here, with their conditions and exceptions. At most 4. Empty if none bears on the clause.")
    applies: str = Field(description="One or two sentences: why this law applies to this contract, or what decides whether it does.")
    analysis: list[PointAnswer] = Field(description="How this clause stands to that law. At most 4.")
    implications: list[PointAnswer] = Field(description="What it may mean for the parties. At most 3.")
    missing_facts: list[MissingFact] = Field(description="Facts about this case that could change the answer. At most 4.")
