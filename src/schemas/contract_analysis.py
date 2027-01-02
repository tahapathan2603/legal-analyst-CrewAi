"""What each side must do, may do and must not do under a contract (Contract Intelligence, Phase 4).

  ContractAnalysis
    terms           one plain sentence each, with who, what kind, and the clause it comes from
    nothing_found   clauses read by the model that give nobody a duty or a right (a definition, an address)
    not_analysed    clauses without terms for another reason, which is named: read these yourself
    withheld        sentences the model wrote and the checks refused

Every main-agreement clause is in exactly one of the first three, so nothing is skipped silently.
A term says what the contract says. It does not say whether that is valid, fair, usual or risky.
"""

from typing import Literal

from pydantic import BaseModel, Field

from src.schemas.understanding import Meaning, WithheldItem

TermKind = Literal[
    "duty",         # must
    "right",        # may, need not
    "prohibition",  # must not
]


class ContractTerm(BaseModel):
    provision_id: str
    number: str | None = Field(description="As printed, with the clause it is an item of: '2.1 (a)'.")
    party: str | None = Field(description="Who has the duty or the right. None: the clause does not say.")
    kind: TermKind = Field(description="Read by code from the sentence: must, may, must not.")
    sentence: str
    times: list[str] = Field(default_factory=list, description="Dates and periods in the sentence. Found by code.")
    amounts: list[str] = Field(default_factory=list, description="Sums and percentages in the sentence. Found by code.")
    source_block_ids: list[str] = Field(min_length=1)
    page_numbers: list[int] = Field(default_factory=list)
    meaning: Meaning = "not_compared"
    check: list[str] = Field(default_factory=list, description="Why a reader should look at the clause before relying on this.")


class ContractAnalysis(BaseModel):
    document_id: str
    file_name: str
    document_type: str | None
    status: Literal["complete", "partial", "not_a_contract", "nothing_found"] = Field(
        description="'complete': every clause was read and compared. It does not say that every duty in them was found.")
    limitations: list[str] = Field(default_factory=list)
    parties: dict[str, str] = Field(default_factory=dict, description="Role and name, where Phase 2 found them.")
    terms: list[ContractTerm] = Field(default_factory=list)
    nothing_found: list[str] = Field(default_factory=list, description="Provision ids.")
    not_analysed: dict[str, str] = Field(default_factory=dict, description="Provision id and why.")
    withheld: list[WithheldItem] = Field(default_factory=list)

    def of(self, party: str | None, kind: TermKind) -> list[ContractTerm]:
        return [t for t in self.terms if t.party == party and t.kind == kind]


class TermAnswer(BaseModel):
    """What the model returns. The kind, times and amounts are read from the sentence by code."""

    clause: str = Field(description="The id of the clause or list item it comes from, like P0012.")
    who: str | None = Field(description="The party with the duty or the right, in the contract's own word. null if the clause does not say who.")
    sentence: str = Field(description="One plain sentence with must, may or must not.")


class TermAnswers(BaseModel):
    terms: list[TermAnswer]
    nothing: list[str] = Field(description="Ids of the clauses that give nobody a duty, a right or a prohibition.")
