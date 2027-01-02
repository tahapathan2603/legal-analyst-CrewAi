"""What a contract says: who must, may and must not do what, for how much, by when (Contract Intelligence, Phase 4).

  ContractAnalysis
    findings     the one list everything else is made from: a plain sentence each, with its clause
    provisions   clause by clause: original text, explanation, its findings, what to watch
    rights, obligations, financial_commitments, deadlines
                 views of the findings, worked out by code. They are saved with the result
    summary      the eight sections, each naming findings; the model chose them, it wrote nothing
    not_analysed clauses without a result, with the reason: read these yourself
    withheld     sentences the model wrote and the checks refused

Because explanation, duty, amount and deadline come from the same checked sentence, they cannot
contradict each other, and every one of them has the clause the sentence came from.
It says what the contract says. It does not say whether that is valid, fair, usual or risky (Phase 5).
"""

from typing import Literal

from pydantic import BaseModel, Field, computed_field, model_validator

from src.schemas.understanding import Meaning, WithheldItem

FindingKind = Literal[
    "duty",         # must
    "right",        # may, need not
    "prohibition",  # must not
    "statement",    # fixes or describes something: a definition, the start date, the price
]


class TimeLimit(BaseModel):
    text: str = Field(description="The clause's own words: 'within 15 days', 'on or before the 7th day of each succeeding month'.")
    kind: Literal["date", "duration", "recurring", "other"]
    value: str | None = Field(default=None, description="'2026-04-01', '15 days'. Worked out by code. A date is never worked out from a duration.")
    unit: str | None = Field(default=None, description="'days', 'months' ... for a duration.")
    trigger: str | None = Field(default=None, description="What the time runs from, in the clause's own words. None: the clause does not say, or it is a date.")


class Amount(BaseModel):
    text: str = Field(description="As written in the finding. 'left blank' if the contract leaves a gap.")
    value: str | None = Field(default=None, description="'25000 INR', '12% per year'. Worked out by code.")
    currency: str | None = None
    amount_type: Literal["sum", "percentage", "multiple", "blank"] = Field(description="'multiple': so many months' rent or salary.")
    calculation: Literal["stated", "calculated", "inputs_missing"] = "stated"
    calculated: str | None = Field(default=None, description="Only with calculation='calculated': the result and how it was worked out.")


class ContractFinding(BaseModel):
    finding_id: str
    provision_id: str
    also_in: list[str] = Field(default_factory=list, description="Other clauses that say the same again.")
    number: str | None = Field(description="As printed, with the clause it is an item of: '2.1 (a)'.")
    kind: FindingKind = Field(description="Read by code from the sentence: must, may, must not, or none of them.")
    party: str | None = Field(description="Who has the duty or the right. None: unknown, the clause does not say.")
    towards: str | None = Field(default=None, description="Whom a duty is owed to, if the clause names them.")
    sentence: str
    conditions: list[str] = Field(default_factory=list, description="The clause's own words, checked by code.")
    exceptions: list[str] = Field(default_factory=list, description="The clause's own words, checked by code.")
    times: list[TimeLimit] = Field(default_factory=list)
    amounts: list[Amount] = Field(default_factory=list)
    frequency: str | None = Field(default=None, description="'monthly', 'yearly' ... if the sentence says so.")
    pays: bool = Field(default=False, description="The sentence is about paying, not only about a figure.")
    source_block_ids: list[str] = Field(min_length=1)
    page_numbers: list[int] = Field(default_factory=list)
    meaning: Meaning = "not_compared"
    check: list[str] = Field(default_factory=list, description="Why a reader should look at the clause before relying on this.")

    @computed_field
    @property
    def certain(self) -> bool:
        return self.meaning == "compared" and not self.check


class ExplainedTerm(BaseModel):
    term: str = Field(description="A word of the clause.")
    meaning: str = Field(description="Its usual meaning, from the model's general knowledge: not from the contract, and not checked.")


class ProvisionAnalysis(BaseModel):
    provision_ids: list[str] = Field(min_length=1, description="The clause, and the items of its list.")
    number: str | None
    heading: str | None
    categories: list[str] = Field(default_factory=list, description="From Phase 3.")
    original_text: str = Field(description="From Phase 3, unchanged.")
    explanation: str = Field(description="The checked sentences about this clause, one after the other.")
    terms: list[ExplainedTerm] = Field(default_factory=list)
    finding_ids: list[str]
    ambiguity: str | None = Field(default=None, description="What the clause leaves open, in the model's words.")
    warnings: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)


class PartyRight(BaseModel):
    party: str | None
    description: str
    basis: Literal["stated", "owed"] = Field(description="'stated': the contract says they may. 'owed': the other side of a duty that the clause owes to them.")
    conditions: list[str]
    finding_id: str
    source_provision_id: str


class Obligation(BaseModel):
    responsible_party: str | None
    kind: Literal["duty", "prohibition"]
    description: str
    conditions: list[str]
    finding_id: str
    source_provision_id: str


class FinancialCommitment(Amount):
    description: str
    status: Literal["must_be_paid", "may_be_claimed", "only_mentioned"] = Field(description="A figure in a clause is not always a sum to pay.")
    responsible_party: str | None
    benefiting_party: str | None
    frequency: str | None
    deadline: str | None
    conditions: list[str]
    finding_id: str
    source_provision_id: str


class Deadline(TimeLimit):
    description: str
    responsible_party: str | None
    conditions: list[str]
    finding_id: str
    source_provision_id: str


class SummarySection(BaseModel):
    title: str
    lines: list[str] = Field(default_factory=list, description="From Phase 2, for type, purpose and parties.")
    finding_ids: list[str] = Field(default_factory=list)
    not_specified: str | None = Field(default=None, description="Why the section is empty. Never 'the contract has none'.")


class ContractSummary(BaseModel):
    sections: list[SummarySection] = Field(default_factory=list)
    chosen_by: Literal["model", "code"] = Field(description="'code': the request failed, so fixed rules chose.")
    note: str | None = Field(default=None, description="Why fixed rules chose, or that there were more findings than fit into the request.")


class ContractAnalysis(BaseModel):
    document_id: str
    file_name: str
    document_type: str | None
    status: Literal["complete", "partial", "not_a_contract", "nothing_found"] = Field(
        description="'complete': every clause was read and compared. It does not say that every duty in them was found.")
    limitations: list[str] = Field(default_factory=list)
    parties: dict[str, str] = Field(default_factory=dict, description="Role and name, where Phase 2 found them.")
    findings: list[ContractFinding] = Field(default_factory=list)
    provisions: list[ProvisionAnalysis] = Field(default_factory=list)
    summary: ContractSummary | None = None
    without_content: list[str] = Field(default_factory=list, description="Provision ids: headings, signatures and entries that say nothing by themselves.")
    not_analysed: dict[str, str] = Field(default_factory=dict, description="Provision id and why.")
    withheld: list[WithheldItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _references_exist(self):
        known = {f.finding_id for f in self.findings}
        if len(known) != len(self.findings):
            raise ValueError("A finding id is used twice")
        named = [i for p in self.provisions for i in p.finding_ids] + [i for s in (self.summary.sections if self.summary else []) for i in s.finding_ids]
        if unknown := [i for i in named if i not in known]:
            raise ValueError(f"These findings do not exist: {unknown}")
        return self

    def get(self, finding_id: str) -> ContractFinding:
        return next(f for f in self.findings if f.finding_id == finding_id)

    def of(self, party: str | None, kind: FindingKind) -> list[ContractFinding]:
        return [f for f in self.findings if f.party == party and f.kind == kind]

    @computed_field
    @property
    def rights(self) -> list[PartyRight]:
        """What a party may do, and what it is owed. Nothing is owed unless the clause names to whom."""
        def one(f: ContractFinding, party: str | None, basis: str) -> PartyRight:
            return PartyRight(party=party, description=f.sentence, basis=basis, conditions=f.conditions + f.exceptions, finding_id=f.finding_id, source_provision_id=f.provision_id)
        return [one(f, f.party, "stated") for f in self.findings if f.kind == "right"] + [
            one(f, f.towards, "owed") for f in self.findings if f.kind in ("duty", "prohibition") and f.towards]

    @computed_field
    @property
    def obligations(self) -> list[Obligation]:
        return [Obligation(responsible_party=f.party, kind=f.kind, description=f.sentence, conditions=f.conditions + f.exceptions, finding_id=f.finding_id,
                           source_provision_id=f.provision_id) for f in self.findings if f.kind in ("duty", "prohibition")]

    @computed_field
    @property
    def financial_commitments(self) -> list[FinancialCommitment]:
        status = {"duty": "must_be_paid", "right": "may_be_claimed"}
        return [FinancialCommitment(**a.model_dump(), description=f.sentence, status=status.get(f.kind, "only_mentioned") if f.pays else "only_mentioned",
                                    responsible_party=f.party if f.pays and f.kind == "duty" else None,
                                    benefiting_party=(f.towards if f.kind == "duty" else f.party if f.kind == "right" else None) if f.pays else None,
                                    frequency=f.frequency, deadline="; ".join(t.text for t in f.times) or None, conditions=f.conditions + f.exceptions,
                                    finding_id=f.finding_id, source_provision_id=f.provision_id) for f in self.findings for a in f.amounts]

    @computed_field
    @property
    def deadlines(self) -> list[Deadline]:
        return [Deadline(**t.model_dump(), description=f.sentence, responsible_party=f.party, conditions=f.conditions + f.exceptions,
                         finding_id=f.finding_id, source_provision_id=f.provision_id) for f in self.findings for t in f.times]


# --- What the model returns. Any word is accepted; code checks it ---------------------------------------------


class FindingAnswer(BaseModel):
    clause: str = Field(description="The id of the clause or list item, like P0012.")
    who: str | None = Field(description="The party with the duty or the right, in the contract's own word. null if the clause does not say who.")
    to: str | None = Field(description="The party a duty is owed to, only if the clause names it. Otherwise null.")
    sentence: str
    conditions: list[str] = Field(description="Words copied from the clause: when or if it applies. Usually empty.")
    exceptions: list[str] = Field(description="Words copied from the clause: when it does not apply. Usually empty.")
    time: str | None = Field(description="Words copied from the clause: the deadline, date, period or notice. Otherwise null.")
    runs_from: str | None = Field(description="Words copied from the clause: what the time is counted from. Otherwise null.")


class TermAnswer(BaseModel):
    term: str
    meaning: str


class ClauseNote(BaseModel):
    clause: str
    hard_words: list[TermAnswer] = Field(description="Legal words a layperson does not know, at most two, each explained in at most 15 words. Usually empty.")
    unclear: str | None = Field(description="Only if the clause can be read in two ways or contradicts itself: what is unclear. Otherwise null.")


class ClauseAnswers(BaseModel):
    findings: list[FindingAnswer]
    notes: list[ClauseNote] = Field(description="Only clauses with a hard word or something unclear.")
    nothing: list[str] = Field(description="Ids of clauses that say nothing by themselves.")


class SummaryAnswer(BaseModel):
    """Ids of findings, the most important first."""

    duration: list[str] = Field(description="Start, length, end and renewal. At most 4.")
    rights_and_obligations: list[str] = Field(description="The main ones of every party. At most 12.")
    money: list[str] = Field(description="At most 8.")
    deadlines: list[str] = Field(description="At most 8.")
    termination: list[str] = Field(description="How it can end, and what follows. At most 6.")
    conditions: list[str] = Field(description="Conditions and exceptions that change an important term. At most 6.")
