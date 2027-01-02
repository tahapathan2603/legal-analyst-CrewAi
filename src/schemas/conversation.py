"""A conversation about one contract (Contract Intelligence, Phase 6).

  Conversation   one document, one owner, the turns so far
  Turn           a question and its Answer
  Answer         sentences, each with the evidence it rests on; what is not in the contract; what stayed open
  Evidence       a clause (words from Phase 3) or a checked statement of the law (Phase 5 or the research engine)
  SavedLaw       law that was researched once for this document, so that the next question does not pay for it again

Every sentence of an answer names evidence, and every piece of evidence names provision ids or a passage
of the law. So an answer can be traced back to the page or to India Code.
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

QuestionKind = Literal["document", "legal", "mixed"]


class LawQuote(BaseModel):
    """A passage of the law, copied from India Code by the Legal Research Engine."""

    label: str
    text: str
    url: str | None = None


class Evidence(BaseModel):
    evidence_id: str = Field(description="A provision id (P0007) for a clause, K1.2 for a statement of the law.")
    kind: Literal["clause", "law", "interpretation"] = Field(description="'law': what a passage says. 'interpretation': what that may mean for the contract.")
    label: str = Field(description="'clause 7 TERMINATION, page 3' or 'Indian Contract Act, 1872, s. 27'.")
    text: str = Field(description="A clause: its own words. Law: the checked statement.")
    plain: str = Field(default="", description="A clause: the explanation from Phase 4.")
    provision_ids: list[str] = Field(default_factory=list)
    page_numbers: list[int] = Field(default_factory=list)
    quotes: list[LawQuote] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _traceable(self):
        if not (self.provision_ids if self.kind == "clause" else self.quotes):
            raise ValueError(f"{self.evidence_id} does not say where it comes from")
        return self


class SavedLaw(BaseModel):
    law_id: str
    question: str
    provision_ids: list[str] = Field(default_factory=list, description="The clauses it was researched for. Empty: a general question.")
    evidence: list[Evidence] = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class Sentence(BaseModel):
    text: str
    evidence_ids: list[str] = Field(min_length=1)
    compared: bool = Field(default=False, description="A second reading found that it means what its evidence says.")


class RefusedSentence(BaseModel):
    text: str
    reason: str


class Answer(BaseModel):
    question: str
    understood_as: str = Field(description="The question without 'it' and 'that clause'.")
    kind: QuestionKind
    status: Literal["answered", "partly", "not_in_contract", "ask_back", "clauses_only", "no_answer"] = Field(
        description="'clauses_only': no checked answer, so the clauses that fit best are shown. 'no_answer': nothing can be said.")
    sentences: list[Sentence] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list, description="What the sentences rest on, or the clauses to read instead.")
    notes: list[str] = Field(default_factory=list, description="Written by code: what is missing, what was not searched, what to be careful about.")
    withheld: list[RefusedSentence] = Field(default_factory=list)

    @model_validator(mode="after")
    def _traceable(self):
        known = {e.evidence_id for e in self.evidence}
        if unknown := [i for s in self.sentences for i in s.evidence_ids if i not in known]:
            raise ValueError(f"This evidence does not exist: {unknown}")
        return self


class Turn(BaseModel):
    number: int
    answer: Answer


class Conversation(BaseModel):
    conversation_id: str
    document_id: str
    speaker: str | None = Field(default=None, description="Which party the user is, in the contract's word: 'Employee'.")
    turns: list[Turn] = Field(default_factory=list)


# --- What the model returns. Code checks it (src/conversation/answers.py) ----------------------------------------


class QuestionReading(BaseModel):
    question: str = Field(description="The question, complete by itself: 'it' and 'that clause' replaced by what is meant.")
    about: str = Field(description="contract, law or both.")
    clauses: list[str] = Field(description="Ids like P0007 of clauses the question points to. Usually empty or one.")
    law: list[str] = Field(description="Ids like K1 of saved research that answers the question. Usually empty.")
    search_words: list[str] = Field(description="2 to 6 words a contract would use for this subject, also synonyms.")
    whole_list: str = Field(description="none, or for a question about the contract as a whole: duties, rights, money, deadlines or summary.")
    party: str | None = Field(description="Whose duties or rights, in the contract's word, if the question says so. Otherwise null.")
    ask_back: str | None = Field(description="Only if it cannot be known what 'it' or 'that' means: one short question to the user. Otherwise null.")


class SentenceAnswer(BaseModel):
    text: str = Field(description="One plain sentence.")
    sources: list[str] = Field(description="Ids of the clauses or statements of law it rests on.")


class GroundedAnswer(BaseModel):
    found: str = Field(description="yes, partly or no: does the material answer the question?")
    sentences: list[SentenceAnswer] = Field(description="The direct answer first. At most 8. Empty if found is no.")
    missing: str | None = Field(description="If partly or no: what the material does not say, in at most 15 words. Otherwise null.")
