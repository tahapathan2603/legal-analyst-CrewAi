"""What the Document Analyst returns: the response formats sent to the model.

Small on purpose. The model names blocks and copies words; pages, quotes, normalised values, what
is missing and how sure a reading is are added by code (src/understanding/assemble.py), so the
model cannot get them wrong. Every list may be empty.

Where one of a few words is wanted, the form names them but takes any: in the first live test one
wrong word ("organisation" where only "company" was allowed) made the provider throw away the whole
answer, ten times in one run. src/understanding/wording.py turns what comes into the word that is meant.
"""

from pydantic import BaseModel, Field


class EvidenceAnswer(BaseModel):
    block_id: str
    words: str = Field(description="Copied exactly from that block, at most 15 words.")


class SubDocumentAnswer(BaseModel):
    document_type: str
    first_block_id: str = Field(description="The block it starts with.")


class AlternativeAnswer(BaseModel):
    document_type: str
    reason: str


class ClassificationAnswer(BaseModel):
    category: str = Field(description="agreement, judicial, correspondence, other_legal, mixed, not_legal or unknown.")
    document_type: str | None = Field(description="null if the text does not show it.")
    certainty: str = Field(description="clear, likely or unclear.")
    evidence: list[EvidenceAnswer]
    reasoning: str = Field(description="One or two sentences.")
    alternatives: list[AlternativeAnswer] = Field(description="Other types it could be. Empty if there is no doubt.")
    sub_documents: list[SubDocumentAnswer] = Field(description="The other documents in the same file. Usually empty.")


class PartyAnswer(BaseModel):
    name: str | None = Field(description="As written. null if the document names only the role or leaves a blank.")
    kind: str = Field(description="individual, company, government, court, other or unknown.")
    roles: list[str]
    block_ids: list[str]


class FactAnswer(BaseModel):
    field: str
    value: str
    block_ids: list[str]
    inferred: bool = Field(description="true only if the text does not say it and you conclude it.")
    note: str | None = Field(description="If inferred: how you concluded it. Otherwise null.")


class NameAnswer(BaseModel):
    type: str = Field(description="individual, company, government, court, address or property.")
    value: str
    block_ids: list[str]


class TopicAnswer(BaseModel):
    topic: str
    from_block: str
    to_block: str


class SentenceAnswer(BaseModel):
    text: str
    block_ids: list[str]


class PartAnswer(BaseModel):
    parties: list[PartyAnswer]
    facts: list[FactAnswer]
    names: list[NameAnswer]
    topics: list[TopicAnswer]
    unclear: list[SentenceAnswer] = Field(description="What the text itself leaves unclear or contradicts.")


class OverviewAnswer(BaseModel):
    purpose: SentenceAnswer
    subject_matter: SentenceAnswer
    events: list[SentenceAnswer]
    summary: list[SentenceAnswer]
