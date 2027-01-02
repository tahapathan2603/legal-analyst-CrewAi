"""What an uploaded document is about, whatever kind of document it is (Contract Intelligence, Phase 2).

  DocumentUnderstanding
    status           was the whole document understood? "partial" says so, and `coverage` says what is missing
    classification   what kind of document, and the words that show it
    parties          who, and in which roles; roles are free words, not a fixed list
    facts            field and value ("monthly_rent", "Rs. 25,000"); which fields depends on the kind of document
    missing          what such a document usually has and this one was not found to have
    entities         names, dates, amounts, references, wherever they stand
    topics           important subjects and the blocks they cover (Phase 3 starts from these)
    purpose, subject_matter, events, summary
    uncertainties    what the document leaves unclear
    warnings         what a reader should know; `withheld` lists what the model said and code refused

There is one shape for all documents. What differs between an affidavit and a loan agreement is
the list of fields asked for (src/understanding/profiles.py), which is data, not a class.

The rule behind it: nothing is reported without `sources`, and only code writes them. The model
names a block; code checks that the words are there, and copies page and quote from the document.
"""

from typing import Literal

from pydantic import BaseModel, Field, computed_field

Category = Literal[
    "agreement",       # a contract or deed between parties
    "judicial",        # a judgment, order or tribunal decision
    "correspondence",  # a notice, or a reply to one
    "other_legal",     # an affidavit, a notification, a statute, a power of attorney ...
    "mixed",           # several documents in one file
    "not_legal",
    "unknown",         # the text does not show what it is
]
Certainty = Literal["clear", "likely", "unclear"]
Basis = Literal[
    "stated",       # the document has these very words (checked by code)
    "paraphrased",  # said by the document in other words
    "inferred",     # a conclusion: the document does not say it itself
]
Meaning = Literal[
    "compared",      # a second reading found that it says the same as its source: fewer errors, no proof
    "not_compared",  # the second reading could not be done
]
EntityType = Literal[
    "person", "organisation", "government_body", "court", "address", "property",  # found by the model
    "date", "amount", "percentage", "duration", "case_number", "registration_number", "legal_reference",  # found by code
]
PartyKind = Literal["individual", "company", "government", "court", "other", "unknown"]
UnderstandingStatus = Literal["complete", "partial", "not_analysed"]


class SourceReference(BaseModel):
    """A place in the uploaded document. Written by code, from the document itself."""

    block_id: str
    page_number: int | None = Field(description="None for Word files, which have no fixed pages.")
    place: str | None = Field(default=None, description="The numbers above it and its own: '2 > 2.1 > (a)'.")
    quote: str = Field(description="The document's own words.")
    reading_confidence: float | None = Field(
        default=None, description="Scanned pages: how sure the OCR program was, 0 to 1. None: typed text, nothing to doubt.")


class Sourced(BaseModel):
    sources: list[SourceReference] = Field(min_length=1)

    @computed_field
    @property
    def source_block_ids(self) -> list[str]:
        return [s.block_id for s in self.sources]

    @computed_field
    @property
    def page_numbers(self) -> list[int]:
        return sorted({s.page_number for s in self.sources if s.page_number is not None})


class Alternative(BaseModel):
    document_type: str
    reason: str


class DocumentPart(Sourced):
    """One of several documents in the same file."""

    document_type: str
    profile: str = Field(description="Which list of fields was asked for (src/understanding/profiles.py).")


class DocumentClassification(BaseModel):
    category: Category
    document_type: str | None = Field(description="'rental agreement'. None if the text does not show it.")
    profile: str = Field(description="Which list of fields was asked for: a known type, or a general one.")
    certainty: Certainty
    evidence: list[SourceReference] = Field(default_factory=list, description="The words that show the type.")
    reasoning: str = Field(default="", description="The model's explanation. Not checked beyond the evidence.")
    alternatives: list[Alternative] = Field(default_factory=list)
    parts: list[DocumentPart] = Field(default_factory=list, description="Mixed files: the documents in them. Otherwise: other documents attached to this one.")


class PartyRole(BaseModel):
    role: str = Field(description="'tenant', 'petitioner' ... Any word: roles depend on the document.")
    basis: Basis = Field(description="'stated': the cited text uses this word. 'inferred': it does not.")


class DocumentParty(Sourced):
    name: str | None = Field(description="None: the document has this party but does not name it, or leaves a blank.")
    kind: PartyKind
    roles: list[PartyRole] = Field(default_factory=list)
    other_names: list[str] = Field(default_factory=list, description="'formerly known as ...', as the document says it.")


class DocumentFact(Sourced):
    field: str
    value: str
    normalised: str | None = Field(default=None, description="'25000 INR', '2026-04-01', '11 months'. Worked out by code.")
    basis: Basis
    note: str | None = Field(default=None, description="For an inferred value: how it was concluded.")
    meaning: Meaning | None = Field(default=None, description="For the model's own words. None: nothing to compare, the words are the document's.")
    line: str | None = Field(default=None, description="On a form or in a table: the row it stands in, with its label.")
    expected: bool = Field(default=False, description="One of the fields looked for in this type of document.")


class MissingInformation(BaseModel):
    field: str
    description: str
    document_type: str | None = Field(default=None, description="Mixed files: in which document.")
    explanation: str = Field(description="'Not found' never means 'does not exist'.")


class ExtractedEntity(Sourced):
    entity_type: EntityType
    value: str
    normalised: str | None = None
    roles: list[str] = Field(default_factory=list, description="What it is in this document: 'monthly_rent', 'tenant'.")
    found_by: Literal["code", "model"]
    note: str | None = None


class ImportantTopic(BaseModel):
    topic: str
    source_block_ids: list[str] = Field(min_length=1)
    page_numbers: list[int] = Field(default_factory=list)


class Statement(Sourced):
    """One sentence about the document."""

    text: str
    meaning: Meaning | None = Field(default=None, description="For the model's own words. None: not one of those that are compared.")


class DocumentPurpose(Statement):
    """Why the document was made."""


class DocumentSummary(BaseModel):
    sentences: list[Statement] = Field(default_factory=list)

    @computed_field
    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)


class UnderstandingWarning(BaseModel):
    code: str
    message: str
    level: Literal["notice", "warning"] = "warning"
    block_ids: list[str] = Field(default_factory=list)


class WithheldItem(BaseModel):
    """Something the model said that code did not accept. Kept for review, never part of the understanding."""

    kind: str
    text: str
    cited_blocks: list[str] = Field(default_factory=list)
    reason: str


class Coverage(BaseModel):
    """How much of the document the model has read."""

    blocks: int = Field(description="Blocks with text.")
    blocks_read: int
    block_ids_not_read: list[str] = Field(default_factory=list)
    pages_not_extracted: list[int] = Field(default_factory=list, description="Pages Phase 1 could not read at all.")


class DocumentUnderstanding(BaseModel):
    document_id: str
    file_name: str
    status: UnderstandingStatus
    limitations: list[str] = Field(default_factory=list, description="Why the understanding is not complete.")
    classification: DocumentClassification
    purpose: DocumentPurpose | None = None
    subject_matter: Statement | None = None
    parties: list[DocumentParty] = Field(default_factory=list)
    facts: list[DocumentFact] = Field(default_factory=list)
    missing: list[MissingInformation] = Field(default_factory=list)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    topics: list[ImportantTopic] = Field(default_factory=list)
    events: list[Statement] = Field(default_factory=list)
    summary: DocumentSummary = Field(default_factory=DocumentSummary)
    uncertainties: list[Statement] = Field(default_factory=list)
    warnings: list[UnderstandingWarning] = Field(default_factory=list)
    withheld: list[WithheldItem] = Field(default_factory=list)
    coverage: Coverage

    def facts_about(self, field: str) -> list[DocumentFact]:
        return [f for f in self.facts if f.field == field]
