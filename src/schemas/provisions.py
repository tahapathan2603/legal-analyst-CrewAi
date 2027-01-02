"""The single provisions of a document, whatever kind of document it is (Contract Intelligence, Phase 3).

  ProvisionCollection
    called         what a provision is called in this document: "clause", "paragraph" or "section"
    provisions     in reading order, each with its number, heading, words, place and parent
    left_out       text that belongs to no provision (page stamps, footnotes, a table of contents)
    limitations    why some provisions may be missing or incomplete

A provision holds its OWN words only. What stands under it are its children: 4 holds the heading
"TERMINATION", 4.1 holds its sentence. `whole_text("P0004")` puts them together again.

Code finds the provisions and the model never does, so none can be made up: the words are those of
the named blocks, and `check_against` compares them with the document.
"""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.schemas.document import ExtractedDocument

ProvisionKind = Literal[
    "opening",    # title, parties, case details: what stands before the first provision
    "provision",  # a clause, a numbered paragraph, a section, an item of a schedule
    "schedule",   # the line that opens a schedule, annexure or appendix, with text that has no number
    "signature",  # signatures and witnesses
]


class ProvisionNote(BaseModel):
    """Something to check before relying on this provision."""

    code: str = Field(description="For programs, e.g. 'boundary_uncertain'.")
    message: str


class ProvisionClassification(BaseModel):
    """What the provision is about. Not what it means, and not whether it is good or valid."""

    categories: list[str] = Field(default_factory=list, description="At most three. Empty: not classified. ['other']: none of the known ones fits.")
    basis: Literal["heading", "parent", "children", "model"] | None = Field(
        default=None, description="'heading': its heading (or WHEREAS), confirmed by its words. 'parent': part of a provision that has this subject. 'children': only a heading, so what the clauses below it are about. 'model': the Clause Analyst.")
    certain: bool = False
    subject: str | None = Field(default=None, description="For 'other': the subject in the model's own words.")
    note: str | None = Field(default=None, description="Why it is not classified, or not certain.")


class Provision(BaseModel):
    provision_id: str
    kind: ProvisionKind
    number: str | None = Field(default=None, description="As printed: '4.1', '(a)'. None if it has none.")
    heading: str | None = Field(default=None, description="As printed. None if it has none: it is never made up.")
    original_text: str = Field(description="The words of its blocks, unchanged, without those of its children.")
    source_block_ids: list[str] = Field(min_length=1)
    page_numbers: list[int] = Field(default_factory=list, description="Empty for Word files, which have no fixed pages.")

    parent_id: str | None = None
    parent_basis: Literal["numbering", "heading"] | None = Field(
        default=None, description="'numbering': the numbers show it. 'heading': it stands under this heading or schedule.")
    schedule_id: str | None = Field(default=None, description="The schedule, annexure or appendix it lies in.")
    attached_document: str | None = Field(default=None, description="The other document of the same file it lies in, as Phase 2 found.")

    incomplete: bool = Field(default=False, description="Part of its text is probably missing.")
    notes: list[ProvisionNote] = Field(default_factory=list)
    classification: ProvisionClassification = Field(default_factory=ProvisionClassification)


class ProvisionCollection(BaseModel):
    document_id: str
    file_name: str
    document_type: str | None = Field(description="From Phase 2, or from the document's own title. None if not known.")
    called: Literal["clause", "paragraph", "section"]
    status: Literal["complete", "partial", "nothing_found"] = Field(
        description="'complete': Phase 1 read every page and every block is accounted for. It does not say that each boundary is right.")
    limitations: list[str] = Field(default_factory=list)
    provisions: list[Provision] = Field(default_factory=list)
    left_out: dict[str, str] = Field(default_factory=dict, description="Block id and why it is in no provision.")

    @model_validator(mode="after")
    def _well_formed(self):
        seen: dict[str, Provision] = {}
        for p in self.provisions:
            if p.provision_id in seen:
                raise ValueError(f"{p.provision_id} is used twice")
            for other in (p.parent_id, p.schedule_id):
                if other is not None and other not in seen:  # a parent comes first, so there are no circles
                    raise ValueError(f"{p.provision_id} names {other}, which does not come before it")
            if p.schedule_id and seen[p.schedule_id].kind != "schedule":
                raise ValueError(f"{p.provision_id} lies in {p.schedule_id}, which is no schedule")
            seen[p.provision_id] = p
        return self

    def check_against(self, document: ExtractedDocument) -> None:
        """Every word traced to the document, and no block lost or used twice. Raises ValueError."""
        blocks, used = {b.block_id: b for b in document.blocks}, set(self.left_out)
        if document.document_id != self.document_id:
            raise ValueError("These provisions belong to another document")
        for p in self.provisions:
            if unknown := [i for i in p.source_block_ids if i not in blocks]:
                raise ValueError(f"{p.provision_id} names blocks that do not exist: {unknown}")
            if twice := used.intersection(p.source_block_ids):
                raise ValueError(f"{p.provision_id} uses blocks that are used elsewhere: {sorted(twice)}")
            used.update(p.source_block_ids)
            own = [blocks[i] for i in p.source_block_ids]
            if p.original_text != "\n".join(b.text for b in own):
                raise ValueError(f"The text of {p.provision_id} is not that of its blocks")
            if p.page_numbers != sorted({b.page_number for b in own if b.page_number}):
                raise ValueError(f"The pages of {p.provision_id} are not those of its blocks")
        if lost := [b.block_id for b in document.blocks if b.text.strip() and b.block_id not in used]:
            raise ValueError(f"Blocks that are in no provision and not left out: {lost}")

    def get(self, provision_id: str) -> Provision:
        return next(p for p in self.provisions if p.provision_id == provision_id)

    def children(self, provision_id: str) -> list[Provision]:
        return [p for p in self.provisions if p.parent_id == provision_id]

    def path(self, provision_id: str) -> list[Provision]:
        """From the outermost provision down to this one."""
        out, current = [], self.get(provision_id)
        while current:
            out.append(current)
            current = self.get(current.parent_id) if current.parent_id else None
        return out[::-1]

    def whole_text(self, provision_id: str) -> str:
        """Its own words and those of everything under it."""
        return "\n".join([self.get(provision_id).original_text, *(self.whole_text(c.provision_id) for c in self.children(provision_id))])


class ProvisionAnswer(BaseModel):
    """What the Clause Analyst returns for one provision. Any word is accepted here; code sorts out what is not on the list."""

    provision_id: str
    categories: list[str] = Field(description="One, or up to three if it truly deals with several subjects. The main one first.")
    certain: bool = Field(description="false if the text could also belong to another category, or is not clear.")
    subject: str | None = Field(description="Only for 'other': the subject in two to five words. Otherwise null.")


class ProvisionAnswers(BaseModel):
    items: list[ProvisionAnswer]
