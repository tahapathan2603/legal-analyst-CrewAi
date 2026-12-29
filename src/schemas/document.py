"""What was read from an uploaded document, whatever kind of document it is.

It records what is on the page, never what it means: a numbered paragraph is a paragraph
with a number, not a "clause", and a rent agreement and a judgment come out in the same
shape. Later phases turn this into their own forms (ContractContext, Clause, ...).

  ExtractedDocument
    metadata   the file: name, real type, size, fingerprint, title, dates
    status     was everything read? "partial" and "unreadable" are not errors, but not success either
    pages      PDF only: how each page was read, or that it was not
    blocks     the content in reading order, each traceable to its place
    warnings   everything a reader should know before relying on it

Two rules hold everywhere:
  - `text` is the text as found. `clean_text` is derived from it on request and never replaces it.
  - What could not be identified stays empty or "unknown". Nothing is guessed to fill a field.
"""

import re
import unicodedata
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

FileType = Literal["pdf", "docx"]
ExtractionMethod = Literal["pdf_text", "ocr", "docx"]
ExtractionStatus = Literal[
    "complete",    # every page was read, or is blank
    "partial",     # some pages were not read: see `pages` and `warnings`
    "unreadable",  # the file is sound, but no text could be read (a scan without OCR)
]
PageStatus = Literal[
    "extracted",  # from the text stored in the PDF
    "ocr",        # recognised from an image of the page: may contain reading errors
    "not_read",   # there is something on the page, but no text could be read
    "empty",      # nothing on the page
    "failed",     # reading the page caused an error
]
ContentType = Literal[
    "heading", "paragraph", "list_item", "table", "image", "header", "footer", "footnote",
    "unknown",  # text whose place in the document could not be told, such as a watermark
]
SectionMarker = Literal["schedule", "annexure", "appendix", "exhibit", "addendum", "signature"]
BBox = tuple[float, float, float, float]  # left, top, right, bottom, in points from the page's top left

_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}


def clean(text: str) -> str:
    """One line, ordinary spaces, no invisible characters. Words, numbers and punctuation stay.
    A hyphen at a line end is kept ("non-" + "compete"): it may belong to the word."""
    text = unicodedata.normalize("NFC", text)
    for found, plain in _LIGATURES.items():
        text = text.replace(found, plain)
    text = re.sub("\u00ad\\s*|[\u200b\u2060\ufeff]", "", text)  # not the joiners that Hindi needs
    return re.sub(r"\s+", " ", re.sub(r"(?<=\w)-\n\s*(?=\w)", "-", text)).strip()


class ExtractionWarning(BaseModel):
    code: str = Field(description="For programs, e.g. 'scanned_page'.")
    message: str = Field(description="For people: what was noticed, and what to do about it.")
    level: Literal["notice", "warning"] = Field(
        default="warning", description="'warning': content may be missing or wrong. 'notice': good to know.")
    page_number: int | None = None
    block_ids: list[str] = Field(default_factory=list)


class Numbering(BaseModel):
    """A paragraph's own number, as printed."""

    label: str = Field(description="As printed: '4.1', '(a)', 'Article 5', '•'.")
    source: Literal["typed", "automatic"] = Field(
        description="'typed': part of the text. 'automatic': Word shows it but does not store it as text; "
                    "it was worked out from the document's list settings and is not in `text`.")
    level: int | None = Field(default=None, description="Depth, 1 for the outermost. None if it could not be told.")


class TrackedChange(BaseModel):
    """An edit in a Word file that nobody has accepted or rejected yet."""

    kind: Literal["inserted", "deleted"]
    text: str
    author: str | None = None


class ExtractedTable(BaseModel):
    rows: list[list[str | None]] = Field(description="Cell texts. None: covered by a merged cell to the left or above.")

    @property
    def columns(self) -> int:
        return max((len(r) for r in self.rows), default=0)


class ExtractedBlock(BaseModel):
    """One paragraph, heading, table, picture ... in reading order."""

    block_id: str
    sequence: int = Field(description="Position in reading order over the whole document, from 1.")
    page_number: int | None = Field(default=None, description="From 1. None for Word files, which have no fixed pages.")
    content_type: ContentType
    text: str = Field(description="As found, with its line breaks. ^1 is a raised footnote number.")
    method: ExtractionMethod
    bbox: BBox | None = None
    confidence: float | None = Field(default=None, description="0 to 1, as measured by the OCR program. None: not measured.")

    numbering: Numbering | None = None
    parent_id: str | None = Field(
        default=None, description="The block it is numbered or styled under: 4.1 for (a). None if there is none or it is not certain.")
    section_marker: SectionMarker | None = Field(default=None, description="Set on the block that opens a schedule, annexure, signature part ...")
    part_id: str | None = Field(default=None, description="The schedule, annexure or appendix it lies in: the block that opens it.")
    continues_id: str | None = Field(default=None, description="The block on the page before that this one appears to continue.")

    heading_level: int | None = Field(default=None, description="From Word's heading styles only.")
    style: str | None = Field(default=None, description="Word's name of the paragraph style.")
    basis: str | None = Field(default=None, description="What the content type rests on, e.g. 'bold, short line'.")
    page_break_before: bool = Field(default=False, description="Word files: a page break is set before this block.")
    table: ExtractedTable | None = None
    tracked_changes: list[TrackedChange] = Field(default_factory=list)

    @property
    def clean_text(self) -> str:
        """For reading and searching. Includes an automatic number, which `text` does not have."""
        label = self.numbering.label if self.numbering and self.numbering.source == "automatic" else ""
        return clean(f"{label} {self.text}")


class ExtractedPage(BaseModel):
    page_number: int = Field(description="Position in the file, from 1.")
    printed_number: str | None = Field(default=None, description="The page number printed on the page, if one was found.")
    status: PageStatus
    width: float
    height: float
    turned: int = Field(default=0, description="Degrees the page was turned to read it. bbox values belong to the turned page.")
    characters: int = Field(description="Characters read, without spaces.")
    image_share: float = Field(description="Part of the page covered by pictures, 0 to 1.")
    block_ids: list[str] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    file_name: str
    file_type: FileType = Field(description="Decided by the file's content, not by its name.")
    size_bytes: int
    sha256: str = Field(description="Fingerprint: the same file always has the same one.")
    page_count: int | None = None
    title: str | None = None
    author: str | None = None
    created: datetime | None = None
    modified: datetime | None = None
    producer: str | None = Field(default=None, description="The program that made the file, as it says itself.")


class ExtractedDocument(BaseModel):
    document_id: str = Field(description="From the fingerprint, so uploading the same file again gives the same id.")
    metadata: DocumentMetadata
    status: ExtractionStatus
    pages: list[ExtractedPage] = Field(default_factory=list, description="Empty for Word files, which have no fixed pages.")
    blocks: list[ExtractedBlock] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)

    def block(self, block_id: str) -> ExtractedBlock:
        return next(b for b in self.blocks if b.block_id == block_id)

    def children(self, block_id: str) -> list[ExtractedBlock]:
        return [b for b in self.blocks if b.parent_id == block_id]

    def path(self, block_id: str) -> list[str]:
        """The numbers above a block and its own, outermost first: ['4', '4.1', '(a)']."""
        by_id, out, block = {b.block_id: b for b in self.blocks}, [], self.block(block_id)
        while block is not None:
            if block.numbering:
                out.append(block.numbering.label)
            block = by_id.get(block.parent_id or "")
        return out[::-1]
