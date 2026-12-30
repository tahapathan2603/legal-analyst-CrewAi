"""Where does each provision begin and end, and which one does it stand under? Code only.

Phase 1 has already read the numbers ("4.1"), their parents and the schedules. This groups its
blocks. One pass in reading order; a new provision starts at

  a number               "4.1 Either party may ..."
  a heading              "CONFIDENTIALITY"
  a schedule             "ANNEXURE A - LIST OF FITTINGS"
  the signatures         "IN WITNESS WHEREOF ..."
  recitals and the words that end them   "WHEREAS ...", "NOW THEREFORE ..."

and everything else goes on with the provision before it. Where that is only likely, the provision
gets a note. Nothing is split inside a block, and no number, heading or parent is made up.
"""

import re
from collections import Counter

from src.ingestion.numbering import parse_marker
from src.ingestion.structure import _CONTENTS_LINE, section_marker
from src.schemas.document import ExtractedBlock, ExtractedDocument
from src.schemas.provisions import Provision, ProvisionCollection, ProvisionNote
from src.schemas.understanding import DocumentUnderstanding
from src.understanding.assemble import HARD_TO_READ, titles
from src.understanding.profiles import KNOWN_ROLES, PROFILES, Profile, plain_name

_NOT_CONTENT = {"header": "page header", "footer": "page footer", "footnote": "footnote", "unknown": "place in the document unknown"}
_CAPTION = re.compile(r"\W*(?:by\s+and\s+)?(?:between|and|versus|vs?\.?|with|in the matter of)\W*", re.IGNORECASE)  # joins the parties; heads nothing
_DECISION_STARTS = re.compile(r"\W*(?:(?:common|final|interim|oral)\s+)?(?:j\s*u\s*d\s*g\s*e?\s*m\s*e\s*n\s*t|o\s*r\s*d\s*e\s*r)"
                              r"(?:\W+(?:(?:brief\s+)?facts|background|introduction|per\b.{1,60}))?\W*", re.IGNORECASE)  # Phase 1 may join two headings that follow each other
_AGREEMENT_TITLE = re.compile(r"(?:[A-Za-z&,/-]+\s+){1,6}(?:agreement|contract)|(?:agreement|contract)\s+for(?:\s+[A-Za-z&,/-]+){1,8}|(?:[A-Za-z&,/-]+\s+){1,4}deed|deed\s+of(?:\s+[A-Za-z&,/-]+){1,5}", re.IGNORECASE)
_STATUTE_TITLE = re.compile(r"\W*THE\s+(?:[A-Z(),&-]+\s+){1,10}(?:ACT|CODE|RULES|REGULATIONS|ORDINANCE|BILL),?\s+\d{4}\b")
_RECITAL = re.compile(r"\W*(?:and\s+)?whereas\b", re.IGNORECASE)
_AGREED = re.compile(r"\W*(?:now,?\s+(?:therefore|this|it\s+is)\b|it\s+is\s+(?:hereby\s+)?(?:mutually\s+)?agreed\b)", re.IGNORECASE)
_LETTER_ENDS = re.compile(r"\W*yours\s+(?:faithfully|sincerely|truly)\b", re.IGNORECASE)
_JUDGE_SIGNS = re.compile(r"\W*\([A-Z][A-Z.\s]{4,}\)|.*(?:\bJUDGE|\bJ\.|\bMEMBER\s*\([JT]\))\W*$", re.DOTALL)
LONG_FOR_A_WITNESS = 25  # words: a numbered paragraph longer than this, after the signatures, is text again
# These go on with what stands above them.
_GOES_ON = re.compile(r"\s*(?:[a-z\"“'‘]|(?i:provided|explanation|note|illustration|or|and|but)\b)")
_LOWER_CASE = re.compile(r"\s*[a-z]")
_MID_SENTENCE = re.compile(r"\s*(?:[a-z]{2}|[a-z]\s|[\"“:;,])")  # a line in bold or in a quotation, not a heading
_NOT_A_HEADING = re.compile(r"\b(?:shall|will|may|must|is|are|was|has|have|means?|includes?|agrees?|that)\b", re.IGNORECASE)
# "Brick Work - 1:6", "Charges of approx. Rs 24", "In this Code, unless ...", "The provisions of the following Acts, namely:"
_HEADS_NOTHING = re.compile(r"\d$|\b(?:approx|incl|nos?|rs|namely|following|under|that)$|^(?:in\s+this|in\s+case|if|where|when|unless|subject\s+to)\b", re.IGNORECASE)
_UNREAD_NUMBER = re.compile(r"\s*(\d{1,3})\s+[A-Z]")  # "28 An evaluation of ...", which Phase 1 did not take for a number
_RUN_IN = re.compile(r"\s*(?P<heading>[A-Z][^:.–—]{2,80}?)\s*(?:[:–—]|\.(?=\s))\s*(?P<rest>\S.*)", re.DOTALL)


def document_profile(document: ExtractedDocument, understanding: DocumentUnderstanding | None) -> tuple[Profile, str | None]:
    """The kind of document: as Phase 2 found it, or else as its own title says."""
    if understanding:
        c = understanding.classification
        return PROFILES[c.profile], c.document_type
    known = dict(titles(document))
    for b in document.blocks[:60]:  # the title may stand behind a stamp paper or a cover
        if b.block_id in known:
            return known[b.block_id], known[b.block_id].name
        if b.content_type == "heading" and _DECISION_STARTS.fullmatch(b.clean_text):
            return PROFILES["judicial"], "judgment or order"
        if b.content_type == "heading" and (title := " ".join(b.clean_text.split())) and _AGREEMENT_TITLE.fullmatch(title):
            return PROFILES["agreement"], title.lower()  # "Works and Supply Agreement": a kind without a list of its own
        if b.content_type == "heading" and _STATUTE_TITLE.match(b.clean_text):
            return PROFILES["statute"], PROFILES["statute"].name
    return PROFILES["general"], None


def _run_in_heading(text: str) -> str | None:
    """"Service of Notice: Unless otherwise ..." has a heading on the same line. "The Borrower shall: ..." has none."""
    if not (m := _RUN_IN.match(text)) or _NOT_A_HEADING.search(m["heading"]):
        return None
    words, stop = m["heading"].split(), text[m.end("heading"):].lstrip()[0] == "."
    if "\t" in m["heading"] or _HEADS_NOTHING.search(m["heading"]):
        return None
    return m["heading"].strip() if len(words) <= (5 if stop else 8) and len(words[-1]) >= (4 if stop else 1) else None


def _only_roles(text: str) -> bool:
    """"LESSOR", "(Witnesses)": who signs, not a new heading."""
    words = plain_name(text.strip("() ")).split()
    return bool(words) and all(w in KNOWN_ROLES or w.rstrip("es") == "witn" for w in words)


def _page_stamps(document: ExtractedDocument) -> set[str]:
    """Short lines that return on three pages or more, such as an e-signature stamp, wherever Phase 1 put them."""
    pages: dict[str, set[int]] = {}
    for b in document.blocks:
        if b.page_number and 0 < len(b.clean_text) <= 90:
            pages.setdefault(_stamp(b), set()).add(b.page_number)
    return {text for text, on in pages.items() if len(on) >= 3}


def _style(label: str) -> str:
    """'(b)' and '(iv)' look alike, '3' and '(3)' do not."""
    return re.sub(r"[a-z]+", "a", re.sub(r"[A-Z]+", "A", re.sub(r"\d+", "1", label)))


def _is_first(label: str) -> bool:
    return bool(re.search(r"(?:^|\W)(?:1|a|i)\W*$", label, re.IGNORECASE))


def _stamp(block: ExtractedBlock) -> str:
    return re.sub(r"\d+", "#", block.clean_text)


class _Finder:
    def __init__(self, document: ExtractedDocument, profile: Profile, attached: dict[str, str]):
        self.document, self.profile, self.attached = document, profile, attached
        self.blocks = {b.block_id: b for b in document.blocks}
        self.found: list[Provision] = []
        self.home: dict[str, Provision] = {}  # block id -> its provision
        self.left_out: dict[str, str] = {}
        self.under: Provision | None = None  # the unnumbered heading (or schedule) whose text we are in
        self.schedule: Provision | None = None
        self.rows: dict[str, Provision | None] = {}  # style of number -> what the last one of an outermost row stands under
        self.document_name: str | None = None
        self.misplaced: set[str] = set()  # blocks that Phase 1 took for the parent of a new row of numbers
        self.loose = False  # an unnumbered paragraph came since the last number
        self.unread = 0  # paragraphs that seem to have a number of their own, joined to the provision before
        numbered = [b for b in document.blocks if b.numbering and b.numbering.level and b.content_type != "list_item"]
        self.plain = not numbered and sum(b.content_type == "heading" for b in document.blocks) < 2  # neither numbers nor headings

    @property
    def current(self) -> Provision | None:
        return self.found[-1] if self.found else None

    def _start(self, block: ExtractedBlock, kind="provision", number=None, heading=None, parent=None, basis=None) -> Provision:
        p = Provision(provision_id=f"P{len(self.found) + 1:04d}", kind=kind, number=number, heading=heading, original_text="", source_block_ids=[block.block_id],
                      parent_id=parent.provision_id if parent else None, parent_basis=basis if parent else None, attached_document=self.document_name,
                      schedule_id=self.schedule.provision_id if self.schedule and kind == "provision" else None)
        self.found.append(p)
        self.home[block.block_id] = p
        self.loose = False
        return p

    def _add(self, block: ExtractedBlock) -> None:
        self.current.source_block_ids.append(block.block_id)
        self.home[block.block_id] = self.current

    def _note(self, p: Provision, code: str, message: str) -> None:
        """One note of each kind: the first says enough."""
        if not any(n.code == code for n in p.notes):
            p.notes.append(ProvisionNote(code=code, message=message))

    def _only_headings(self) -> bool:
        """Nothing but heading lines so far, so the next text or heading belongs to them."""
        return all(self.blocks[i].content_type == "heading" for i in self.current.source_block_ids)

    # --- one block -------------------------------------------------------------------------

    def take(self, block: ExtractedBlock) -> None:
        marker = section_marker(block.text) if block.section_marker else None
        if block.block_id in self.attached:  # another document in the same file
            self.document_name, self.under, self.schedule, self.rows = self.attached[block.block_id], None, None, {}
            self._start(block, "opening", heading=block.clean_text if block.content_type == "heading" else None)
        elif block.continues_id and self.home.get(block.continues_id) is self.current is not None:
            self._add(block)
        elif marker and marker != "signature":
            self.under = self.schedule = None
            self.schedule = self.under = self._start(block, "schedule", heading=block.clean_text)
            self.rows = {}
        elif marker == "signature" or self._closing(block):
            self._add(block) if self.current and self.current.kind == "signature" else self._start(block, "signature")
            self.under = self.schedule = None
        elif self.current and self.current.kind == "signature" and (block.content_type != "heading" or _only_roles(block.clean_text)) and not (
                block.numbering and len(block.text.split()) > LONG_FOR_A_WITNESS):
            self._add(block)  # names, addresses, witnesses 1 and 2
        elif block.numbering and block.content_type != "list_item":
            self._numbered(block)
        elif block.content_type == "heading" and not (self.current and self.current.kind != "schedule" and _MID_SENTENCE.match(block.text)):
            self._heading(block)
        else:
            self._text(block)

    def _closing(self, block: ExtractedBlock) -> bool:
        """The end of a letter or a judgment. Phase 1 knows only the signatures of agreements."""
        if self.profile.category == "correspondence":
            return bool(_LETTER_ENDS.match(block.text))
        return (self.profile.category == "judicial" and any(p.number for p in self.found) and not block.numbering
                and len(block.clean_text) <= 120 and bool(_JUDGE_SIGNS.match(block.text)))

    def _numbered(self, block: ExtractedBlock) -> None:
        label, typed = block.numbering.label, block.numbering.source == "typed"
        marker = parse_marker(block.text) if typed else None
        rest = block.text[marker.end:] if marker else block.text
        heading = (" ".join(rest.split()) or None) if block.content_type == "heading" else _run_in_heading(rest)
        parent, basis = self.home.get(block.parent_id or ""), "numbering"
        plain, before, note = label.rstrip(".)").isdigit(), self.current, None
        if parent and plain and re.fullmatch(r"\(?[A-Za-z]{1,6}[.)]?", parent.number or "") and (
                block.parent_id in self.misplaced or block.content_type == "heading" or self.loose):
            # Recitals (A) to (L), then clause 1: a new row of numbers, not a list inside (L).
            self.misplaced.add(block.parent_id)
            parent = None
            if self.under is not self.schedule:
                self.under = self.schedule
        if parent is None:
            parent, basis = self._above(label, plain, block), "heading"
            if parent is None and before and before.number and block.numbering.level is None and block.content_type != "heading":
                note = f"The numbers do not show where '{label}' belongs. It follows '{before.number}' ({before.provision_id}) and may be part of it."
        p = self._start(block, number=label, heading=heading, parent=parent, basis=basis)
        if note:
            self._note(p, "parent_uncertain", note)
        if marker and re.match(r"\d", rest):
            self._note(p, "number_uncertain", f"The number was read as '{label}', but another figure follows it directly. Compare it with the page.")

    def _above(self, label: str, plain: bool, block: ExtractedBlock) -> Provision | None:
        """The heading or schedule an outermost number stands under. Phase 1 looks at numbers only."""
        style, under = _style(label), self.under
        goes_on = style in self.rows and not _is_first(label)
        if goes_on and under is not self.rows[style] and self.current is not under:
            under = self.rows[style]  # 10 after 9, although headings with text of their own (a quoted agreement) stood between
        elif under is not self.schedule and self.current is not under and not goes_on and (block.content_type == "heading" or not plain):
            if block.content_type == "heading":
                under = self.schedule  # "5. NOTICES" stands beside an unnumbered heading, not inside its text
            else:
                return None  # a list somewhere in the text: (b) after paragraph 12
        elif under is not None and under is not self.schedule and self.current is under and not self._only_headings() and block.content_type == "heading":
            under = self.schedule  # RECITALS, their text, then "1. DEFINITIONS"
        elif not plain and block.numbering.level is None and self.current is not under and not goes_on:
            return None
        self.under = self.rows[style] = under
        return under

    def _heading(self, block: ExtractedBlock) -> None:
        text, now = block.clean_text, self.current
        opening = now is not None and now.kind == "opening"
        if now is None:
            self._start(block, "opening", heading=text)
        elif _AGREED.match(text):
            self.under = self.schedule
            self._start(block, heading=text, parent=self.schedule, basis="heading")
        elif _CAPTION.fullmatch(text) or (opening and text.startswith(("[", "("))) or (opening and self.profile.category == "judicial" and self.document_name is None and not _DECISION_STARTS.fullmatch(text)):
            self._add(block)
        elif opening and self._only_headings():
            self._add(block)  # a title over two lines
        elif self._only_headings() and (now.kind == "schedule" or now.number is None or not now.heading) and now.kind != "signature":
            self._add(block)  # "SCHEDULE I" / "Description of the flat"; "CHAPTER II" / "TRADE UNIONS"
            now.heading = f"{now.heading or ''} {text}".strip()
        else:
            self.under = self._start(block, heading=text, parent=self.schedule, basis="heading")

    def _text(self, block: ExtractedBlock) -> None:
        now = self.current
        if now is None:
            self._start(block, "opening")
        elif _RECITAL.match(block.text) and now.kind != "schedule" and not (now.kind == "provision" and self._only_headings()):
            self._start(block, parent=self.schedule, basis="heading")
        elif _AGREED.match(block.text) and now.kind in ("opening", "provision") and not (now.kind == "provision" and self._only_headings()):
            self.under = self.schedule
            self._start(block, parent=self.schedule, basis="heading")
        elif self.plain and now.kind == "opening":
            self._start(block)
            self._note(self.current, "boundary_uncertain", "The document has neither numbers nor headings, so each paragraph is taken for one provision.")
        elif self.plain and block.content_type == "paragraph" and not self._goes_on(block):
            self._start(block)
            self._note(self.current, "boundary_uncertain", "The document has neither numbers nor headings, so each paragraph is taken for one provision.")
        elif now.number is None or self._only_headings() or block.content_type in ("table", "list_item"):
            self._add(block)
        elif self._goes_on(block):
            self._add(block)
            if now.parent_basis == "numbering" and now.number.startswith("(") and not _LOWER_CASE.match(self.blocks[now.source_block_ids[-2]].text[-1:]):
                self._note(now, "boundary_uncertain", f"\"{block.clean_text[:50]}\" follows '{now.number}' without a number. It may belong to the provision above it.")
        elif self.profile.category == "correspondence":
            self._start(block)  # a letter goes on after its list: "You are called upon to pay ..."
        else:
            self._add(block)
            if self.profile.category != "judicial":  # there, paragraphs of several parts are the rule
                self._note(now, "boundary_uncertain", f"\"{block.clean_text[:50]}\" has no number. It is taken as part of '{now.number}', but may stand alone.")
        if (m := _UNREAD_NUMBER.match(block.text)) and block.content_type == "paragraph" and self.current.source_block_ids[-1] == block.block_id != self.current.source_block_ids[0]:
            self.unread += 1
            self._note(self.current, "boundary_uncertain", f"\"{block.clean_text[:50]}\" may begin a provision of its own, numbered {m[1]}. The number was not recognised.")
        self.loose = True

    def _goes_on(self, block: ExtractedBlock) -> bool:
        before = self.blocks[self.current.source_block_ids[-1]].text.rstrip()
        return bool(_GOES_ON.match(block.text) or re.search(r"[,:;–—-]$", before))

    # --- all of them -----------------------------------------------------------------------

    def run(self) -> list[Provision]:
        stamps = _page_stamps(self.document)
        for block in self.document.blocks:
            if not block.text.strip():
                continue  # a picture
            reason = _NOT_CONTENT.get(block.content_type) or ("repeated on every page" if _stamp(block) in stamps and block.block_id not in self.attached else None) \
                or ("table of contents" if _CONTENTS_LINE.search(block.text.strip()) else None)
            if reason:
                self.left_out[block.block_id] = reason
            else:
                self.take(block)
        for p in self.found:
            own = [self.blocks[i] for i in p.source_block_ids]
            p.original_text = "\n".join(b.text for b in own)
            p.page_numbers = sorted({b.page_number for b in own if b.page_number})
        self._short_headings()
        self._warnings()
        return self.found

    def _short_headings(self) -> None:
        """"2. LOAN" over 2.1 and 2.2 is a heading, although it is too short or too plain for Phase 1 to say so."""
        parents = {p.parent_id for p in self.found if p.parent_basis == "numbering"}
        for p in self.found:
            if p.number and not p.heading and len(p.source_block_ids) == 1 and p.provision_id in parents:
                block = self.blocks[p.source_block_ids[0]]
                marker = parse_marker(block.text) if block.numbering.source == "typed" else None
                rest = " ".join(block.text[marker.end if marker else 0:].split())
                if rest and len(rest.split()) <= 8 and rest[0].isupper() and rest[-1] not in ".,;:" and not _NOT_A_HEADING.search(rest):
                    p.heading = rest

    def _warnings(self) -> None:
        """What Phase 1 noticed, and what the finished list shows."""
        for w in self.document.warnings:
            for p in {self.home[i].provision_id: self.home[i] for i in w.block_ids if i in self.home}.values():
                if w.level == "warning" or w.code == "number_skipped":
                    self._note(p, w.code, w.message)
        for page in lost_pages(self.document):
            if before := [p for p in self.found if p.page_numbers and p.page_numbers[0] < page]:
                before[-1].incomplete = True
                self._note(before[-1], "page_missing", f"Page {page} could not be read. This provision may go on there, and others may be missing.")
        same = Counter((p.schedule_id, p.attached_document, p.parent_id, p.number) for p in self.found if p.number and (p.parent_id or not p.notes))
        for p in self.found:
            own = [self.blocks[i] for i in p.source_block_ids]
            if same[(p.schedule_id, p.attached_document, p.parent_id, p.number)] > 1:
                self._note(p, "number_repeated", f"The number '{p.number}' appears more than once in this place.")
            if any(b.confidence is not None and b.confidence < HARD_TO_READ for b in own) and not any(n.code == "low_confidence" for n in p.notes):
                self._note(p, "hard_to_read", "The scan is hard to read here. Compare the text with the page.")
            if any(b.tracked_changes for b in own):
                self._note(p, "tracked_change", "The Word file has a change here that nobody has accepted or rejected.")
            if any(cell and len(cell.split()) > 15 for b in own if b.table for row in b.table.rows for cell in row):
                self._note(p, "table_with_text", "A table here holds whole sentences. They are not split into provisions.")


def lost_pages(document: ExtractedDocument) -> list[int]:
    return [p.page_number for p in document.pages if p.status in ("not_read", "failed")]


def find_provisions(document: ExtractedDocument, understanding: DocumentUnderstanding | None = None) -> ProvisionCollection:
    """All provisions, not classified yet. `understanding` (Phase 2) tells the kind of document and which others are attached."""
    if understanding and understanding.document_id != document.document_id:
        raise ValueError("The understanding belongs to another document")
    profile, name = document_profile(document, understanding)
    attached = {p.sources[0].block_id: p.document_type for p in understanding.classification.parts} if understanding else {}
    finder = _Finder(document, profile, attached)
    provisions = finder.run()
    limits = []
    if pages := lost_pages(document):
        limits.append(f"Pages {', '.join(map(str, pages))} could not be read, so provisions may be missing.")
    limits += list(dict.fromkeys(w.message for w in document.warnings if w.level == "warning" and w.code != "low_confidence"))
    if unsure := sum(w.code == "low_confidence" for w in document.warnings):
        limits.append(f"{unsure} places of the scan are hard to read. The provisions they stand in are marked.")
    if finder.unread:
        limits.append(f"{finder.unread} paragraphs seem to begin with a number that was not recognised. They were joined to the provision before them.")
    found = any(p.kind == "provision" for p in provisions)
    if not found:
        limits.append("No provisions were found.")
    collection = ProvisionCollection(
        document_id=document.document_id, file_name=document.metadata.file_name, document_type=name,
        called="clause" if profile.category == "agreement" else "section" if profile.key == "statute" else "paragraph",
        status="nothing_found" if not found else "partial" if pages or document.status != "complete" else "complete",
        limitations=limits, provisions=provisions, left_out=finder.left_out)
    collection.check_against(document)
    return collection
