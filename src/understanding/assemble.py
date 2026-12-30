"""From the model's answers to a DocumentUnderstanding. Code only.

  accept_classification   the type, if the words given as evidence are in the document
  Notes.add_part          the answer about one part: every item is checked, then merged with the others
  Notes.overview_material what the overview is written from: accepted items only
  accept_overview         purpose and summary, sentence by sentence
  assemble                everything together, with what is missing and what was not read

An item that fails a check goes to `withheld` with the reason. It is never repaired by guessing.
"""

import re
from collections.abc import Iterable, Sequence
from itertools import combinations

from src.schemas.document import ExtractedDocument
from src.schemas.understanding import (
    Alternative,
    Coverage,
    DocumentClassification,
    DocumentFact,
    DocumentPart,
    DocumentParty,
    DocumentPurpose,
    DocumentSummary,
    DocumentUnderstanding,
    ExtractedEntity,
    ImportantTopic,
    MissingInformation,
    PartyRole,
    Statement,
    UnderstandingWarning,
    WithheldItem,
)
from src.schemas.understanding_answers import ClassificationAnswer, OverviewAnswer, PartAnswer
from src.understanding.patterns import blanks, find_entities, normalised
from src.understanding.profiles import OPPOSITE_ROLES, PROFILES, Profile, find_profile, names_a_document, opposed, plain_name, plain_role, profile_of_title
from src.understanding.reading import Part, estimated_tokens, readable_blocks
from src.understanding.sources import Sources
from src.understanding.wording import category_of, certainty_of, kind_of

# Phase 1 found that content is missing, not just that something is unusual.
INCOMPLETE = frozenset({"scanned_page", "page_failed", "ocr_failed", "ocr_found_nothing", "pages_missing", "text_lost", "table_incomplete", "old_indian_font"})
_NOTHING = re.compile(r"(?:none|null|nil|n/?a|unknown|unspecified|-*|(?:is\s+)?not\s+(?:explicitly\s+)?(?:stated|specified|mentioned|given|provided|found|available|applicable|"
                      r"known|named|identified)\b[\w\s]{0,40})\.?", re.IGNORECASE)
_OTHER_NAME = re.compile(r"\b(?:formerly|earlier|previously|also|now)\s+(?:known|called)\s+as\s+(?P<name>(?:M/s\.?\s*)?[A-Z][\w.&'’-]*(?:\s+(?:[A-Z][\w.&'’-]*|and|of|&)){0,7})")
_COMPANY_END = re.compile(r"^.*?\b(?:Limited|Ltd\.?|LLP)(?!\w)")
HARD_TO_READ = 0.75  # OCR score, 0 to 1
_TITLE = re.compile(r"^(?:(?:mr|mrs|ms|dr|sh|shri|sri|smt|kum|km|m/s|adv|hon'?ble|justice)\b\.?\s*)+", re.IGNORECASE)
_KIND_TO_ENTITY = {"individual": "person", "company": "organisation", "government": "government_body", "court": "court"}
_NAME_TO_ENTITY = _KIND_TO_ENTITY | {"address": "address", "property": "property"}
_LAW = re.compile(r"\b(?:act|code|rules|regulations|ordinance)\b(?:\W+\d{4})?\W*$", re.IGNORECASE)
# "Unclear" is for what the document leaves open. That something is not in this part of it says nothing about the document.
_ABSENCE = re.compile(r"\bexcerpt|\bprovided text|\bthis part\b|\bin the text\b|\bnot (?:\w+ )?(?:specified|provided|given|defined|detailed|named|mentioned|included|present|stated|"
                      r"shown|explained|clear from)\b|\b(?:does|do|did) not (?:\w+ )?(?:define|specify|state|mention|provide|give|detail|name|include|say)\b|\bno (?:\w+ ){0,3}(?:is|are) "
                      r"(?:given|provided|specified|stated|mentioned)\b|\bmissing\b", re.IGNORECASE)
_OPEN = re.compile(r"\bblank|\bempty|\bunfilled|\bnot filled|\bleft open|\bunticked|\bnot ticked|\bcontradict|\binconsisten|\bconflict|\bdiffer|\bambigu|_{3}", re.IGNORECASE)
LISTS = frozenset({"charges", "penalties", "legislation", "obligations", "powers", "facts", "directions", "orders", "appointments", "counsel", "reasoning"})  # more than one is usual
COPIED_WORDS = 8  # an "unclear" entry this long that stands in the document word for word is a clause, not a remark
_BETTER = {"stated": 0, "paraphrased": 1, "inferred": 2}


def snake(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _same(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u0D7F%]+", " ", text).strip().casefold()


def _only_blanks(text: str) -> bool:
    return bool(re.search(r"_|\.{3}|…", text)) and not re.search(r"[^\W_]", text)


# --- Classification ------------------------------------------------------------------------

def titles(document: ExtractedDocument) -> list[tuple[str, Profile]]:
    """Blocks that are nothing but the name of a kind of document: "RENT AGREEMENT"."""
    return [(b.block_id, p) for b in readable_blocks(document) if b.content_type in ("heading", "paragraph")
            and (p := profile_of_title(b.clean_text)) is not None]


def possible_documents(document: ExtractedDocument) -> list[tuple[str, str]]:
    """(block, title) for headings at the top of a later page that name a kind of document: a loan file
    can hold the agreement, a surrender letter and an insurance form. The model is asked about each."""
    out, seen, tops = [], set(), {}
    body = [b for b in readable_blocks(document) if b.content_type not in ("header", "footer", "footnote")]
    own = {_same(b.clean_text) for b in body[:8]}
    for b in body:
        if b.page_number and b.page_number > 1:
            tops.setdefault(b.page_number, []).append(b)
    for blocks in tops.values():
        for b in blocks[:3]:
            title = b.clean_text
            if b.content_type == "heading" and not b.numbering and names_a_document(title) and _same(title) not in own | seen:
                seen.add(_same(title))
                out.append((b.block_id, title))
                break
    return out


def accept_classification(answer: ClassificationAnswer, sources: Sources, warnings: list[UnderstandingWarning]) -> tuple[DocumentClassification, list[str]]:
    """The classification, and what was wrong with the answer (for one more try)."""
    document, problems = sources.document, []
    shown = [b.block_id for b in readable_blocks(document)]
    evidence = []
    for e in answer.evidence:
        found, _ = sources.locate(e.words, sources.ids([e.block_id], shown), shown) if len(e.words.strip()) >= 3 else ([], False)
        if found:
            evidence.append(sources.reference(found[0], e.words))
        else:
            problems.append(f"evidence \"{e.words[:60]}\" is not in block {e.block_id}: copy the words exactly")
    category, kind, certainty = category_of(answer.category), (answer.document_type or "").strip() or None, certainty_of(answer.certainty)
    alternatives = [Alternative(document_type=a.document_type, reason=a.reason) for a in answer.alternatives]
    if category != "unknown" and not evidence:
        alternatives.insert(0, Alternative(document_type=kind or category, reason="The model's answer, but it could not show words of the document for it."))
        category, kind, certainty = "unknown", None, "unclear"
    if category == "unknown":
        certainty = "unclear"

    parts, starts, named = [], set(), titles(document)
    # An attached document needs a title of its own: a schedule is not one, whatever the model says.
    # The main document's own title may stand on page 2, behind a cover or a stamp paper.
    own = {e.block_id for e in evidence}
    possible = {i: title for i, title in possible_documents(document) if i not in own and plain_name(title) != plain_name(kind or "")}
    may_start = {*possible, *(i for i, _ in named if shown.index(i) >= 8)}
    for s in answer.sub_documents:
        ids = sources.ids([s.first_block_id], shown)
        if category != "mixed" and not (ids and ids[0] in may_start - own):
            continue
        if ids and ids[0] not in starts:
            starts.add(ids[0])
            parts.append(DocumentPart(document_type=s.document_type, profile=find_profile(s.document_type, "mixed").key, sources=sources.references(ids)))
        elif not ids:
            problems.append(f"sub-document \"{s.document_type}\" starts at {s.first_block_id}, which is not a block of the document")
    parts.sort(key=lambda p: shown.index(p.sources[0].block_id))
    if category == "mixed" and len(parts) < 2:
        problems.append("category is mixed, but fewer than two sub_documents with a first block were named")
        certainty = "unclear"

    first = next((p for i, p in named if shown.index(i) < 8), None)
    if first and category not in ("mixed", "unknown") and first.category != category:
        warnings.append(UnderstandingWarning(code="title_disagrees", block_ids=[i for i, p in named if p == first][:1], message=(
            f"The document calls itself a {first.name}, but it was classified as {kind or category}. Check the type.")))
        alternatives.append(Alternative(document_type=first.name, reason="This is the title the document gives itself."))
        certainty = "unclear"
    others = possible | {i: p.name for i, p in named if first and p.category != first.category}
    others = {i: name for i, name in others.items() if i not in starts}
    if others and category != "mixed":
        warnings.append(UnderstandingWarning(code="second_document", level="notice", block_ids=list(others), message=(
            "The file may hold another document: " + "; ".join(f"\"{name}\" seems to start at {i}" for i, name in others.items()) + ".")))
    profile = find_profile(kind, category) if category in ("agreement", "judicial", "correspondence", "other_legal") else PROFILES["general"]
    return DocumentClassification(category=category, document_type=kind, profile=profile.key, certainty=certainty, evidence=evidence,
                                  reasoning=answer.reasoning, alternatives=alternatives, parts=parts), problems


def document_at(classification: DocumentClassification, block_id: str, sources: Sources) -> DocumentPart | None:
    """Which document of the file this block belongs to. None: the main one."""
    here = [p for p in classification.parts if sources.blocks[p.sources[0].block_id].sequence <= sources.blocks[block_id].sequence]
    return here[-1] if here else None


def profile_at(classification: DocumentClassification, block_id: str, sources: Sources) -> Profile:
    part = document_at(classification, block_id, sources)
    return PROFILES[part.profile if part else classification.profile]


# --- Parts -----------------------------------------------------------------------------------

class Notes:
    """What was accepted so far, over all parts."""

    def __init__(self, sources: Sources, classification: DocumentClassification):
        self.sources, self.classification = sources, classification
        self.parties: dict[str, DocumentParty] = {}
        self.facts: dict[tuple[str, str], DocumentFact] = {}
        self.names: dict[tuple[str, str], ExtractedEntity] = {}
        self.topics: dict[str, ImportantTopic] = {}
        self.unclear: list[Statement] = []
        self.blank: dict[str, list[str]] = {}  # field -> blocks where the document leaves it open
        self.warnings: list[UnderstandingWarning] = []
        self.withheld: list[WithheldItem] = []
        self.read: set[str] = set()

    def add_part(self, part: Part, answer: PartAnswer) -> None:
        profile, shown = profile_at(self.classification, part.block_ids[0], self.sources), part.block_ids
        for item in answer.parties:
            self._party(item, shown)
        for item in answer.facts:
            self._fact(item, shown, profile)
        for item in answer.names:
            self._name(item, shown)
        for item in answer.topics:
            self._topic(item, shown)
        for item in answer.unclear:
            if reason := self._not_unclear(item, shown):
                self._withhold("uncertainty", item.text, item.block_ids, reason)
            elif statement := self.statement("uncertainty", item.text, item.block_ids, shown):
                self.unclear.append(statement)
        self.read |= set(shown)

    def _withhold(self, kind: str, text: str, cited: Iterable[str], reason: str) -> None:
        self.withheld.append(WithheldItem(kind=kind, text=text, cited_blocks=list(map(str, cited)), reason=reason))

    def _not_done_yet(self, what: str, block: str) -> None:
        self.warnings.append(UnderstandingWarning(code="own_words_shown", level="notice", block_ids=[block], message=(
            f"The model reported something as done that {block} only orders or promises: {what}. The document's own words are shown instead.")))

    def _not_unclear(self, item, shown: Sequence[str]) -> str | None:
        if _ABSENCE.search(item.text) and not _OPEN.search(item.text):
            return "it says only that something is not in this part of the document"
        if len(item.text.split()) >= COPIED_WORDS and not any(blanks(item.text)) and self.sources.holding(item.text, shown):
            return "it repeats a clause and does not say what is unclear in it"
        return None

    def _corrected(self, what: str, blocks: list[str]) -> None:
        self.warnings.append(UnderstandingWarning(code="source_corrected", level="notice", block_ids=blocks, message=(
            f"The model named another block as the source of {what}. The words are in {', '.join(blocks)} only.")))

    def _merge_sources(self, item, new) -> None:
        have = {s.block_id for s in item.sources}
        item.sources.extend(s for s in new if s.block_id not in have)

    def statement(self, kind: str, text: str, named: Iterable[str], shown: Sequence[str], make: type[Statement] = Statement) -> Statement | None:
        named, text = list(named), text.strip()
        if not text:
            return None
        support = self.sources.support(text, self.sources.ids(named, shown), shown)
        problem = support.problem
        # "VIKRAM SAMPLE" in a form is the borrower, although the row does not say so.
        people = [plain_role(r.role) for p in self.parties.values() if p.name and self.sources.holding(p.name, support.block_ids) for r in p.roles if r.basis == "stated"]
        if not problem and (role := self.sources.another_party(text, support.block_ids, people)):
            problem = f"it speaks of the {role}, but the cited blocks speak of the other side"
        parties = [p.name for p in self.parties.values() if p.name]
        if not problem and kind != "uncertainty" and (word := self.sources.name_not_in(text, support.block_ids, parties)):
            problem = f"the cited blocks do not name \"{word}\""
        if problem:
            self._withhold(kind, text, named, problem)
            return None
        if kind != "uncertainty" and (block := self.sources.told_as_done(text, support.block_ids)):
            self._not_done_yet(f"\"{text[:80]}\"", block)
            return make(text=self.sources.own_words(block), sources=self.sources.references([block]))
        return make(text=text, sources=self.sources.references(support.block_ids))

    def _party(self, a, shown: Sequence[str]) -> None:
        ids, name = self.sources.ids(a.block_ids, shown), (a.name or "").strip()
        kind = kind_of(a.kind) if kind_of(a.kind) not in ("address", "property") else "unknown"
        roles = list(dict.fromkeys(r.strip().lower().replace("_", " ") for r in a.roles if r.strip()))
        if _only_blanks(name) or _NOTHING.fullmatch(name) or re.sub(r"^(?:the|said) ", "", _same(name)) in {_same(r) for r in roles}:
            name = ""  # "the Tenant" is a role, not a name
        if name:
            found, corrected = self.sources.locate(name, ids, shown)
            if not found and (bare := _TITLE.sub("", name)) != name:  # "Mr." added by the model
                name, (found, corrected) = bare, self.sources.locate(bare, ids, shown)
            if not found and _same(_TITLE.sub("", name)) in self.parties:
                return  # "found so far", repeated without a place: nothing new
            if not found:
                return self._withhold("party", name, a.block_ids, "this name is not in the cited blocks")
            if corrected:
                self._corrected(f"the party \"{name}\"", found)
            ids = found + [i for i in ids if i not in found]
        elif not ids or not roles:
            return self._withhold("party", ", ".join(roles) or "(no name)", a.block_ids, "it has neither a name nor a role with a source")
        checked = [PartyRole(role=r, basis="stated" if self.sources.holding(r, ids) or self.sources.holding(f"{r}s", ids) else "inferred") for r in roles]
        key = _same(_TITLE.sub("", name)) if name else f"({roles[0]})"
        if old := self.parties.get(key):
            self._merge_sources(old, self.sources.references(ids, name))
            for role in checked:
                same = next((r for r in old.roles if r.role == role.role), None)
                if same is None:
                    old.roles.append(role)
                elif role.basis == "stated":
                    same.basis = "stated"
            if old.kind == "unknown":
                old.kind = kind
        else:
            self.parties[key] = DocumentParty(name=name or None, kind=kind, roles=checked, sources=self.sources.references(ids, name))

    def _fact(self, a, shown: Sequence[str], profile: Profile) -> None:
        field, value, ids = snake(a.field), a.value.strip(), self.sources.ids(a.block_ids, shown)
        if not field or _NOTHING.fullmatch(value):
            return  # "not specified" is not a fact: code lists what is missing
        if _only_blanks(value):
            self.blank.setdefault(field, []).extend(ids)
            return
        found, corrected = self.sources.locate(value, ids, shown)
        if (found and self.sources.not_ticked(value, found)) or (not found and self.sources.only_empty_boxes(value, ids)):
            self.blank.setdefault(field, []).extend(found or ids)
            return self._withhold("fact", f"{field}: {value}", a.block_ids, "the box beside it is not ticked, or could not be read")
        if not found and len(value) <= 160 and _ABSENCE.search(value):
            self.blank.setdefault(field, []).extend(ids)  # "Guarantor (name not specified)" says what is missing, not what is there
            return
        same = None if found else self.sources.as_written(normalised(value), ids)
        note = (a.note or "").strip() or None
        if a.inferred or not (found or same):
            support = self.sources.support(value, ids or found, shown)
            if support.problem:
                return self._withhold("fact", f"{field}: {value}", a.block_ids, support.problem)
            basis = "inferred" if a.inferred else "paraphrased"
            blocks = support.block_ids
            if len(blocks) == 1 and (missing := self.sources.parties_not_in(value, blocks)):
                # Who has the right may be the wrong way round: the clause speaks for itself.
                self.warnings.append(UnderstandingWarning(code="own_words_shown", level="notice", block_ids=blocks, message=(
                    f"For {field}, the model's sentence named the {' and the '.join(missing)}, which {blocks[0]} does not. The document's own words are shown instead.")))
                value, basis, note = self.sources.own_words(blocks[0]), "stated", None
            elif block := self.sources.told_as_done(value, blocks):
                self._not_done_yet(field, block)
                blocks, value, basis, note = [block], self.sources.own_words(block), "stated", None
            if basis == "inferred" and not note:
                note = "The model concluded this. The document does not say it in these words."
        else:
            basis, note = "stated", None
            blocks, value = (found, value) if found else ([same[0]], same[1])
            if corrected:
                self._corrected(f"{field} (\"{value}\")", found)
        fact = DocumentFact(field=field, value=value, normalised=normalised(value), basis=basis, note=note, expected=field in profile.fields,
                            line=next((line for i in blocks if (line := self.sources.line(value, i))), None),
                            sources=self.sources.references(blocks, value))
        key = (field, fact.normalised or _same(value))
        if old := self.facts.get(key):
            self._merge_sources(old, fact.sources)
            if _BETTER[basis] < _BETTER[old.basis]:
                old.basis, old.note, old.value = basis, note, value
        else:
            self.facts[key] = fact

    def _name(self, a, shown: Sequence[str]) -> None:
        value = re.sub(r"^\W*(?:formerly|earlier|previously|also|now)\s+(?:known|called)\s+as\s+", "", a.value.strip(), flags=re.IGNORECASE)
        if not value or _only_blanks(value):
            return
        if _LAW.search(value):
            return  # a law, whatever the model calls it: code finds those itself (src/understanding/patterns.py)
        kind = _NAME_TO_ENTITY.get(kind_of(a.type))
        found, _ = self.sources.locate(value, self.sources.ids(a.block_ids, shown), shown)
        if not found and _same(_TITLE.sub("", value)) in self.parties:
            return
        if not found:
            return self._withhold(kind or "name", value, a.block_ids, "these words are not in the cited blocks")
        if kind is None:
            return self._withhold("name", value, a.block_ids, f"what kind of name this is was not said (\"{a.type}\")")
        self.add_entity(kind, value, found, "model")

    def add_entity(self, kind: str, value: str, blocks: Sequence[str], found_by: str, normal: str | None = None, note: str | None = None) -> None:
        key = (kind, normal or _same(_TITLE.sub("", value) if kind == "person" else value))
        if old := self.names.get(key):
            self._merge_sources(old, self.sources.references(blocks, value))
        else:
            self.names[key] = ExtractedEntity(entity_type=kind, value=value, normalised=normal, found_by=found_by, note=note,
                                              sources=self.sources.references(blocks, value))

    def _topic(self, a, shown: Sequence[str]) -> None:
        start, end = self.sources.ids([a.from_block], shown)[:1], self.sources.ids([a.to_block], shown)[:1]
        name = a.topic.strip()
        if not name or not start or not end or shown.index(start[0]) > shown.index(end[0]):
            return self._withhold("topic", name, [a.from_block, a.to_block], "it names no run of blocks in the document")
        blocks = shown[shown.index(start[0]):shown.index(end[0]) + 1]
        old = self.topics.get(_same(name))
        ids = sorted({*blocks, *(old.source_block_ids if old else ())}, key=lambda i: self.sources.blocks[i].sequence)
        pages = sorted({p for i in ids if (p := self.sources.blocks[i].page_number) is not None})
        self.topics[_same(name)] = ImportantTopic(topic=old.topic if old else name, source_block_ids=ids, page_numbers=pages)

    # --- What the next request is told ---

    def known_parties(self) -> str:
        """Only roles the document states: told of a guess, the next answers repeat it."""
        def role(p: DocumentParty) -> str:
            return ", ".join(r.role for r in p.roles if r.basis == "stated")
        named = [f"{p.name}{f' ({role(p)})' if role(p) else ''}" for p in self.parties.values() if p.name]
        return "; ".join(named[:8])

    def overview_material(self, tokens: int) -> tuple[str, int]:
        """(accepted items as lines, how many facts did not fit)."""
        def where(sources) -> str:
            return "[" + ", ".join(s.block_id for s in sources[:4]) + "]"
        parties = [f"- {p.name or 'not named'}: {', '.join(r.role for r in p.roles) or 'role unknown'} {where(p.sources)}" for p in self.parties.values()]
        topics = [f"- {t.topic} [{t.source_block_ids[0]} to {t.source_block_ids[-1]}]" for t in self.topics.values()]
        unclear = [f"- {s.text} {where(s.sources)}" for s in self.unclear]
        evidence = [f"- \"{s.quote}\" [{s.block_id}]" for s in self.classification.evidence[:3]]
        lines = ["WORDS THAT SHOW THE TYPE:", *evidence, "PARTIES:", *parties[:20], "TOPICS:", *topics[:30], "UNCLEAR:", *(unclear[:8] or ["- nothing noted"]), "FACTS:"]
        room, left = tokens - estimated_tokens("\n".join(lines)), 0
        for f in sorted(self.facts.values(), key=lambda f: not f.expected):
            value = f.line if f.line and len(f.value) < 40 else f.value  # with its label: which of two rates this is
            if f.basis == "stated" and (duty := self.sources.duty(f.value, f.source_block_ids[0])):
                value = f"{value} (the document says: \"{duty}\")"  # ordered or agreed, not done
            line = f"- {f.field}: {value}{' (inferred)' if f.basis == 'inferred' else ''} {where(f.sources)}"
            room -= estimated_tokens(line)
            if room < 0:
                left += 1
            else:
                lines.append(line)
        return "\n".join(lines), left


def accept_overview(answer: OverviewAnswer, notes: Notes) -> dict:
    """The accepted sentences. A purpose that fails its check is None, not a guess."""
    shown = [i for i in notes.sources.blocks if i in notes.read]

    def accept(kind: str, items, make=Statement) -> list:
        return [s for a in items if (s := notes.statement(kind, a.text, a.block_ids, shown, make))]

    return {"purpose": next(iter(accept("purpose", [answer.purpose], DocumentPurpose)), None),
            "subject_matter": next(iter(accept("subject matter", [answer.subject_matter])), None),
            "events": accept("event", answer.events), "summary": DocumentSummary(sentences=accept("summary", answer.summary))}


# --- Everything together --------------------------------------------------------------------------

def not_analysed(document: ExtractedDocument) -> DocumentUnderstanding:
    """Nothing could be read, so nothing is said about it."""
    return DocumentUnderstanding(
        document_id=document.document_id, file_name=document.metadata.file_name, status="not_analysed",
        limitations=["No text could be read from this file, so it was not analysed. If it is a scan, read it with OCR switched on."],
        classification=DocumentClassification(category="unknown", document_type=None, profile="general", certainty="unclear"),
        warnings=_extraction_warnings(document),
        coverage=Coverage(blocks=0, blocks_read=0, pages_not_extracted=_lost_pages(document)))


def _lost_pages(document: ExtractedDocument) -> list[int]:
    return [p.page_number for p in document.pages if p.status in ("not_read", "failed")]


def _extraction_warnings(document: ExtractedDocument) -> list[UnderstandingWarning]:
    return [UnderstandingWarning(code=w.code, message=w.message, level=w.level, block_ids=w.block_ids)
            for w in document.warnings if w.level == "warning" or w.code in INCOMPLETE]


def _missing(notes: Notes, incomplete: bool) -> list[MissingInformation]:
    classification, out = notes.classification, []
    place = {i: b.sequence for i, b in notes.sources.blocks.items()}
    ranges = [(PROFILES[p.profile], p.document_type, place[p.sources[0].block_id]) for p in classification.parts]
    if classification.category != "mixed" or not ranges:
        ranges = [(PROFILES[classification.profile], None, 0), *ranges]
    for n, (profile, name, start) in enumerate(ranges):
        end = ranges[n + 1][2] if n + 1 < len(ranges) else len(place) + 1

        if n and classification.category != "mixed" and profile.key == "general":
            continue  # an attached document of a kind there is no list for

        def here(item) -> bool:
            return any(start <= place[s.block_id] < end for s in item.sources)

        have = {f.field for f in notes.facts.values() if here(f)}
        if any(e.entity_type == "legal_reference" and here(e) for e in notes.names.values()):
            have.add("legislation")  # listed among the references
        roles = {r.role for p in notes.parties.values() if here(p) for r in p.roles}
        tail = " Part of the document was not read, so it may be there." if incomplete else " The document may still say it in a way that was not recognised."
        for field, what in profile.fields.items():
            if field not in have and field.replace("_", " ") not in roles:
                left_open = "The document has a blank for this." if field in notes.blank else "Not found in the text that was read." + tail
                out.append(MissingInformation(field=field, description=what, document_type=name, explanation=left_open))
        for role in profile.roles:
            if role not in roles:
                out.append(MissingInformation(field=snake(role), description=f"the {role}", document_type=name, explanation=(
                    f"No party was identified as the {role}." + (tail if incomplete else " The document may use another word for this role."))))
    return out


def _review(notes: Notes) -> None:
    """What a reader should look at again."""
    facts, warn = list(notes.facts.values()), notes.warnings.append
    part = {id(f): document_at(notes.classification, f.source_block_ids[0], notes.sources) for f in facts}
    for field, start in dict.fromkeys((f.field, part[id(f)] and part[id(f)].source_block_ids[0]) for f in facts if f.expected and f.field not in LISTS):
        values = {f.normalised: f for f in facts if f.field == field and f.normalised and (part[id(f)] and part[id(f)].source_block_ids[0]) == start}
        if len(values) > 1:
            warn(UnderstandingWarning(code="several_values", level="notice", block_ids=[i for f in values.values() for i in f.source_block_ids],
                                      message=f"The document gives more than one value for {field}: {'; '.join(f.line or f.value for f in values.values())}."))
    for party in notes.parties.values():
        roles = {r.role for r in party.roles}
        for pair in OPPOSITE_ROLES:
            if pair <= roles:
                warn(UnderstandingWarning(code="opposite_roles", block_ids=party.source_block_ids, message=(
                    f"{party.name or 'A party'} was given opposite roles: {' and '.join(sorted(pair))}. Check who is who.")))
        if party.name is None:
            warn(UnderstandingWarning(code="unnamed_party", level="notice", block_ids=party.source_block_ids,
                                      message=f"The document has a {', '.join(sorted(roles))} but does not name them."))
    for a, b in combinations([p for p in notes.parties.values() if p.name], 2):
        for role in {r.role for r in a.roles} & {r.role for r in b.roles}:
            if any(role in pair for pair in OPPOSITE_ROLES):
                warn(UnderstandingWarning(code="shared_role", level="notice", block_ids=[*a.source_block_ids, *b.source_block_ids],
                                          message=f"More than one party is the {role}: {a.name} and {b.name}."))
    if changed := [b.block_id for b in notes.sources.document.blocks if b.tracked_changes]:
        warn(UnderstandingWarning(code="unaccepted_changes", block_ids=changed, message=(
            "The file has edits that nobody has accepted or rejected yet. Values from these blocks may not be agreed.")))
    open_places = [b.block_id for b in readable_blocks(notes.sources.document) if any(blanks(b.clean_text)) and b.section_marker != "signature"]
    if len(open_places) >= 4:
        warn(UnderstandingWarning(code="blank_form", block_ids=open_places, message=(
            f"{len(open_places)} blocks have places left blank. This looks like a form that is not filled in.")))


def _drop_conflicting_guesses(notes: Notes) -> None:
    """The lender is not also the guarantor because a form has a line for one. A role the text states stays."""
    for party in notes.parties.values():
        stated = [r.role for r in party.roles if r.basis == "stated"]
        for guess in [r for r in party.roles if r.basis == "inferred" and any(opposed(r.role, s) for s in stated)]:
            party.roles.remove(guess)
            notes.withheld.append(WithheldItem(kind="role", text=f"{party.name}: {guess.role}", cited_blocks=party.source_block_ids[:4],
                                               reason=f"the document does not say it, and says that this is the {stated[0]}"))


def _other_names(notes: Notes) -> None:
    """"P Limited, formerly known as Q Limited" is one company. Only where the document says so, right behind the name."""
    for party in [p for p in notes.parties.values() if p.name]:
        for block in notes.sources.holding(party.name, notes.sources.blocks):
            text = notes.sources.texts[block]
            for m in _OTHER_NAME.finditer(text):
                behind = text[:m.start()].rstrip(" ,(-")
                other = (e[0] if (e := _COMPANY_END.match(m["name"])) else m["name"]).strip(" ,.")
                if _same(behind).endswith(_same(party.name)) and _same(other) not in map(_same, party.other_names):
                    party.other_names.append(other)
                    notes._merge_sources(party, notes.sources.references([block], other))
    for key, party in list(notes.parties.items()):
        now = next((p for p in notes.parties.values() if p is not party and party.name and any(
            _same(_TITLE.sub("", n)) == _same(_TITLE.sub("", party.name)) for n in p.other_names)), None)
        if now:  # the model listed it as another party
            now.roles += [r for r in party.roles if r.role not in {x.role for x in now.roles}]
            notes._merge_sources(now, party.sources)
            del notes.parties[key]


def _entities(notes: Notes) -> list[ExtractedEntity]:
    for party in notes.parties.values():
        if party.name and party.kind in _KIND_TO_ENTITY:
            notes.add_entity(_KIND_TO_ENTITY[party.kind], party.name, party.source_block_ids, "model")
    for block in readable_blocks(notes.sources.document):
        text, scanned = notes.sources.texts[block.block_id], block.confidence is not None
        for f in find_entities(text):
            if scanned and re.fullmatch(r"\$\s*\d{1,2}", f.value) and not re.search(r"dollar|USD|US\$", text):
                continue  # OCR reads a 9 or an S as a dollar sign: "House $7"
            note = f.note or ("The scan was hard to read here. Check it against the page." if scanned and block.confidence < HARD_TO_READ else None)
            notes.add_entity(f.entity_type, f.value, [block.block_id], "code", f.normalised, note)
    roles = {_same(_TITLE.sub("", n)): [r.role for r in p.roles] for p in notes.parties.values() if p.name for n in (p.name, *p.other_names)}
    for e in notes.names.values():
        blocks = set(e.source_block_ids)
        means = [f.field for f in notes.facts.values() if blocks & set(f.source_block_ids)
                 and ((e.normalised and e.normalised == f.normalised) or f" {_same(e.value)} " in f" {_same(f.value)} ")]
        e.roles = list(dict.fromkeys([*roles.get(_same(_TITLE.sub("", e.value)), []), *means]))
    return sorted(notes.names.values(), key=lambda e: (e.entity_type, notes.sources.blocks[e.sources[0].block_id].sequence))


def assemble(notes: Notes, overview: dict | None, problems: Sequence[str] = ()) -> DocumentUnderstanding:
    """`problems`: requests that failed, in plain words."""
    document = notes.sources.document
    everything = [b.block_id for b in readable_blocks(document)]
    unread = [i for i in everything if i not in notes.read]
    lost = _lost_pages(document)
    limits = [w.message for w in document.warnings if w.code in INCOMPLETE]
    if unread:
        limits.append(f"{len(unread)} of {len(everything)} blocks were not read by the model. Names, facts and topics in them are missing here; "
                      "dates, amounts and references were still found.")
    limits += problems
    incomplete = bool(document.status != "complete" or limits)
    _drop_conflicting_guesses(notes)
    _other_names(notes)
    # A party known only by its role is the named one with that role.
    named = {r.role for p in notes.parties.values() if p.name for r in p.roles}
    notes.parties = {k: p for k, p in notes.parties.items() if p.name or not {r.role for r in p.roles} <= named}
    entities = _entities(notes)
    _review(notes)
    return DocumentUnderstanding(
        document_id=document.document_id, file_name=document.metadata.file_name, status="partial" if incomplete else "complete",
        limitations=list(dict.fromkeys(limits)), classification=notes.classification, parties=list(notes.parties.values()),
        facts=sorted(notes.facts.values(), key=lambda f: (not f.expected, notes.sources.blocks[f.sources[0].block_id].sequence)),
        missing=_missing(notes, incomplete), entities=entities, topics=list(notes.topics.values()), uncertainties=notes.unclear,
        warnings=_extraction_warnings(document) + notes.warnings, withheld=notes.withheld,
        coverage=Coverage(blocks=len(everything), blocks_read=len(everything) - len(unread), block_ids_not_read=unread, pages_not_extracted=lost),
        **(overview or {}))
