"""Which clauses are read, and in which pieces. Code only.

A passage is a clause with the list items that end its sentence: "2.1 The Client shall pay in two
parts: (a) half within ten days" says nothing when it is cut in two. A clause under a mere
heading ("2. PAYMENT") is a passage of its own.

Phase 3 sometimes cannot say where list items belong ("1. Any breach ..." below "15.3 ... arising
from:"), because their numbers start again. If they directly follow a clause whose sentence is not
finished, they are read with it here, and the result says that this was concluded from the order.
"""

import re
from collections.abc import Sequence
from typing import NamedTuple

from src.provisions.categories import body, is_fragment, only_heads
from src.schemas.provisions import Provision, ProvisionCollection
from src.understanding.patterns import find_entities
from src.understanding.reading import estimated_tokens, for_prompt

PASSAGE_TOKENS = 2000  # clauses in one request
PASSAGES = 8  # in one request; a clause has about two findings, each costs about 120 tokens of answer
# Without one of these (a verb, in short), and without a date, sum or period, a text says nothing by itself: "Engine No.", "2. One water heater".
_OPERATIVE = re.compile(
    r"\b(?:shall|must|will|may|can|cannot|agree[sd]?|undertakes?|covenants?|warrants?|represents?|confirms?|acknowledges?|liable|liability|entitled|rights?|responsib\w+|"
    r"requir\w+|obli\w+|authori[sz]\w*|permit\w*|prohibit\w*|payable|refundable|non-refundable|borne|bears?|carr(?:y|ies)|waives?|indemnif\w+|hereby|means?|includes?|to\s+be|is|are|was|were|been|has|have|had|becomes?|not|no)\b", re.IGNORECASE)
# An item of a list whose sentence Phase 3 could not find says nothing alone: "3. Any claims by third party".
LOST = "It looks like an item of a list, and the sentence it belongs to was not recognised."
_SENTENCE_START = re.compile(r"\b(?:shall|must|will|may|cannot)\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*$")


class Passage(NamedTuple):
    provisions: tuple[Provision, ...]  # the clause first, then its items
    above: str  # the headings it stands under, or the sentence a part of a long list belongs to

    @property
    def provision_id(self) -> str:
        return self.provisions[0].provision_id

    def words(self) -> str:
        """Everything the model was shown, without the ids."""
        return " ".join([self.above, *(" ".join(p.original_text.split()) for p in self.provisions)])

    def text(self) -> str:
        """As the model sees it, with the id of each item."""
        return "\n".join(f"[{p.provision_id}]{f' under \"{self.above}\"' if not n and self.above else ''} {' '.join(p.original_text.split())}"
                         for n, p in enumerate(self.provisions))

    def tokens(self) -> int:
        return estimated_tokens(for_prompt(self.text()))


def _ends_parents_sentence(p: Provision, collection: ProvisionCollection) -> bool:
    parent = collection.get(p.parent_id) if p.parent_id else None
    if parent is None or parent.kind != "provision" or only_heads(parent, collection) or p.parent_basis != "numbering":
        return False
    return is_fragment(p, parent) or not _SENTENCE_END.search(body(parent, parent.original_text))


def _with_items(p: Provision, collection: ProvisionCollection) -> list[Provision]:
    return [p, *(q for c in collection.children(p.provision_id) if _ends_parents_sentence(c, collection) for q in _with_items(c, collection))]


def _says_something(provisions: Sequence[Provision]) -> bool:
    return any(_OPERATIVE.search(text) or any(f.entity_type in ("date", "amount", "percentage", "duration") for f in find_entities(text))
               for p in provisions for text in (body(p, p.original_text),))


def joined_by_order(passage: Passage) -> bool:
    """Were items taken into it only because they follow it?"""
    return any(_uncertain(p) for p in passage.provisions[1:])


def _uncertain(p: Provision) -> bool:
    return any(n.code == "parent_uncertain" for n in p.notes)


def _lost_item(p: Provision, collection: ProvisionCollection) -> bool:
    return bool(p.number) and _uncertain(p) and not _SENTENCE_START.search(body(p, p.original_text)) and not only_heads(p, collection)


def _not_read(p: Provision, collection: ProvisionCollection) -> bool:
    return p.attached_document is not None or p.kind in ("opening", "signature") or only_heads(p, collection) or "background" in p.classification.categories


def passages(collection: ProvisionCollection) -> tuple[list[Passage], dict[str, str], list[str]]:
    """(what the model is to read, provision id and why it is not read, ids that code can see say nothing by themselves)."""
    lost: dict[str, list[Provision]] = {}  # the clause before them -> the items that follow it
    joined: set[str] = set()
    before = None
    for p in collection.provisions:
        if _lost_item(p, collection) and before is not None and not _not_read(before, collection) and (joined & {before.provision_id} or not _SENTENCE_END.search(body(before, before.original_text))):
            first = next((k for k, items in lost.items() if before in items), before.provision_id)
            lost.setdefault(first, []).append(p)
            joined.add(p.provision_id)
        before = p
    read: list[Passage] = []
    left: dict[str, str] = {}
    nothing: list[str] = []

    def add(provisions: list[Provision], above: str) -> None:
        passage = Passage(tuple(provisions), above)
        if passage.tokens() <= PASSAGE_TOKENS:
            read.append(passage)
        elif len(provisions) == 1:
            left[provisions[0].provision_id] = "It is too long for one request."
        else:  # a very long list: each item with the sentence it belongs to
            lead, *items = provisions
            add([lead], above)
            sentence = f"{above} > {' '.join(lead.original_text.split())[:400]}".removeprefix(" > ")
            for top in [i for i in items if i.parent_id == lead.provision_id or i.provision_id in joined]:
                add([top] if top.provision_id in joined else _with_items(top, collection), sentence)

    for p in collection.provisions:
        if p.attached_document is not None:
            left[p.provision_id] = f"It belongs to another document in the file ({p.attached_document})."
        elif _not_read(p, collection):
            nothing.append(p.provision_id)
        elif not _ends_parents_sentence(p, collection):
            if p.provision_id in joined:
                continue
            own = _with_items(p, collection)
            own += [i for q in own for i in lost.get(q.provision_id, ())]
            if _lost_item(p, collection):
                left.update(dict.fromkeys([q.provision_id for q in own], LOST))
                continue
            if not _says_something(own):
                nothing += [q.provision_id for q in own]
                continue
            path = collection.path(p.provision_id)[:-1]
            add(own, " > ".join(f"{q.number or ''} {q.heading or body(q, q.original_text)[:80]}".strip() for q in path if q.kind != "opening"))
    return read, left, nothing


def batches(items: Sequence[Passage]) -> list[list[Passage]]:
    out: list[list[Passage]] = []
    room = 0
    for item in items:
        if not out or len(out[-1]) >= PASSAGES or item.tokens() > room:
            out.append([])
            room = PASSAGE_TOKENS
        out[-1].append(item)
        room -= item.tokens()
    return out
