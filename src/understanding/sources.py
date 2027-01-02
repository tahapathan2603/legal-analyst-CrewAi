"""Does the document say it, and where? Code only.

The model answers with block ids and words. Here the ids are looked up, the words are searched for
in those blocks, and what is reported as the source is copied from the document, never from the
answer. A sentence in the model's own words cannot be searched for, so three things in it are
checked that are easy to make up and harmful when wrong: numbers, names, and legal conclusions.
Two more ask whether it is the right clause: does another one fit the sentence far better
(`better_clause`), and does the sentence name a party that the clause does not (`parties_not_in`)?

These checks compare words, not meaning: if a clause names both the lender and the borrower and the
model swaps them, no check here sees it. That is what the second reading is for (src/understanding/meaning.py).
"""

import re
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from src.schemas.document import ExtractedBlock, ExtractedDocument, clean
from src.schemas.understanding import SourceReference
from src.understanding.patterns import duties, find_entities, numbers_in, told_as_done
from src.understanding.profiles import KNOWN_ROLES, OPPOSITE_ROLES, PROFILES, WHO

QUOTE_CHARS = 240
_BOX = re.compile(r"☑|☐|\[\?\]")  # src/ingestion/forms.py
_LETTER = r"[\w\u0900-\u0D7F]"  # Indian scripts: their vowel signs are not \w
_TOKEN = re.compile(rf"{_LETTER}+|[%₹$€£]")
_CONCLUSION = re.compile(
    r"\b(?:in)?valid(?:ity|ly)?\b|\bvoid(?:able)?\b|\b(?:un)?enforceab\w+|\b(?:il|un)?lawful\w*|\b(?:il)?legally\s+\w+|\billegal\w*|\bunconstitutional\b"
    r"|\bnull\s+and\s+void\b|\b(?:complies|compliant|comply)\s+with\s+(?:the\s+)?(?:law|act|code)", re.IGNORECASE)
_CONCLUSION_STEMS = ("valid", "void", "enforceab", "lawful", "legal", "constitution", "compl")
# Words a description may use although the document does not: kinds of documents, roles, currencies.
_ORDINARY = KNOWN_ROLES | {w for p in PROFILES.values() for n in (p.name, *p.also_called, *p.fields) for w in re.findall(r"[a-z]+", n.lower())} | set(
    "inr usd rs i it he she they the this that these a an both each all if when no not mr mrs ms dr shri smt court tribunal clause section schedule annexure "
    "article india indian january february march april may june july august september october november december page document part under".split())
_COMMON = frozenset("shall from with this that such have been will must upon into under which their other where when only each both than then they them".split())
# Measured on the live answers about a 26-page loan agreement: right sentences share 0.33 to 1.0 of their words
# with their clause, the one that cited the wrong clause 0.11, and 0.89 with the right one.
POOR_FIT, GOOD_FIT, FIT_WORDS = 0.3, 0.7, 5
LEAD_IN = 15  # blocks to look back for the words that open a list


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _COMMON}


def _who(text: str) -> list[str]:
    """The parties a text speaks of, by role, in its order."""
    found = {m.start(): role for role in WHO for m in re.finditer(rf"\b{role}s?\b", text.lower())}
    return list(dict.fromkeys(found[i] for i in sorted(found)))


class Support(NamedTuple):
    block_ids: list[str]
    problem: str | None  # why the text cannot be accepted
    corrected: bool = False  # the model named the wrong block; the right one was found


class Sources:
    def __init__(self, document: ExtractedDocument):
        self.document = document
        self.blocks: dict[str, ExtractedBlock] = {b.block_id: b for b in document.blocks}
        self.texts = {i: b.clean_text for i, b in self.blocks.items()}
        self.words = {w.casefold() for t in self.texts.values() for w in re.findall(rf"{_LETTER}+", t)}
        self.small = {w for t in self.texts.values() for w in re.findall(r"\b[a-z]+\b", t)}
        self._numbers: dict[str, set[str]] = {}

    # --- Finding -----------------------------------------------------------------------

    def ids(self, named: Iterable[str], shown: Iterable[str]) -> list[str]:
        """The named blocks that exist and were shown, each once, in the form b0010."""
        shown, out = set(shown), []
        for name in named:
            for number in re.findall(r"b?(\d+)", str(name).lower()):
                block_id = f"b{int(number):04d}"
                if block_id in shown and block_id not in out:
                    out.append(block_id)
        return sorted(out, key=lambda i: self.blocks[i].sequence)

    @staticmethod
    def _pattern(value: str) -> re.Pattern[str] | None:
        tokens = _TOKEN.findall(value)
        if not tokens:
            return None
        words = rf"[^\w%₹$€£]{{0,6}}".join(map(re.escape, tokens))
        return re.compile(rf"(?<!{_LETTER})(?<!\d[.,]){words}(?!{_LETTER})(?![.,]\d)", re.IGNORECASE)

    def holding(self, value: str, block_ids: Iterable[str]) -> list[str]:
        """The blocks that have these very words. Punctuation and line breaks may differ."""
        pattern = self._pattern(value)
        return [i for i in block_ids if pattern and pattern.search(self.texts[i])]

    def across(self, value: str, block_ids: Sequence[str]) -> bool:
        """The words run over the end of one block into the next."""
        pattern = self._pattern(value)
        return bool(pattern and len(block_ids) > 1 and pattern.search(" ".join(self.texts[i] for i in block_ids)))

    def locate(self, value: str, named: Sequence[str], shown: Sequence[str]) -> tuple[list[str], bool]:
        """(blocks that have the words, was the model's reference corrected?). Another block is taken
        only if it is the only one with these words: then they can come from nowhere else."""
        if found := self.holding(value, named):
            return found, False
        if self.across(value, named):
            return list(named), False
        elsewhere = self.holding(value, shown) if len(value.strip()) >= 4 else []
        return (elsewhere, True) if len(elsewhere) == 1 else ([], False)

    def as_written(self, normalised: str | None, block_ids: Iterable[str]) -> tuple[str, str] | None:
        """(block, the document's words) for a value given in another form: "INR 25000" for "Rs. 25,000"."""
        for i in block_ids if normalised else ():
            for f in find_entities(self.texts[i]):
                if f.normalised == normalised:
                    return i, f.value
        return None

    # --- Checking a sentence ---------------------------------------------------------------

    def numbers(self, block_id: str) -> set[str]:
        if block_id not in self._numbers:
            text = f"{self.texts[block_id]} {' '.join(self.document.path(block_id))}"
            self._numbers[block_id] = numbers_in(text, source=True)
        return self._numbers[block_id]

    def support(self, text: str, named: Sequence[str], shown: Sequence[str]) -> Support:
        """May this sentence stand, and on which blocks? A number the cited blocks do not have is
        looked for in the others; if one alone has it, that block is added as a source."""
        ids = list(named)
        better, corrected = self.better_clause(text, ids, shown), False
        if not ids and not better:
            return Support([], "it names no block of the document as its source")
        if better:
            ids, corrected = [better], True
        # A law named with its year has its own source, wherever the document names it.
        for law in [f.value for f in find_entities(text) if f.entity_type == "legal_reference"]:
            if not self.holding(law, ids) and (places := self.holding(law, shown)):
                ids = [*ids, places[0]]
        for number in sorted(numbers_in(text) - set().union(*(self.numbers(i) for i in ids))):
            others = [i for i in shown if number in self.numbers(i)]
            if len(others) != 1:
                return Support(ids, f"the cited blocks do not say \"{number}\"")
            ids, corrected = [*ids, others[0]], True
        for word in self._names(text):
            if word.casefold() not in self.words:
                return Support(ids, f"\"{word}\" is not in the document")
        said = " ".join(self.texts[i] for i in ids).lower()
        for m in _CONCLUSION.finditer(text):
            stem = next((s for s in _CONCLUSION_STEMS if s in m[0].lower()), m[0].lower())
            if stem not in said:
                return Support(ids, f"\"{m[0]}\" is a legal conclusion that the cited blocks do not state")
        return Support(sorted(ids, key=lambda i: self.blocks[i].sequence), None, corrected)

    def in_context(self, block_id: str) -> str:
        return " ".join([self.texts[block_id], *self.above(block_id)])

    def above(self, block_id: str) -> list[str]:
        """What the block depends on: the clause it is numbered under, the page before that it
        continues, and the words that open its list ("The Lender may do the following:")."""
        block, out = self.blocks[block_id], []
        while above := self.blocks.get(block.parent_id or block.continues_id or ""):
            out.append(self.texts[above.block_id])
            block = above
        if block.numbering:
            before = self.document.blocks[max(0, block.sequence - 1 - LEAD_IN):block.sequence - 1]
            opening = next((b for b in reversed(before) if not b.numbering and b.text.strip()), None)
            if opening and re.search(r":\W*$|\bfollowing\b|\bto do\b|\bappoint", self.texts[opening.block_id]):
                out.append(self.texts[opening.block_id])
        return out

    def better_clause(self, text: str, named: Sequence[str], shown: Sequence[str]) -> str | None:
        """The block this sentence was really taken from, if the named ones hardly share a word with it."""
        said = _stems(text)
        if len(said) < FIT_WORDS or len(said & _stems(" ".join(map(self.in_context, named)))) / len(said) > POOR_FIT:
            return None
        fit, best = max(((len(said & _stems(self.texts[i])) / len(said), i) for i in shown if i not in named), default=(0, None))
        return best if fit >= GOOD_FIT else None

    def parties_not_in(self, text: str, block_ids: Sequence[str]) -> list[str]:
        """Parties this sentence speaks of that its clause does not mention: who has the right or the duty may be wrong."""
        there = set(_who(" ".join(map(self.in_context, block_ids))))
        return [role for role in _who(text) if role not in there]

    def another_party(self, text: str, block_ids: Sequence[str], named: Iterable[str] = ()) -> str | None:
        """For a summary, which puts several clauses together: is the one it speaks of first missing
        from all of them, while they name the opposite party? `named`: roles of people the blocks name."""
        there = {*_who(" ".join(map(self.in_context, block_ids))), *named}
        first = next(iter(_who(text)), None)
        return first if first and first not in there and any(frozenset((first, other)) in OPPOSITE_ROLES for other in there) else None

    def name_not_in(self, text: str, block_ids: Sequence[str], known: Iterable[str] = ()) -> str | None:
        """A place or person this sentence speaks of that stands elsewhere in the document, not in its sources.
        `known`: the parties, which were checked already. A word that the document also writes with a small
        letter ("Resolution", "resolution") is a word, not a name. Nor are the words behind initials that the
        sources use: "Interim Resolution Professional" for IRP."""
        cited = " ".join([*map(self.in_context, block_ids), *known])
        for m in re.finditer(r"[A-Z][a-z]+(?:\s+(?:of\s+|and\s+)?[A-Z][a-z]+)+", text):
            if re.search(rf"\b{''.join(re.findall('[A-Z]', m[0]))}\b", cited):
                cited += f" {m[0]}"
        there = cited.casefold()
        return next((name for name in self._names(text) if name.casefold() not in there and name.lower() not in self.small), None)

    def told_as_done(self, text: str, block_ids: Iterable[str]) -> str | None:
        """The block that orders or promises what this sentence says has happened."""
        everything = " ".join(self.texts[i] for i in block_ids)
        if not told_as_done(text, everything):
            return None
        return next((i for i in block_ids if told_as_done(text, self.texts[i])), None)

    def duty(self, value: str, block_id: str) -> str | None:
        """"is directed to deposit", if these words stand before the value in its sentence."""
        text, pattern = self.texts[block_id], self._pattern(value)
        m = pattern.search(text) if pattern else None
        if m is None:
            return None
        begin = max((s.end() for s in re.finditer(r"(?<!Rs)(?<!No)[.;:]\s", text[:m.start()])), default=0)
        return next((words for _, words, _ in reversed(list(duties(text[begin:m.start()])))), None)

    def own_words(self, block_id: str) -> str:
        text = self.texts[block_id]
        return text if len(text) <= QUOTE_CHARS else self.reference(block_id).quote

    def line(self, value: str, block_id: str) -> str | None:
        """The row it stands in, where the page sets things side by side: "Annual Interest Rate | 12 % per annum".
        None if it stands first in its row: then what follows is not its label."""
        pattern, block = self._pattern(value), self.blocks[block_id]
        rows = ([" | ".join(clean(c or "") for c in row) for row in block.table.rows] if block.table
                else [" | ".join(clean(c) for c in row.split("\t") if c.strip()) for row in block.text.split("\n") if "\t" in row])
        for row in rows if pattern else ():
            cells = row.split(" | ")
            at = next((n for n, cell in enumerate(cells) if pattern.search(cell)), 0)
            if at:
                own = re.match(r"[^:]{2,40}:\s*\S", cells[at])  # "Place: Pune" has its label in its own cell
                return cells[at] if own else row[:200]
        return None

    # --- Boxes to tick ---

    def not_ticked(self, value: str, block_ids: Sequence[str]) -> bool:
        """Every place that has these words has them beside an empty box, or one that could not be read."""
        pattern, seen = self._pattern(value), False
        for i in block_ids:
            text = self.texts[i]
            marks = list(_BOX.finditer(text))
            if not marks or not pattern:
                continue
            after = not re.search(r"\w", text[marks[-1].end():])  # "Yes ☐ No ☐": the box follows its word
            for m in pattern.finditer(text):
                box = _BOX.match(text[m.end():].lstrip()) if after else _BOX.search(text[:m.start()].rstrip()[-3:])
                if box is None or box[0] == "☑":
                    return False
                seen = True
        return seen

    def only_empty_boxes(self, text: str, block_ids: Sequence[str]) -> bool:
        """Said of a question that nobody answered. A whole sentence that merely has "☐ Mr. ☐ Mrs." in it is not one."""
        said = _stems(text)
        if len(said) >= FIT_WORDS and len(said & _stems(" ".join(self.texts[i] for i in block_ids))) >= GOOD_FIT * len(said):
            return False
        return bool(block_ids) and all(_BOX.search(self.texts[i]) and "☑" not in self.texts[i] for i in block_ids)

    @staticmethod
    def _names(text: str) -> list[str]:
        """Capitalised words that do not start a sentence and are not ordinary words."""
        out = []
        for m in re.finditer(r"(?<![A-Za-z0-9])[A-Z][A-Za-z]+(?!\d)", text):  # not the "DL" in U12345DL2005
            before = text[:m.start()].rstrip()
            if (before and before[-1] not in ".:;!?\"“(") and m[0].lower() not in _ORDINARY and m[0].lower().rstrip("s") not in _ORDINARY:
                out.append(m[0])
        return out

    # --- Reporting ---------------------------------------------------------------------------

    def reference(self, block_id: str, value: str = "") -> SourceReference:
        block, text = self.blocks[block_id], self.texts[block_id]
        if len(text) > QUOTE_CHARS:
            pattern = self._pattern(value)
            m = pattern.search(text) if pattern else None
            middle = (m.start() + m.end()) // 2 if m else 0
            a = max(0, min(middle - QUOTE_CHARS // 2, len(text) - QUOTE_CHARS))
            if m and len(m[0]) < QUOTE_CHARS:
                a = min(a, m.start())
            b = a + QUOTE_CHARS
            a = text.rfind(" ", 0, a) + 1 if a else 0
            b = text.find(" ", b) if text.find(" ", b) > 0 else len(text)
            text = ("... " if a else "") + text[a:b] + (" ..." if b < len(text) else "")
        return SourceReference(block_id=block_id, page_number=block.page_number, place=" > ".join(self.document.path(block_id)) or None,
                               quote=text, reading_confidence=block.confidence)

    def references(self, block_ids: Iterable[str], value: str = "") -> list[SourceReference]:
        return [self.reference(i, value) for i in dict.fromkeys(block_ids)]
