"""The clauses of a contract as the assistant searches and shows them, and search without a model.

  clauses_of       Phase 3 and Phase 4 -> one Clause for every part of the document, also those Phase 4 did not explain
  named_in         "clause 4.2 (a)" in a question -> that clause, or the number that does not exist
  by_words         clauses with the words of the question, the rarest words counting most
  with_word        every clause a word stands in: before anyone says that something is not in the contract
  combine          the three searches as one list
"""

import math
import re
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from src.analysis.engine import clause_number
from src.schemas.contract_analysis import ContractAnalysis
from src.schemas.provisions import ProvisionCollection
from src.tasks.search_words import STOPWORDS, _stem

_NUMBER = r"(?:\d+(?:\.\d+)*[A-Z]?|[IVX]+\b)(?:\s*\(\w{1,4}\))*"
_NAMED = re.compile(rf"\b(clauses?|paragraphs?|paras?|points?|items?|articles?|sections?|sec\.?)\s*(?:no\.?\s*)?({_NUMBER}(?:\s*(?:,|and|or|&|to)\s*{_NUMBER})*)", re.IGNORECASE)
_OF_AN_ACT = re.compile(r"[^.?;]{0,90}?\b(?:Act|Code|Sanhita|Constitution)\b", re.IGNORECASE)
_CHAT = frozenset("agreement contract document clause clauses tell say says said mention mentions explain mean means meaning please happen happens there know".split())


class Clause(NamedTuple):
    provision_ids: tuple[str, ...]  # the clause, and the items of its list
    number: str | None  # as printed, with what it belongs to: "4.2 (a)"
    heading: str | None
    text: str  # its own words
    plain: str  # the explanation from Phase 4; "" if there is none
    categories: tuple[str, ...]
    page_numbers: tuple[int, ...]
    warnings: tuple[str, ...]
    numbers: frozenset[str]  # every number it can be asked for with, normalised
    in_schedule: bool

    @property
    def clause_id(self) -> str:
        return self.provision_ids[0]

    @property
    def label(self) -> str:
        name = f"clause {self.number}" if self.number else "part without a number"
        pages = f", page {self.page_numbers[0]}" if self.page_numbers else ""
        return f"{name}{f' {self.heading}' if self.heading else ''}{' (in a schedule)' if self.in_schedule else ''}{pages}"


def _bare(number: str) -> str:
    return re.sub(r"\s+", "", number).rstrip(".").casefold()


def clauses_of(collection: ProvisionCollection, analysis: ContractAnalysis) -> list[Clause]:
    """In the order of the document. Nothing is left out: what Phase 4 has no result for comes with its words only."""
    at = {p.provision_id: n for n, p in enumerate(collection.provisions)}
    numbers = {i: clause_number([q.number for q in collection.path(i) if q.number and q.kind != "schedule"]) for i in at}
    out = []
    for a in analysis.provisions:
        if any(i not in at for i in a.provision_ids):
            raise ValueError("The analysis names provisions that the document does not have")
        first = collection.get(a.provision_ids[0])
        out.append(Clause(tuple(a.provision_ids), a.number, a.heading, a.original_text, a.explanation, tuple(a.categories), tuple(a.page_numbers),
                          (*a.warnings, *([f"Not clear: {a.ambiguity}"] if a.ambiguity else [])), frozenset(_bare(n) for i in a.provision_ids if (n := numbers[i])), bool(first.schedule_id)))
    explained = {i for c in out for i in c.provision_ids}
    for p in collection.provisions:
        if p.provision_id in explained or not p.original_text.strip():
            continue
        why = analysis.not_analysed.get(p.provision_id)
        number = numbers[p.provision_id]
        out.append(Clause((p.provision_id,), number, p.heading, p.original_text, "", tuple(p.classification.categories), tuple(p.page_numbers),
                          (f"Phase 4 has no explanation of it: {why}",) if why else (), frozenset({_bare(number)} if number else ()), bool(p.schedule_id)))
    return sorted(out, key=lambda c: at[c.clause_id])


# --- By number --------------------------------------------------------------------------------------------------------

def named_in(question: str, clauses: Sequence[Clause]) -> tuple[list[Clause], list[str]]:
    """(the clauses a question names by number, the numbers that do not exist). "Section 27 of the Contract Act" is no clause."""
    found: list[Clause] = []
    unknown: list[str] = []
    for m in _NAMED.finditer(question):
        if _OF_AN_ACT.match(question[m.end():]):
            continue
        for raw in re.findall(_NUMBER, m[2], re.IGNORECASE):
            hits = with_number(raw, clauses)
            found += [c for c in hits if c not in found]
            if not hits:
                unknown.append(raw.strip())
    return found, unknown


def with_number(number: str, clauses: Sequence[Clause]) -> list[Clause]:
    """That clause and what is below it. The same number can stand in the contract and in a schedule: the contract's comes first."""
    wanted = _bare(number)
    exact = [c for c in clauses if wanted in c.numbers]
    below = [c for c in clauses if c not in exact and any(n.startswith((f"{wanted}.", f"{wanted}(")) for n in c.numbers)]
    return sorted(exact + below, key=lambda c: c.in_schedule)


# --- By words ---------------------------------------------------------------------------------------------------------

def words_of(text: str) -> set[str]:
    """Shortened, so that "terminate" meets "termination". GST and TDS count as words."""
    found = (_stem(w.lower()) for w in re.findall(r"[^\W\d_]{3,}", text))
    return {w[:7] for w in found if w not in STOPWORDS and w not in _CHAT}


def _meets(word: str, text_words: set[str]) -> bool:
    return word in text_words or (len(word) >= 5 and any(t.startswith(word) or (len(t) >= 5 and word.startswith(t)) for t in text_words))


def by_words(question: str, clauses: Sequence[Clause], limit: int = 8) -> list[Clause]:
    wanted = words_of(question)
    bodies = [(c, words_of(f"{c.text} {c.plain}"), words_of(f"{c.heading or ''} {' '.join(c.categories).replace('_', ' ')}")) for c in clauses]
    score = dict.fromkeys(range(len(bodies)), 0.0)
    for word in wanted:
        hits = [(n, _meets(word, title)) for n, (_, body, title) in enumerate(bodies) if _meets(word, body | title)]
        for n, in_title in hits:
            score[n] += math.log(1 + len(bodies) / len(hits)) * (2 if in_title else 1)
    best = sorted((n for n in score if score[n]), key=lambda n: -score[n])
    return [bodies[n][0] for n in best[:limit]]


def with_word(words: Iterable[str], clauses: Sequence[Clause]) -> dict[str, list[Clause]]:
    """word -> the clauses whose own words or heading have it. A phrase needs all of its words."""
    texts = [(c, words_of(f"{c.heading or ''} {c.text}")) for c in clauses]
    return {w: hits for w in words if (parts := words_of(w)) and (hits := [c for c, text in texts if all(_meets(p, text) for p in parts)])}


# --- Together ---------------------------------------------------------------------------------------------------------

def combine(first: Sequence[Clause], *ranked: Sequence[Clause]) -> list[Clause]:
    """`first` (named by the user, or meant by "it") stays first. The rest by reciprocal rank: high in both lists beats top of one."""
    score: dict[str, float] = {}
    clauses = {c.clause_id: c for group in (first, *ranked) for c in group}
    for group in ranked:
        for n, c in enumerate(group):
            score[c.clause_id] = score.get(c.clause_id, 0) + 1 / (10 + n)
    head = list(dict.fromkeys(c.clause_id for c in first))
    return [clauses[i] for i in head + sorted((i for i in score if i not in head), key=lambda i: -score[i])]
