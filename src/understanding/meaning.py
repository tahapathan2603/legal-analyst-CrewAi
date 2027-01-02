"""The second reading of Phase 2: which statements are compared with their source, and what happens to those that fail.

The request itself is src/tasks/meaning_check.py. Compared is what the model put into its own words:
paraphrased facts, events and summary. Not compared: words copied from the document (code found
them there), conclusions marked "inferred" (the document does not say them), the list of places left
unclear, and purpose and subject, which rest on the whole document and not on the blocks they name
(in the live trial of 2 January 2027 both were refused although they were right).

  fails as a fact       the document's own words take its place, if they are short; else it is withheld
  fails as a sentence   withheld
  not compared          kept and marked, and the result says so
"""

from collections.abc import Iterable, Sequence

from src.schemas.understanding import DocumentFact, DocumentSummary, Statement, UnderstandingWarning
from src.tasks.meaning_check import Claim, Place, Verdict
from src.understanding.assemble import Notes
from src.understanding.reading import block_text
from src.understanding.sources import Sources

OWN_WORDS = 3  # blocks; the words of more are not an answer to "what is the term?"


def claim(sources: Sources, text: str, label: str, block_ids: Iterable[str]) -> Claim:
    return Claim(text, label, tuple(Place(i, block_text(sources.blocks[i]), " ".join(sources.above(i))) for i in block_ids))


def reworded_facts(notes: Notes) -> list[DocumentFact]:
    return [f for f in notes.facts.values() if f.basis == "paraphrased"]


def fact_claims(notes: Notes, facts: Sequence[DocumentFact]) -> list[Claim]:
    return [claim(notes.sources, f.value, f.field, f.source_block_ids) for f in facts]


def settle_facts(notes: Notes, facts: Sequence[DocumentFact], verdicts: Sequence[Verdict]) -> None:
    for fact, verdict in zip(facts, verdicts, strict=True):
        if verdict.result in ("same", "not_compared"):
            fact.meaning = "compared" if verdict.result == "same" else "not_compared"
            continue
        key, blocks = next(k for k, f in notes.facts.items() if f is fact), fact.source_block_ids
        if verdict.result == "different" and len(blocks) <= OWN_WORDS:
            notes.warnings.append(UnderstandingWarning(code="own_words_shown", level="notice", block_ids=blocks, message=(
                f"For {fact.field}, the model's sentence did not mean what {', '.join(blocks)} says ({verdict.reason}). The document's own words are shown instead.")))
            fact.value, fact.basis = " ".join(map(notes.sources.own_words, blocks)), "stated"
            fact.normalised = fact.line = fact.note = None
        else:
            notes.withhold("fact", f"{fact.field}: {fact.value}", blocks, f"compared with the document, it does not mean the same: {verdict.reason}")
            del notes.facts[key]


def sentences(overview: dict) -> list[tuple[str, Statement]]:
    return [("event", s) for s in overview["events"]] + [("summary", s) for s in overview["summary"].sentences]


def sentence_claims(notes: Notes, items: Sequence[tuple[str, Statement]]) -> list[Claim]:
    return [claim(notes.sources, s.text, kind, s.source_block_ids) for kind, s in items]


def settle_sentences(notes: Notes, overview: dict, items: Sequence[tuple[str, Statement]], verdicts: Sequence[Verdict]) -> dict:
    """The overview again, without the sentences that failed."""
    kept: dict[str, list[Statement]] = {"event": [], "summary": []}
    for (kind, sentence), verdict in zip(items, verdicts, strict=True):
        if verdict.result in ("same", "not_compared"):
            sentence.meaning = "compared" if verdict.result == "same" else "not_compared"
            kept[kind].append(sentence)
        else:
            notes.withhold(kind, sentence.text, sentence.source_block_ids, f"compared with the document, it does not mean the same: {verdict.reason}")
    return {**overview, "events": kept["event"], "summary": DocumentSummary(sentences=kept["summary"])}


def not_compared(verdicts: Sequence[Verdict]) -> str | None:
    """What the result has to say about it, in plain words."""
    left = [v.reason for v in verdicts if v.result == "not_compared"]
    return f"{len(left)} reworded statements were not compared with the document: {'; '.join(dict.fromkeys(left))}." if left else None
