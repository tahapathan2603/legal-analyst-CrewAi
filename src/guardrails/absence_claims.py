"""Claims that a provision LACKS something, checked against the section itself.

"Section 19 contains no refund clause" is dangerous when only part of s. 19 was
shown (Phase 8: sub-section (4), the refund right, was the unseen part). It is
harmless when it is true. The old rule could not tell the two apart: it looked
only at the wording, so it also rejected "s. 19(4) does not specify the rate",
which is correct.

Code holds the whole section, seen and unseen, so it can check the claim:

  1. what is said to be missing is read out of the sentence ("refund",
     "interest rate"), up to the next preposition;
  2. if those words stand together in a part NOT shown, and not in what was
     shown, the claim is CONTRADICTED;
  3. otherwise nothing contradicts it, and the reader is told which parts
     were not seen.

This compares words, not meaning. "The buyer cannot get their money back" will
not match "refund". A claim that is not contradicted is therefore never
reported as confirmed.
"""

import re
from typing import NamedTuple

ABSENCE_CLAIM = re.compile(
    r"""
    \b(?:does|do|did|is|are|was|were)\s+not\s+(?:expressly\s+|specifically\s+|explicitly\s+|itself\s+)?
        (?:contain|provide|address|specify|mention|state|include|cover|outline|set\s+out|deal|prescribe|
           establish|define|confer|grant|lay\s+down|stipulate|refer|describe|indicate|identify|impose|require)
    | \b(?:contains?|provides?|includes?|mentions?|specif(?:y|ies)|prescribes?|confers?|grants?)\s+no\b
    | \bno\b[^.;:]{0,60}?\b(?:provision|clause|sub-section|section|text|material|reference|mention|words?)s?\b
        [^.;:]{0,30}?\b(?:address|contain|provid|specif|mention|stat|cover|outlin|deal|prescrib|establish|
           set\s+out|confer|lay|stipulat|refer|describ|indicat|identif|on\b|of\b|for\b|regarding|about|concerning)
    | \b(?:is|are)\s+silent\b
    | \bnothing\s+in\b
    | \bnot\s+(?:addressed|mentioned|specified|stated|covered|contained|set\s+out|dealt\s+with|outlined|
                 prescribed|defined|provided\s+for|conferred|granted|identified)\b
    | \babsence\s+of\s+(?:any\s+)?(?:provision|clause|reference|mention)
    """,
    re.IGNORECASE | re.VERBOSE,
)
ABSENCE_QUALIFIER = re.compile(
    r"\b(?:shown|displayed|not\s+shown|omitted|portions?|parts?\s+(?:of|shown|reviewed|supplied|seen|available)|"
    r"partial(?:ly)?|incomplete|unseen|remaining|rest\s+of|excerpts?)\b",
    re.IGNORECASE,
)
# A sentence about what was retrieved or looked up, not about what the statute says.
RETRIEVAL_STATEMENT = re.compile(
    r"\b(?:was|were|been|not|never)\s+retrieved\b|\bnot\s+looked\s+up\b|\bnot\s+attempted\b|\bretrieval\s+(?:failed|status)",
    re.IGNORECASE,
)
# "contains nothing on X" (a topic), as opposed to "does not specify X" (a detail of
# a topic the text does deal with).
_TOPIC = re.compile(r"contain|address|cover|mention|includ|deal|refer|silent|nothing|\bno\b|absence", re.IGNORECASE)
_PASSIVE = re.compile(r"(?:(?:is|are|was|were)\s+)?not\b", re.IGNORECASE)  # "is not stated", "not covered"; not "does not state"

# Where the name of the missing thing ends.
_BOUNDARY = re.compile(
    r"\b(?:of|for|as|on|in|to|under|by|within|from|with|at|that|which|who|when|where|whether|if|how|regarding|about|"
    r"concerning|relating|related|between|during|before|after|but|is|are|was|were)\b|[,;:().]", re.IGNORECASE)
_JOINED = re.compile(r"\b(?:or|nor|and)\b", re.IGNORECASE)
# Words that name the document or the claim, never the missing thing.
_GENERIC = frozenset("""
a an the any this that these those such its it their his her other there only also not no nor either all each some
provision provisions section sections clause clauses subsection sub-section sub-sections act acts statute statutes law laws
text texts material part parts portion portions excerpt excerpts retrieved displayed shown available relevant statutory
legal explicit express exact detailed precise particular clear general further additional necessary
right rights rule rules issue matter question topic detail details information reference mention requirement requirements
therefore however hence thus so because specifying containing addressing providing
""".split())
# "a specific clause on refund": the clause is not the missing thing, what follows is.
_DOCUMENT = re.compile(r"\b(?:provision|clause|(?:sub-?)?section|text|material|reference|mention|rule|requirement)s?\b", re.IGNORECASE)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;])\s+(?=[A-Za-z(])", text or "") if s.strip()]


def unqualified_absence_claim(text: str) -> str | None:
    """The claim, if `text` says a provision lacks something without acknowledging
    that only part of the provision was shown. A sentence about a failed or
    missing retrieval is not such a claim."""
    if not text or ABSENCE_QUALIFIER.search(text):
        return None
    for sentence in re.split(r"(?<=[.;])\s+", text):
        m = ABSENCE_CLAIM.search(sentence)
        if m is not None and not RETRIEVAL_STATEMENT.search(sentence):
            start = max(0, m.start() - 40)
            return sentence[start: m.end() + 40].strip()
    return None


class AbsenceClaim(NamedTuple):
    sentence: str
    missing: tuple[tuple[str, ...], ...]  # what is said to be missing: groups of words, each group one thing
    topic: bool  # True: "nothing on X"; False: "does not specify X"
    qualified: bool = False  # it says itself that only part of the text was seen

    @property
    def general(self) -> bool:
        """About everything retrieved ("no retrieved provision addresses ..."), not
        about a section it names."""
        return not re.search(r"\d", self.sentence)


def _phrases(fragment: str) -> list[tuple[str, ...]]:
    """The named things at the start of `fragment`: the first phrase with a real
    word in it, plus any joined to it by "or"/"and"."""
    pieces = re.split(f"({_BOUNDARY.pattern})", fragment, flags=re.IGNORECASE)[::2]
    for piece in pieces:
        found = []
        for joined in _JOINED.split(piece):
            joined = _DOCUMENT.split(joined)[-1]
            words = tuple(w for w in re.findall(r"[a-z][a-z-]{2,}", joined.lower()) if w not in _GENERIC)
            if words:
                found.append(words)
        if found:
            return found
    return []


def absence_claims(text: str) -> list[AbsenceClaim]:
    claims = []
    for sentence in _sentences(text):
        m = ABSENCE_CLAIM.search(sentence)
        if m is None or RETRIEVAL_STATEMENT.search(sentence):
            continue
        passive = bool(_PASSIVE.match(m.group()))
        before, after = sentence[: m.start()], sentence[m.end():].lstrip("abcdefghijklmnopqrstuvwxyz")
        if passive and re.match(r"not\b", m.group(), re.IGNORECASE):  # "extra charges not contained in": the words just before
            before = [p for p in re.split(f"(?:{_BOUNDARY.pattern})", before, flags=re.IGNORECASE) if p.strip()][-1:]
            before = before[0] if before else ""
        missing = _phrases(before if passive else after)
        claims.append(AbsenceClaim(sentence.strip(), tuple(missing), bool(_TOPIC.search(m.group())),
                                   bool(ABSENCE_QUALIFIER.search(sentence))))
    return claims


def _word_pattern(word: str) -> re.Pattern[str]:
    """Matches the word and its simple inflections (refund, refunds, refunded)."""
    stem = re.sub(r"(?:ies|ing|ed|es|s|e|y)$", "", word) if len(word) > 4 else word
    return re.compile(rf"\b{re.escape(stem)}\w*", re.IGNORECASE)


def stands_in(words: tuple[str, ...], text: str) -> bool:
    return all(_word_pattern(w).search(text) for w in words)


def contradicted_by(claim: AbsenceClaim, shown: str, unseen_parts: list[str]) -> tuple[str, str] | None:
    """(what, the unseen part that has it), if a part not shown names the very
    thing said to be missing and the text shown does not."""
    for words in claim.missing:
        if all(_word_pattern(w).search(shown) for w in words):
            continue
        for part in unseen_parts:
            if stands_in(words, part):
                return " ".join(words), part
    return None
