"""Conditions in the cited text, clause by clause.

A finding can quote the right passage and still leave out the words it depends on.
Seen live (Q05): "an acknowledgment restarts the limitation period", where section 18
adds "before the expiration of the prescribed period". So code reads the conditions out
of the text and asks, for each: does the finding mention it?

"Mentions" means shared words, not shared meaning. A finding can mention a condition and
get it wrong, and a paraphrase can be reported as missing. The result is a warning that
quotes the clause, never a refusal.
"""

import re
from collections.abc import Iterable

# Where a condition starts. It runs to the end of its clause.
_STARTS = re.compile(
    r"\bprovided\s+(?:further\s+|also\s+)?that\b|\bsubject\s+to\b|\bunless\b|\bnotwithstanding\b"
    r"|\bbefore\s+the\s+(?:expiry|expiration)\s+of\b|\bwithin\s+(?:a\s+period\s+of\s+)?[a-z-]+\s+(?:days|months|years?)\b"
    r"|\bif\s+(?:it|he|the\s+\w+(?:\s+\w+)?)\s+(?:is\s+satisfied|satisfies)\b", re.IGNORECASE)
_PROVISO = re.compile(r"provided", re.IGNORECASE)
_ENDS = re.compile(r"[:;]|\.(?=\s|$)|\n")
_NEXT = re.compile(r"[,:;]|\.(?=\s|$)|\n")
_BEFORE_EXPIRY = re.compile(r"before\s+the\s+expir\w+\s+of\s+\w+(?:\s+\w+){0,2}?\s+(?:period|time|term)\b", re.IGNORECASE)
_SAYS_BEFORE_EXPIRY = re.compile(r"\bexpir|\blapsed?\b|\bstill\s+running\b|\brun\s+out\b"
                                 r"|\b(?:before|within|during)\b[^.;]{0,40}\b(?:period|end|limit)\b", re.IGNORECASE)
# "Subject to the other provisions of this Act" tells a reader nothing to act on.
_FORMULA = re.compile(r"(?:subject\s+to|notwithstanding)\s+(?:anything\s+contained\s+in\s+)?(?:the\s+)?(?:other\s+)?provisions?\s+of\s+th(?:is|e)\s+"
                      r"(?:Act|section|Code)|notwithstanding\s+anything\s+(?:contained\s+)?(?:in|to\s+the)", re.IGNORECASE)
_COMMON = set("""a an the and or of to in on at by for from with as be is are was were been it its he his him she her they their that this
which who whom such any no not shall may can will would has have had do does did under than then there where when if unless provided
further also subject notwithstanding before after within period said case manner so far other same person made make""".split())
_PERIOD = re.compile(r"within\s+(?:a\s+period\s+of\s+)?([a-z-]+)\s+(?:days|months|years?)\b", re.IGNORECASE)
_DIGITS = {"seven": "7", "ten": "10", "fifteen": "15", "twenty-one": "21", "thirty": "30", "forty-five": "45", "sixty": "60",
           "ninety": "90", "one": "1", "two": "2", "three": "3", "six": "6", "twelve": "12"}
MIN_SHARED = 0.25  # of the words only the clause has
MAX_QUOTED = 160

# The government may replace a figure in the Act without changing the Act. Seen live (Q08): section 34 of the
# Consumer Protection Act says one crore rupees; rules made in 2021 say fifty lakh.
_CHANGEABLE = re.compile(
    r"\bprescribe\s+such\s+other\b"
    r"|\bsuch\s+(?:other|higher|lower|further)\s+(?:value|amount|sum|limit|period|rate|number|percentage)\b[^.;:]{0,60}\b(?:prescribed|notif\w+|specif\w+)"
    r"|\bby\s+(?:notification|order|rules)\b[^.;:]{0,80}\b(?:increase|enhance|reduce|vary|alter|amend|revise)\b"
    r"|\b(?:increase|enhance|reduce|vary|alter|amend|revise)\b[^.;:]{0,80}\bby\s+(?:notification|order|rules)\b", re.IGNORECASE)


def plain_hyphens(text: str) -> str:
    return re.sub("[\u2010-\u2013]", "-", text)


def telling(text: str) -> list[str]:
    """Words that carry the meaning, cut to five letters: "expiry" and "expired" are one."""
    return list(dict.fromkeys(w[:5] for w in re.findall(r"[a-z]{3,}", plain_hyphens(text).lower()) if w not in _COMMON))


def is_formula(condition: str) -> bool:
    return bool(_FORMULA.match(condition.strip()))


def condition_clauses(text: str) -> list[str]:
    """The conditions in a passage, in its own words."""
    found, until = [], 0
    for m in _STARTS.finditer(text):
        if m.start() < until:
            continue  # inside the clause before it
        stop = (_ENDS if _PROVISO.match(m.group()) else _NEXT).search(text, m.end())
        until = stop.start() if stop else len(text)
        clause = " ".join(text[m.start():until].split())
        if short := _BEFORE_EXPIRY.match(clause):
            clause = short.group()
        if not is_formula(clause):
            found.append(clause)
    return list(dict.fromkeys(found))


def mentions(said: str, clause: str, text: str = "") -> bool:
    """`text` is the passage. Words the clause shares with the rest of it prove nothing: "the
    State Commission may entertain an appeal" is in the rule as well as in its proviso."""
    if _BEFORE_EXPIRY.match(clause):
        return bool(_SAYS_BEFORE_EXPIRY.search(said))
    if period := _PERIOD.match(plain_hyphens(clause)):  # the same length of time is enough
        length = period.group(1).lower()
        return bool(re.search(rf"\b(?:{length}|{_DIGITS.get(length, length)})\b", plain_hyphens(said), re.IGNORECASE))
    rest = set(telling(" ".join(text.split()).replace(clause, " ")))
    words, spoken = telling(clause), set(telling(said))
    words = [w for w in words if w not in rest] or words
    shared = sum(w in spoken for w in words)
    return not words or shared >= 2 or shared / len(words) >= MIN_SHARED


def missing_conditions(said: str, text: str, nearby: Iterable[str] = ()) -> list[str]:
    """The conditions in `text` that neither the finding nor one shown next to it (`nearby`)
    mentions. Not the power to change a figure: that has its own warning."""
    return [c if len(c) <= MAX_QUOTED else c[:MAX_QUOTED].rsplit(" ", 1)[0] + " ..."
            for c in condition_clauses(text) if not any(mentions(s, c, text) for s in (said, *nearby)) and not changeable_figure(c)]


def changeable_figure(text: str) -> str | None:
    """The words that let the government set another figure, if the passage has them."""
    m = _CHANGEABLE.search(text)
    return " ".join(m.group().split()) if m else None
