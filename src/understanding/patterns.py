"""Dates, amounts, percentages, durations and numbers of cases, registrations and laws, found by code.

These have a form that can be recognised, so no model is needed: they are found in the whole
document, in the document's own words, however long it is. What a value MEANS ("the monthly rent")
is not decided here.

A normalised value is given only when there is one way to read it. 03.04.2025 is read day first, as
in India, and carries a note; 03.04.25 is not turned into a date at all.
"""

import re
from collections.abc import Iterator
from datetime import date
from typing import NamedTuple

from src.schemas.understanding import EntityType

_MONTHS = {m: n for n, m in enumerate("january february march april may june july august september october november december".split(), 1)}
_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?"
_UNITS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                                     "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 10**5, "lac": 10**5, "million": 10**6, "crore": 10**7, "billion": 10**9}
_ORDINALS = {w: n for n, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth".split(), 1)}
_SMALL = "|".join(sorted([*_UNITS, *_TENS], key=len, reverse=True))
_WORD_NUMBER = rf"(?:{_SMALL}|{'|'.join(s + 's?' for s in _SCALES)})\b"
_SPELLED = rf"\b{_WORD_NUMBER}(?:(?:\s+and\s+|\s*-\s*|\s+){_WORD_NUMBER})*"
_FIGURE = r"\d[\d,]*(?:\.\d+)?"
_SCALE = r"(?:\s*(?:lakhs?|lacs?|crores?|thousand|million|billion)\b)?"
_CURRENCIES = {"rs": "INR", "₹": "INR", "inr": "INR", "rupee": "INR", "rupees": "INR", "us$": "USD", "usd": "USD", "$": "USD", "eur": "EUR", "€": "EUR",
               "gbp": "GBP", "£": "GBP"}
_CASE_WORD = (r"(?:Petition|Appeals?|Suit|Case|Application|Complaint|Reference|Revision|Arbitration|Execution|FIR|SLP|CWP|PIL|"
              r"(?:W\.?P|S\.?L\.?P|C\.?S|O\.?S|O\.?A|C\.?C|F\.?A|C\.?A|Crl\.?A|M\.?A|I\.?A)\.?)")
_NAME_WORD = r"(?:[A-Z][\w&'’.-]*|\([A-Z][^()]{2,60}\))"
_LAW = (rf"{_NAME_WORD}(?:\s+(?:{_NAME_WORD}|of|and|the|for|to|in|&)){{0,14}}?\s+(?:Act|Code|Rules|Regulations|Ordinance|Sanhita|Adhiniyam)\b"
        r"(?:,?\s*(?:18|19|20)\d{2}\b)?|Act\s+(?:No\.?\s*)?\d{1,3}\s+of\s+(?:18|19|20)\d{2}\b|Code\s+(?:on|of)\s+(?:[A-Z]\w+\s*){1,4},?\s*(?:18|19|20)\d{2}\b|Constitution(?:\s+of\s+India)?")
_CITED = (r"(?:[Ss]ections?|[Ss]ecs?\.|[Uu]/[Ss]\.?|[Aa]rticles?|[Rr]ules?|[Rr]egulations?|[Oo]rder)\s+\d+[A-Z]{0,2}(?:\s*\(\w{1,4}\))*"
          r"(?:(?:\s*,\s*|\s+and\s+|\s+or\s+|\s*&\s*|\s*/\s*|\s+to\s+)\d+[A-Z]{0,2}\b(?:\s*\(\w{1,4}\))*)*")

_PATTERNS: tuple[tuple[EntityType, re.Pattern[str]], ...] = (
    ("registration_number", re.compile(
        r"\b[LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}\b"                 # company (CIN)
        r"|\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b"          # GST
        r"|\b[A-Z]{5}\d{4}[A-Z]\b"                                 # PAN
        r"|(?<![\d,.])\d{4}[ -]\d{4}[ -]\d{4}(?![\d,.])"           # Aadhaar
        r"|(?:Registration|Regn\.?|Document|Licen[cs]e|RERA|Notarial|Folio|Notification)\s+(?:Registration\s+)?"
        r"Nos?\.?\s*[:.-]?\s*(?=[\w/.-]*\d)[A-Z0-9][\w/.()-]*[\w)]|(?:Registration|Notification)\s+No\.?\s*\d+"
        r"|\b(?:S\.\s?O\.|G\.\s?S\.\s?R\.|F\.\s?No\.)\s*(?=[\w/.-]*\d)[\w/.-]*\w(?:\s?\(E\))?")),
    ("property", re.compile(r"\b(?:Survey|Khasra|Khata|Plot|Flat|House|Door|Shop|Gat|CTS|Dag)\s+Nos?\.?\s*[:.-]?\s*[A-Z]{0,2}[-/]?\d[\w/-]*")),
    ("legal_reference", re.compile(rf"(?:{_CITED}(?:\s+(?:of|under)\s+|,\s*))?(?:the\s+)?(?:{_LAW})|{_CITED}(?:\s+of\s+(?:the|this|that)\s+(?:said\s+)?(?:Act|Code|Rules))?")),
    ("case_number", re.compile(
        rf"(?:\b[A-Z][\w.]*(?:\([A-Za-z.]+\))?\s+){{0,3}}\b{_CASE_WORD}(?:\s*\([A-Za-z.]+\))*\.?\s*(?:Nos?\.?\s*)?[:.-]?\s*\d{{1,6}}\s*(?:/|of|-)\s*(?:19|20)\d{{2}}\b")),
    ("date", re.compile(
        rf"\b\d{{1,2}}(?:\s*(?:st|nd|rd|th))?\s+(?:day\s+of\s+)?{_MONTH}\s*,?\s*\d{{4}}\b|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b"
        r"|(?<![\d./-])\d{1,2}([./-])\d{1,2}\1(?:\d{4}|\d{2})(?![\d/-]|\.\d)|(?<![\d-])\d{4}-\d{2}-\d{2}(?![\d-])", re.IGNORECASE)),
    ("amount", re.compile(
        rf"(?:\bRs\b\.?|₹|\bINR\b|\bRupees?\b|\bUS\$|\bUSD\b|\$|\bEUR\b|€|\bGBP\b|£)\s*(?:{_FIGURE}{_SCALE}(?:\s*/-)?|{_SPELLED})"
        rf"|(?<![\w.,]){_FIGURE}{_SCALE}\s*rupees\b|{_SPELLED}\s+rupees\b", re.IGNORECASE)),
    ("percentage", re.compile(
        rf"(?:(?<![\w.,]){_FIGURE}(?:\s*\([^)]{{1,30}}\))?|{_SPELLED})\s*(?:%|per\s*cent(?:um)?\b|percent\b)(?:\s*(?:per|an?|p\.)\s*(?:annum|year|month|a\.?|m\.?)(?!\w))?",
        re.IGNORECASE)),
    ("duration", re.compile(
        rf"(?<!\baged )(?<!\baged about )(?:(?<![\w.,/-])\d{{1,4}}|{_SPELLED})(?:\s*\([^)]{{1,30}}\))?(?:\s+|-)(?:working\s+|calendar\s+|business\s+|consecutive\s+|clear\s+)?"
        r"(?:day|week|month|year)s?\b(?!\s+(?:old|of\s+age))", re.IGNORECASE)),
)
_LEADING = re.compile(r"^(?:(?:The|Under|In|As|Per|By|Of|And|For|To|With|This|That|See|Whereas|If|When|Any|All)\s+)+", re.IGNORECASE)

# "Pin Code", "the Rules and Regulations", "Amendment of Act": capitals, but no law is named.
_NOT_A_LAW = frozenset("act acts code rules regulations ordinance and of the in to for a pin stamp postal area bar dress central state principal said amendment prescribed".split())


class Found(NamedTuple):
    entity_type: EntityType
    value: str  # as written
    normalised: str | None
    note: str | None
    start: int


# --- Numbers -----------------------------------------------------------------------------

def spelled_number(text: str) -> int | None:
    """"one lakh twenty-five thousand" -> 125000. None if it is not one number ("ten fifteen")."""
    total = part = 0
    last = None
    for word in re.findall(r"[a-z]+", text.lower()):
        word = word if word in _UNITS else word.rstrip("s")
        if word == "and":
            continue
        if word in _SCALES:
            if word == "hundred":
                part = (part or 1) * 100
            else:
                total, part = total + (part or 1) * _SCALES[word], 0
        elif word in _TENS or word in _UNITS:
            if last in ("unit", "ten" if word in _TENS or _UNITS.get(word, 0) >= 10 else ""):
                return None
            part += _TENS.get(word) or _UNITS.get(word, 0)
        else:
            return None
        last = "scale" if word in _SCALES else "ten" if word in _TENS else "unit"
    return total + part if last else None


def _value(text: str) -> float | int | None:
    if m := re.search(rf"({_FIGURE})({_SCALE})", text, re.IGNORECASE):
        try:
            number = float(m[1].replace(",", ""))
        except ValueError:
            return None
        number *= _SCALES.get(m[2].strip().lower().rstrip("s"), 1)
        number = round(number, 4)
        return int(number) if number == int(number) else number
    return spelled_number(re.sub(r"\([^)]*\)|\b(?:rupees?|rs|inr|only)\b\.?", " ", text, flags=re.IGNORECASE))


def _month(word: str) -> int | None:
    return next((n for m, n in _MONTHS.items() if m.startswith(word.lower().rstrip(".")[:3])), None)


def numbers_in(text: str, source: bool = False) -> set[str]:
    """Every number a text mentions, in figures: "Rs. 4.5 lakh" gives 450000. For a `source` also its
    parts and months ("5 March 2026": 5, 3, 2026), so that another way to write it still matches."""
    plain = re.sub(r"(?<=\d),(?=\d)", "", re.sub("[\u2010-\u2013]", "-", text))
    found = set()
    for m in re.finditer(rf"(\d+(?:\.\d+)?)({_SCALE})", plain, re.IGNORECASE):
        found |= {_short(m[1])} if source or not m[2].strip() else set()
        if m[2].strip():
            found.add(_short(str(_value(m[0]))))
    for m in re.finditer(_SPELLED, plain, re.IGNORECASE):
        if not source and all(w.rstrip("s") in _SCALES for w in re.findall(r"[a-z]+", m[0].lower())):
            continue  # the "lakh" of "32 lakh", counted above
        number = spelled_number(m[0])
        if number is not None and (source or number > 1):  # "one of them" is not a number to check
            found.add(str(number))
        if source:
            found |= {str(n) for w in re.findall(r"[a-z]+", m[0].lower()) if (n := _UNITS.get(w, _TENS.get(w))) is not None}
    if source:
        found |= {str(n) for w, n in _ORDINALS.items() if re.search(rf"\b{w}\b", plain, re.IGNORECASE)}
        found |= {str(_month(m[0])) for m in re.finditer(_MONTH, plain, re.IGNORECASE)}
        for m in re.finditer(r"\d+(?:\.\d+)+", plain):  # 12.05.2025
            found |= {_short(p) for p in m[0].split(".")}
    return found


def _short(number: str) -> str:
    whole, _, rest = number.partition(".")
    rest = rest.rstrip("0")
    return (whole.lstrip("0") or "0") + (f".{rest}" if rest else "")


# --- Normalising ---------------------------------------------------------------------------

def _normal_date(text: str) -> tuple[str | None, str | None]:
    note = None
    if m := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text):
        year, month, day = map(int, m.groups())
    elif m := re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d+)", text):
        day, month, year = map(int, m.groups())
        if len(m[3]) == 2:
            return None, "Two-digit year: not turned into a date."
        if month > 12 >= day:
            day, month = month, day
        elif day <= 12 and day != month:
            note = "Read as day, month, year, as usual in India."
    else:
        word = re.search(_MONTH, text, re.IGNORECASE)
        day, year = (int(n) for n in re.findall(r"\d+", text))
        month = _month(word[0])
    try:
        return date(year, month, day).isoformat(), note
    except ValueError:
        return None, "Not a date that exists."


def _normalise(kind: EntityType, text: str) -> tuple[str | None, str | None]:
    if kind == "date":
        return _normal_date(text)
    if kind == "amount":
        currency = next((code for sign, code in _CURRENCIES.items() if re.search(rf"(?<![a-z]){re.escape(sign)}(?![a-z])", text.lower())), None)
        value = _value(text)
        return (f"{value} {currency}", None) if value is not None and currency else (None, None)
    if kind == "percentage":
        value = _value(re.sub(r"\([^)]*\)|per\s*cent.*|percent.*|%.*", "", text, flags=re.IGNORECASE | re.DOTALL))
        tail = re.split(r"%|per\s*cent(?:um)?|percent", text, maxsplit=1, flags=re.IGNORECASE)[-1].lower()
        period = " per month" if re.search(r"month|p\.\s*m", tail) else " per year" if re.search(r"annum|year|p\.\s*a", tail) else ""
        return (f"{value}%{period}", None) if value is not None else (None, None)
    if kind == "duration":
        value = _value(re.sub(r"\([^)]*\)|(?:working|calendar|business|consecutive|clear)|(?:day|week|month|year)s?\b", "", text, flags=re.IGNORECASE))
        unit = re.search(r"(working|calendar|business|consecutive|clear)?\s*(day|week|month|year)", text, re.IGNORECASE)
        kind_of_day = f"{unit[1].lower()} " if unit[1] else ""
        return (f"{value} {kind_of_day}{unit[2].lower()}{'' if value == 1 else 's'}", None) if value is not None else (None, None)
    return None, None


# --- Finding ---------------------------------------------------------------------------------

def find_entities(text: str) -> list[Found]:
    """In order. Where two kinds overlap the first in _PATTERNS wins: "2025" in "W.P. 12 of 2025"
    belongs to the case number."""
    taken: list[tuple[int, int]] = []
    found: list[Found] = []
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            start, value = m.start(), m[0]
            if kind in ("legal_reference", "case_number") and (lead := _LEADING.match(value)):
                start, value = start + lead.end(), value[lead.end():]
            if kind == "legal_reference":
                if not re.search(r"\d", value) and set(re.findall(r"[a-z]+", value.lower())) <= _NOT_A_LAW:
                    continue
                if re.fullmatch(r"(?:rule|regulation|order|article)s?\s+\d+.*", value, re.IGNORECASE) and "Act" not in value and value[0].isupper() and text[:start].strip() == "":
                    continue  # the document's own numbering: "Article 5 ..."
            end = start + len(value)
            if any(a < end and start < b for a, b in taken):
                continue
            taken.append((start, end))
            found.append(Found(kind, value.strip(), *_normalise(kind, value.strip()), start))
    return sorted(found, key=lambda f: f.start)


def normalised(text: str) -> str | None:
    """The one date, amount, percentage or duration that a value consists of, normalised."""
    found = [f for f in find_entities(text) if f.normalised]
    if len(found) != 1:
        return None
    rest = text.replace(found[0].value, " ")
    # "Rs. 25,000 per month" is that amount; "Rs. 25,000 or the market rent" is more than that.
    return found[0].normalised if len(re.findall(r"[^\W\d_]+", rest)) <= 3 else None


_DUTY = re.compile(r"\b(?:(?:is|are|was|were|be|been|hereby|stands?)\s+)?(?:directed|ordered|required|liable|obliged|bound|instructed|agrees?|agreed|undertakes?|promises?)\s+to\s+(?:(?!(?:sup|ap|re|com|im|multi)ply|rely)\w+ly\s+)?"
                   r"(?:be\s+)?(?P<a>[a-z]+)|\b(?:shall|must|will|has\s+to|have\s+to|is\s+to|are\s+to)\s+(?:not\s+)?(?:also\s+|(?!(?:sup|ap|re|com|im|multi)ply|rely)\w+ly\s+)?(?:be\s+)?(?P<b>[a-z]+)", re.IGNORECASE)
_IRREGULAR = {"pay": "paid", "repay": "repaid", "give": "gave given", "make": "made", "take": "took taken", "send": "sent", "sell": "sold", "keep": "kept",
              "hold": "held", "bring": "brought", "bear": "bore borne", "leave": "left", "do": "did done", "hand": "handed", "return": "returned"}
_OBJECT = r"(?:the|an?|all|any|his|her|its|their|this|that|rs|inr|₹|\d|[A-Z])"


def duties(text: str) -> Iterator[tuple[int, str, str]]:
    """(position, words, verb) of what someone is told or has agreed to do: "is directed to deposit", "shall pay"."""
    for m in _DUTY.finditer(text):
        yield m.start(), m[0], (m["a"] or m["b"]).lower()


def _past(verb: str) -> set[str]:
    if verb in _IRREGULAR:
        return set(_IRREGULAR[verb].split())
    if verb.endswith("ed"):  # "shall be deposited"
        return {verb}
    regular = verb + "d" if verb.endswith("e") else verb[:-1] + "ied" if re.search(r"[^aeiou]y$", verb) else verb + "ed"
    return {regular, verb + verb[-1] + "ed"}


def told_as_done(said: str, source: str) -> bool:
    """The source tells someone to do it ("is directed to deposit Rs. 2,00,000"), and this says that it
    happened ("deposited Rs. 2,00,000"). Only for a verb that the source has as a duty and never as done."""
    for _, _, verb in duties(source):
        for past in _past(verb):
            happened = rf"\b(?:(?:was|were|has|have|had)\s+(?:been\s+)?(?:\w+ly\s+)?{past}\b|(?i:{past})\s+{_OBJECT})"
            for m in re.finditer(happened, said):
                if not re.search(r"\b(?:be|is|are|not|to|if|when|unless|until|once|after)\s+$", said[:m.start()], re.IGNORECASE) and not re.search(happened, source):
                    return True
    return False


def blanks(text: str) -> Iterator[re.Match[str]]:
    """Places left open in a form: "______", "..........", "………"."""
    return re.finditer(r"_{3,}|\.{5,}|…{2,}|(?:\.\s){5,}", text)
