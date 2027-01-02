"""Amounts, frequencies, time limits and simple totals of a finding. Code only, so no model can get a figure wrong.

Nothing is completed: a date is not worked out from a duration, and a total only if the contract
states every number that goes into it.
"""

import re
from collections.abc import Iterable, Sequence

from src.schemas.contract_analysis import Amount, ContractFinding, TimeLimit
from src.understanding.patterns import blanks, find_entities, spelled_number

# The thing is paid, not only named: "must insure the flat for Rs. 10 lakh" pays nobody Rs. 10 lakh.
_PAYS = re.compile(r"\b(?:re|pre)?pa(?:y|ys|id|yable|yment|yments)\b|\bdeposit(?!\s+account)|\brefund\w*|\breimburs\w+|\bbears?\b|\bborne\b|\bcharges?\b|\binterest\b|\brecover\b|\bdeduct\b|\bcompensat\w+",
                   re.IGNORECASE)
_RECURRING = re.compile(r"\b(?:each|every)\s+(?:\w+\s+){0,2}?(?:day|week|fortnight|month|quarter|year)\b|\b(?:daily|weekly|monthly|quarterly|yearly|annual(?:ly)?)\b|\bper\s+(?:month|annum|year|week|day|quarter)\b", re.IGNORECASE)
_FREQUENCY = (("daily", r"daily|(?:each|every|per)\s+day"), ("weekly", r"weekly|(?:each|every|per)\s+week"), ("monthly", r"monthly|(?:each|every|per)\s+(?:\w+\s+){0,2}?month"),
              ("quarterly", r"quarterly|(?:each|every|per)\s+(?:\w+\s+){0,2}?quarter"), ("yearly", r"yearly|annual(?:ly)?|(?:each|every|per)\s+(?:\w+\s+){0,2}?(?:year|annum)"))
_RATE = re.compile(r"(?:%|per\s?cent)\s*(?:\([^)]*\)\s*)?(?:per\s+(?:annum|year|month)|a\s+(?:year|month)|p\.?\s?a\.?)", re.IGNORECASE)  # the year of a rate is not a frequency
_WAGE = r"(?P<what>(?:gross |basic |monthly )?(?:rent|salary|wages|remuneration|licen[cs]e fee))"
_MULTIPLE = re.compile(rf"(?P<n>(?:[a-z-]+\s*)?\(\s*\d{{1,2}}\s*\)|\b\d{{1,2}}|\b[a-z]+(?:-[a-z]+)?)\s+months?['’]?s?\s+(?:of\s+)?{_WAGE}", re.IGNORECASE)
_BLANK_SUM = re.compile(r"(?:Rs\.?|₹|INR|Rupees)\s*$", re.IGNORECASE)
_HOURS = re.compile(r"(?:(?P<word>[a-z]+(?:-[a-z]+)?)\s*)?\(?\b(?P<n>\d{1,3})\)?\s*(?:working\s+|clear\s+)?hours?\b", re.IGNORECASE)
_UNIT = re.compile(r"(?P<n>\d+(?:\.\d+)?)\s+(?P<unit>[a-z ]+)$")


def amounts_in(sentence: str) -> list[Amount]:
    out, taken = [], []
    for m in _MULTIPLE.finditer(sentence):
        if _count(m["n"]):
            taken.append(m.span())
            out.append(Amount(text=m[0].strip(), amount_type="multiple", calculation="inputs_missing"))
    for f in find_entities(sentence):
        if f.entity_type not in ("amount", "percentage") or any(a <= sentence.find(f.value) < b for a, b in taken):
            continue
        currency = f.normalised.split()[-1] if f.entity_type == "amount" and f.normalised else None
        out.append(Amount(text=f.value, value=f.normalised, currency=currency, amount_type="sum" if f.entity_type == "amount" else "percentage"))
    for m in blanks(sentence):
        if _BLANK_SUM.search(sentence[:m.start()]):
            out.append(Amount(text="left blank", currency="INR", amount_type="blank", calculation="inputs_missing"))
            break
    return out


def _count(text: str) -> int | None:
    figure = re.search(r"\d+", text)
    return int(figure[0]) if figure else spelled_number(text.strip())


def pays(sentence: str) -> bool:
    return bool(_PAYS.search(sentence))


def frequency_of(sentence: str) -> str | None:
    """The first one. That a rate is "per annum" does not say how often anything is paid."""
    plain = _RATE.sub("%", sentence)
    found = sorted((m.start(), name) for name, words in _FREQUENCY if (m := re.search(rf"\b(?:{words})\b", plain, re.IGNORECASE)))
    return found[0][1] if found else None


def time_limit(words: str, trigger: str | None) -> TimeLimit:
    found = [f for f in find_entities(words) if f.entity_type in ("date", "duration")]
    dates, durations = [f for f in found if f.entity_type == "date"], [f for f in found if f.entity_type == "duration"]
    if _RECURRING.search(words) and not durations:
        return TimeLimit(text=words, kind="recurring", trigger=trigger)
    if dates and not durations:
        return TimeLimit(text=words, kind="date", value=dates[0].normalised, trigger=trigger)
    value = durations[0].normalised if durations else f"{m['n']} hours" if (m := _HOURS.search(words)) else None
    unit = m["unit"] if value and (m := _UNIT.search(value)) else None
    return TimeLimit(text=words, kind="duration" if value else "other", value=value, unit=unit, trigger=trigger)


def calculate(findings: Sequence[ContractFinding]) -> None:
    """"six months' rent", if the contract states exactly one monthly rent. Otherwise the inputs are missing, and it says so."""
    for f in findings:
        for a in f.amounts:
            if a.amount_type != "multiple":
                continue
            m = _MULTIPLE.search(a.text)
            what, count = m["what"].lower().split()[-1], _count(m["n"])
            monthly = {b.value for g in findings if g.frequency == "monthly" and g.kind in ("duty", "statement") and re.search(rf"\b{what}\b", g.sentence, re.IGNORECASE)
                       for b in g.amounts if b.amount_type == "sum" and b.value and len([x for x in g.amounts if x.amount_type == "sum"]) == 1}
            if len(monthly) == 1:
                number, currency = monthly.pop().split()
                total = count * float(number)
                a.calculation, a.currency = "calculated", currency
                a.calculated = f"{total:,.0f} {currency} ({count} x {float(number):,.0f}, the monthly {what})"


def same_numbers(a: Iterable[Amount], b: Iterable[Amount]) -> bool:
    return [x.value or x.text for x in a] == [x.value or x.text for x in b]
