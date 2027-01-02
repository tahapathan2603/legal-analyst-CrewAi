"""What a sentence about the law may not do. Code only; it compares words and does not know the law.

Quotes and sources of the law itself are checked by the Legal Research Engine. Here it is about the
sentences written from them: each needs a passage, and none may bring in law, court decisions or
figures that are not in the material, or say as a fact what only a court can decide.
"""

import re
from collections.abc import Iterable, Sequence

from src.guardrails.research_plan import act_key, names_act, sections_cited
from src.schemas.legal_interpretation import LegalSource
from src.understanding.patterns import numbers_in

_KIND = r"(?:Act|Code(?!\s+of\s+C)|Sanhita|Adhiniyam|Ordinance)\b"
_ACT = re.compile(rf"\b(?:(?!{_KIND})[A-Z][\w'’&-]*,?\s+(?:\([^)]{{1,60}}\)\s+)?(?:(?:of|and|the|for|in|to|from|by|on)\s+)*){{1,10}}{_KIND}(?:,?\s*(?:of\s+)?\d{{4}})?|\bCode\s+of\s+(?:Civil|Criminal)\s+Procedure\b")
_SHORT = re.compile(r"\b(?:RERA|IPC|CPC|CrPC|BNSS?|BSA|SARFAESI|FEMA|IBC|MSMED|ICA|TPA)\b")
_ARTICLE = re.compile(r"\barticles?\s+(\d+[A-Z]?)\b", re.IGNORECASE)
# Words that open a sentence and are no part of a name: "Under the Indian Contract Act", "This Act".
_OPENERS = frozenset("under the this that these such any an a in by if since as when where because however both although while for of and central state parent said same".split())
_COURTS = re.compile(
    r"\b[A-Z][\w.&]*\s+v(?:s|ersus)?\.?\s+[A-Z]|\b(?:Supreme|High|Apex)\s+Court\b|\bcourts?\s+(?:in\s+India\s+|generally\s+|usually\s+|often\s+|typically\s+|consistently\s+)*(?:have|has|had|held|hold|holds|ruled|rules?|tend|view|interpret\w*|strike|refuse)\b"
    r"|\b(?:judicial|court)\s+(?:decisions?|precedents?|interpretations?|rulings?)\b|\bprecedents?\b|\bcase[\s-]law\b|\bsettled\s+law\b|\b(?:AIR|SCC|SCR)\b", re.IGNORECASE)
_VERDICT = re.compile(  # "a valid reason" and "a legal notice" are no verdict, "is valid" is one
    r"\b(?:void|illegal|unlawful|unenforceable|invalid|unconstitutional)\b|\b(?:violates?|contravenes?)\b"
    r"|\b(?:is|are|be|remains?|stays?|stands?)\s+(?:\w+\s+){0,2}?(?:valid|enforceable|lawful|legal|binding)\b", re.IGNORECASE)
_HEDGE = re.compile(r"\b(?:may|might|could|can|would|likely|unlikely|appears?|seems?|probably|possibly|perhaps|questionable|doubt\w*|if|unless|whether|depends?|risk\w*|generally|ordinarily|extent|question|uncertain|unclear|potential\w*)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.;!?])\s+")


def asserts_verdict(text: str) -> bool:
    """"The clause is void." A question, and "may be void", are not."""
    return any(_VERDICT.search(s) and not _HEDGE.search(s) and not s.rstrip().endswith("?") for s in _SENTENCE.split(text))


def laws_named(text: str, allowed: str) -> list[str]:
    """Acts, sections and articles in `text` that `allowed` does not name."""
    known = f" {act_key(allowed)} "
    out = []
    for m in _ACT.finditer(text):
        words = act_key(re.sub(r",?\s*(?:of\s+)?\d{4}$", "", m[0])).split()
        while words and words[0] in _OPENERS:
            words.pop(0)
        if len(words) > 1 and f" {' '.join(words)} " not in known:
            out.append(m[0].strip())
    acts = [m[0] for m in _ACT.finditer(allowed)]
    out += [m[0] for m in _SHORT.finditer(text) if m[0] not in allowed and not any(names_act(m[0], a) for a in acts)]
    out += [f"article {n}" for n in _ARTICLE.findall(text) if n not in _ARTICLE.findall(allowed)]
    return out + [f"section {s}" for s in sorted(sections_cited(text) - sections_cited(allowed))]


def refusal(text: str, sources: Sequence[LegalSource], material: str, *, conclusion: bool, needs_source: bool = True) -> str | None:
    """Why this sentence cannot be used. `material`: everything the model was shown.
    `conclusion`: it is about this clause, so it may not pass judgement."""
    if not text.strip():
        return "it is empty"
    if needs_source and not sources:
        return "it names no passage of the law that was found"
    if laws := laws_named(text, material):
        return f"it names {laws[0]}, which is not in the law that was found"
    if (m := _COURTS.search(text)) and m[0].casefold() not in material.casefold():
        return f"it speaks of court decisions (\"{m[0]}\"), and none were searched"
    if numbers := sorted(numbers_in(text) - numbers_in(material, source=True)):
        return f"it has a figure that is not in the material: {', '.join(numbers)}"
    if conclusion and asserts_verdict(text):
        return "it passes judgement on the clause as if it were certain"
    return None


def resting_on_nothing(source_ids: Iterable[str], refused: set[str], standing: set[str]) -> bool:
    """Every passage it names was read wrongly by a statement of law that is gone, and by none that is left."""
    return all(i in refused and i not in standing for i in source_ids)
