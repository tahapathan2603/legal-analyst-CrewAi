"""The telling words of a plan: what sections, Schedule entries and passages are matched with.

Code only. Words come from the plan's own text, never from the model's opinion of what
matters, and each Act is matched only with the parts of the plan about that Act.
"""

import re
from typing import NamedTuple

from src.guardrails.research_findings import lookup_key
from src.guardrails.research_plan import names_act
from src.schemas.research_plan import ProvisionLead, ResearchPlan

MAX_TERMS = 12

# Words that say nothing about which passage matters.
STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each either few for from further
had has have having he her here hers him his how i if in into is it its itself just may me might
more most must my no nor not now of off on once only or other our out over own same shall she should
so some such than that the their them then there these they this those through to too under until
up upon very was we were what when where whether which while who whom why will with would you your
act acts section sections provision provisions law laws legal statute statutory india indian
central rule rules regulation regulations specific relevant applicable apply applies govern governs
available entitle per whose within without user query case cases
contain contains provide provides include includes deal deals relate relating cover covers potentially possibly
""".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def _stem(word: str) -> str:
    """Very light normalisation so one term covers simple inflections:
    'delayed' -> 'delay', 'amounts' -> 'amount'. Matching is by word prefix on
    both sides (India Code also stems), so the stem still finds 'delayed'."""
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is", "ies")):
        return word[:-1]
    return word


def _words(text: str, exclude: set[str]) -> list[str]:
    words = []
    for raw in _WORD.findall(text):
        if raw.isupper() and len(raw) > 1:  # acronyms such as RERA, CPA: not statutory wording
            continue
        word = _stem(raw.lower())
        if word in STOPWORDS or word in exclude or not 3 <= len(word) <= 40:
            continue
        words.append(word)
    return words


class _ActScope(NamedTuple):
    questions: list  # the research questions about this Act
    texts: list[str]  # everything its words may be taken from


def _act_scopes(plan: ResearchPlan) -> dict[str, _ActScope]:
    """Which parts of the plan belong to which Act, so one Act is never read with
    another legal issue's vocabulary. Keyed by lookup_key(act).

      * An Act's own lead reasons always belong to it.
      * A question or key concept that names Acts belongs to exactly those Acts.
      * One that names none belongs to the single Act whose own words it shares
        most. If no Act or several Acts fit equally, it is left out: a missing
        word only narrows the match, a foreign one points it at the wrong passages.

    Questions are assigned first; key concepts are then compared with the Act's
    reasons and its questions.
    """
    acts: dict[str, list[ProvisionLead]] = {}
    for lead in plan.provision_leads:
        acts.setdefault(lookup_key(lead.act, None)[0], []).append(lead)
    texts = {key: [l.reason for l in leads] for key, leads in acts.items()}

    def owners(text: str) -> list[str]:
        named = [key for key, leads in acts.items() if names_act(text, leads[0].act)]
        if named:
            return named
        words = set(_words(text, set()))
        shared = {key: len(words & set(_words(" ".join([leads[0].act, *texts[key]]), set())))
                  for key, leads in acts.items()}
        best = max(shared.values(), default=0)
        fits = [key for key, n in shared.items() if n == best]
        return fits if best and len(fits) == 1 else []

    # Decide every question before adding any, so the plan's order does not matter.
    assigned = [(q, owners(q.question)) for q in plan.research_questions]
    questions = {key: [q for q, keys in assigned if key in keys] for key in acts}
    for key in acts:
        texts[key] += [q.question for q in questions[key]]
    concepts = [(c, owners(c)) for c in plan.key_concepts]
    for key in acts:
        texts[key] += [c for c, keys in concepts if key in keys]
    return {key: _ActScope(questions[key], texts[key]) for key in acts}


def plan_lead_for_act(plan: ResearchPlan, act_name: str) -> ProvisionLead | None:
    """The plan lead for an Act, under the plan's or India Code's name for it."""
    key = lookup_key(act_name, None)[0]
    return next((l for l in plan.provision_leads if lookup_key(l.act, None)[0] == key), None)


def act_terms(plan: ResearchPlan, act_name: str, max_terms: int = MAX_TERMS) -> list[str]:
    """The words of the plan's texts about one Act (_act_scopes), without the Act's own name:
    those most of the texts use first. [] if the plan does not name the Act."""
    lead = plan_lead_for_act(plan, act_name)
    if lead is None:
        return []
    act_words = {_stem(w) for w in _words(lead.act, set())}
    counts: dict[str, int] = {}
    for text in _act_scopes(plan)[lookup_key(lead.act, None)[0]].texts:
        for word in dict.fromkeys(_words(text, act_words)):  # once per text
            counts[word] = counts.get(word, 0) + 1
    return sorted(counts, key=lambda w: -counts[w])[:max_terms]  # a stable sort: ties keep the plan's order


def act_question_words(plan: ResearchPlan, act_name: str) -> dict[str, list[str]]:
    """question_id -> the (stemmed) words of each research question about the Act."""
    lead = plan_lead_for_act(plan, act_name)
    if lead is None:
        return {}
    act_words = {_stem(w) for w in _words(lead.act, set())}
    questions = _act_scopes(plan)[lookup_key(lead.act, None)[0]].questions
    return {q.question_id: list(dict.fromkeys(_words(q.question, act_words))) for q in questions}
