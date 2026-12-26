"""Are there enough facts to research? Code decides; no LLM call of its own.

The Query Analyst does not rate the facts (it rated "Someone treated me unfairly" as
good enough, and five guessed Acts were researched). In the call that writes the plan it
only quotes the user's words for three things (ResearchPlan.key_facts): how the parties
are connected, what happened, and the legal topic asked about. Here code checks each quote:

  * a word the user did not write does not count, so nothing can be made up;
  * words that fit any dispute ("someone", "unfairly", "loss") do not count;
  * a topic counts only if all of it is the user's ("tenant rights" for "my landlord" does not);
  * an event that only repeats who it is about ("a problem with a company") does not count.

Research goes ahead if one of these holds, in this order:

  1. the query names an Act or a section;
  2. it asks about a legal topic ("bail", "a consumer complaint");
  3. what happened decides the law by itself, whoever did it (theft, accident, arrest);
  4. both the connection and what happened are stated.

Otherwise the run stops and asks for exactly what is missing. The word lists are short
and in plain view: they compare words, not law.
"""

import re

from pydantic import BaseModel, Field

from src.guardrails.research_plan import user_explicit_leads, user_named_acts
from src.schemas.research_plan import ResearchPlan

MAX_GAPS_REPORTED = 5

_VAGUE = set("""
a an the and or but so because if then than now of to for from in on at by with without about into out up down over as
i me my mine myself we us our you your he him his she her they them their it its this that these those there here
who whom whose what which when where why how is am are was were be been being do does did done have has had having
can could will would shall should may might must not no nothing never any some all very really just also recently
someone somebody anyone anybody person persons people man men woman women party parties side other others another
something anything thing things matter situation
treat treated treats treating unfair unfairly bad badly wrong wrongly wronged cheat cheated cheating cheats trick tricked
harm harmed hurt suffer suffered suffering trouble troubles troubling problem problems issue issues
cause caused causes causing loss losses financial financially money amount pay paid pays paying payment
refuse refused refuses refusing give gave given giving back get got take took taken advantage keep kept keeps
legal legally law laws lawful illegal illegally right rights violated violate violation action actions option options remedy
remedies help say says do anything break broke broken promise promised sue suing court case claim claims possible apply
agreement agreements contract contracts deal deals
""".split())
_STANDS_ALONE = re.compile(
    r"\b(?:accident|crash|collid|stole|theft|thief|robb|burgl|assault|attack|beat|hit|stab|shot|kill|murder|rape|molest|stalk"
    r"|threat|blackmail|kidnap|arrest|detain|police|fir\b)\w*", re.IGNORECASE)

RELATIONSHIP, EVENT = "how the people involved are connected", "what happened"
QUESTIONS = {
    RELATIONSHIP: "Who is the other person or organisation to you? For example your employer, landlord, a relative, "
                  "or someone you bought from, sold to or lent money to.",
    EVENT: "What exactly happened? Say what was agreed or expected, and what they did or refused to do.",
}
ALWAYS_ASKED = "When did it happen, and is anything about it in writing?"


class FactDecision(BaseModel):
    """What code decided, and why."""

    enough: bool
    reason: str
    missing: list[str] = Field(default_factory=list)


class ClarificationRequest(BaseModel):
    """Returned instead of findings when there is too little to research."""

    query: str
    questions: list[str]
    known_facts: list[str] = Field(default_factory=list)
    message: str = (
        "There is not enough information to tell which law to research, so nothing was looked up. "
        "Answer what you can and run the query again with the added facts, or choose to go ahead without them."
    )


def _words(text: str) -> list[str]:
    """Lower case, without "won't" and the like, and without "'s", "'ve" after a word."""
    found = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower().replace("’", "'"))
    return [w.split("'")[0] for w in found if not w.endswith("n't")]


def _wrote(word: str, written: set[str]) -> bool:
    """The user's word, or another form of it: "divorce" for "divorced"."""
    return word in written or (len(word) >= 5 and any(w[:5] == word[:5] for w in written))


def telling_words(quote: str | None, query: str) -> list[str]:
    """The words of `quote` that the user wrote and that say something about the case."""
    written = set(_words(query))
    return [w for w in _words(quote or "") if w not in _VAGUE and _wrote(w, written)]


def _topic(quote: str | None, query: str) -> list[str]:
    said = telling_words(quote, query)
    return said if len(said) == len([w for w in _words(quote or "") if w not in _VAGUE]) else []


def decide_facts(plan: ResearchPlan) -> FactDecision:
    query, facts = plan.original_query, plan.key_facts
    if user_named_acts(plan) or user_explicit_leads(plan):
        return FactDecision(enough=True, reason="The query names an Act or a section.")
    if topic := _topic(facts.topic, query):
        return FactDecision(enough=True, reason=f"The query asks about a legal topic: {' '.join(topic)}.")
    event = telling_words(facts.event, query)
    if event and (alone := _STANDS_ALONE.search(" ".join(event))):
        return FactDecision(enough=True, reason=f"What happened decides the area of law: {alone.group(0)}.")
    relationship = telling_words(facts.relationship, query)
    if len({*relationship, *event}) < 2:
        event = []
    missing = [name for name, found in ((RELATIONSHIP, relationship), (EVENT, event)) if not found]
    if not missing:
        return FactDecision(enough=True, reason=f"The connection ({' '.join(relationship)}) and what happened "
                                                f"({' '.join(event)}) are stated.")
    return FactDecision(enough=False, reason=f"The query does not say {' or '.join(missing)}.", missing=missing)


def clarification(plan: ResearchPlan, decision: FactDecision, query: str) -> ClarificationRequest:
    return ClarificationRequest(query=query, questions=[*(QUESTIONS[m] for m in decision.missing), ALWAYS_ASKED],
                                known_facts=plan.facts_provided)


def with_added_facts(query: str, clarifications: str) -> str:
    """The query as the analyst sees it. Both parts are the user's own words."""
    clarifications = clarifications.strip()
    return f"{query}\n\nFurther facts from the user: {clarifications}" if clarifications else query


def fact_limitations(plan: ResearchPlan, decision: FactDecision | None = None) -> list[str]:
    """What the report says about facts that were not given."""
    notes = []
    if not (decision or decide_facts(plan)).enough:
        notes.append("The facts given were not enough to tell which law applies. Research went ahead at the user's "
                     "request, so the Acts reviewed may be the wrong ones.")
    if plan.information_gaps:
        notes.append("Facts not given that could change the answer: " + " | ".join(plan.information_gaps[:MAX_GAPS_REPORTED]))
    return notes
