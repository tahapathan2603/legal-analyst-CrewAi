"""Are there enough facts to research? Code's side of that decision. No LLM.

The Query Analyst rates the facts in the same call that writes the plan
(ResearchPlan.fact_sufficiency), so this costs no extra request. Code then applies
two rules the model cannot be relied on for:

  * a query that names an Act or a section can always be researched;
  * "insufficient" without a question to ask the user is not actionable.

In both cases the plan becomes partially_sufficient: research goes ahead and the
report lists what was not known.
"""

from pydantic import BaseModel, Field

from src.guardrails.research_plan import user_explicit_leads, user_named_acts
from src.schemas.research_plan import MAX_CLARIFICATION_QUESTIONS, ResearchPlan

MAX_GAPS_REPORTED = 5


class ClarificationRequest(BaseModel):
    """Returned instead of findings when there is too little to research."""

    query: str
    questions: list[str]
    known_facts: list[str] = Field(default_factory=list)
    message: str = (
        "There is not enough information to tell which law to research, so nothing was looked up. "
        "Answer what you can and run the query again with the added facts, or choose to go ahead without them."
    )


def settle_fact_sufficiency(plan: ResearchPlan) -> ResearchPlan:
    """The plan with a fact_sufficiency code can act on, and at most three questions."""
    questions = list(dict.fromkeys(q.strip() for q in plan.clarification_questions if q.strip()))
    verdict = plan.fact_sufficiency
    if verdict == "insufficient" and (not questions or user_named_acts(plan) or user_explicit_leads(plan)):
        verdict = "partially_sufficient"
    return plan.model_copy(update={"fact_sufficiency": verdict,
                                   "clarification_questions": questions[:MAX_CLARIFICATION_QUESTIONS]})


def with_added_facts(query: str, clarifications: str) -> str:
    """The query as the analyst sees it. Both parts are the user's own words."""
    clarifications = clarifications.strip()
    return f"{query}\n\nFurther facts from the user: {clarifications}" if clarifications else query


def fact_limitations(plan: ResearchPlan) -> list[str]:
    """What the report says about facts that were not given."""
    if plan.fact_sufficiency == "sufficient":
        return []
    unknown = (plan.clarification_questions or plan.information_gaps)[:MAX_GAPS_REPORTED]
    notes = []
    if plan.fact_sufficiency == "insufficient":
        notes.append("The facts given were not enough to tell which law applies. Research went ahead at the user's "
                     "request, so the Acts reviewed may be the wrong ones.")
    if unknown:
        notes.append("Facts not given that could change the answer: " + " | ".join(unknown))
    return notes
