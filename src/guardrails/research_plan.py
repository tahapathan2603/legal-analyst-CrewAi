"""Semantic checks for a ResearchPlan, used as a CrewAI task guardrail.

The schema guarantees the plan's *shape*. These checks look at its *meaning*,
for mistakes the model actually makes. When a check fails, CrewAI re-runs the
task with our error message as feedback, so the model can correct itself.

The checks are deliberately simple text heuristics: they catch the common,
clear-cut mistakes and are cheap and predictable. They are not legal analysis.
"""

import re
from typing import Any

from crewai.tasks.task_output import TaskOutput

from src.schemas.research_plan import ProvisionLead, ResearchPlan

# Words that don't distinguish one Act from another.
_GENERIC_ACT_WORDS = {"the", "act", "of", "and", "indian", "india", "code", "rules"}


def _act_keywords(act: str) -> set[str]:
    words = re.findall(r"[a-z]+", act.lower())
    return {w for w in words if w not in _GENERIC_ACT_WORDS and len(w) > 2}


def _section_number(section: str | None) -> str | None:
    """'18(1)' -> '18', 's. 74' -> '74'."""
    if not section:
        return None
    match = re.search(r"\d+[A-Z]?", section)
    return match.group(0) if match else None


def _has_word(word: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


# A guardrail that complains wrongly makes CrewAI retry, and after
# guardrail_max_retries the whole task fails. So both checks below flag a
# problem only on strong evidence and accept missing some mislabels.


def clearly_in_query(lead: ProvisionLead, query: str) -> bool:
    """True only if the query names both the section number and the Act's name."""
    text = query.lower()
    number = _section_number(lead.section)
    keywords = _act_keywords(lead.act)
    if number is None or not keywords:
        return False
    return _has_word(number.lower(), text) and all(_has_word(w, text) for w in keywords)


def clearly_not_in_query(lead: ProvisionLead, query: str) -> bool:
    """True only if neither the section number nor any Act keyword appears.

    Act-only leads are never flagged: users write abbreviations ('RERA') that
    keyword matching can't recognise.
    """
    text = query.lower()
    number = _section_number(lead.section)
    if number is None:
        return False
    return not _has_word(number.lower(), text) and not any(
        _has_word(w, text) for w in _act_keywords(lead.act)
    )


# A section cited as a section: "Section 73", "sec. 73", "s.73(1)", "ss. 73 and 74",
# "u/s 18". A bare number ("18 months", "flat 73", "builder's 18") is not a citation.
_NUMBER = (r"\d+[a-z]{0,3}(?![a-z0-9])(?:\s*\(\w+\))*"
           r"(?!\s*(?:%|(?:months?|years?|days?|weeks?|lakhs?|crores?|percent|rupees)\b))")
_CITATION = re.compile(
    rf"(?:(?<![\w'’])(?:sections?|secs?|ss?|u/ss?)\.?|§+)\s*"
    rf"({_NUMBER}(?:(?:\s*(?:,|&|/|-|\band\b|\bor\b|\bto\b)\s*)+(?:(?:sections?|secs?|ss?)\.?\s*)?{_NUMBER})*)",
    re.IGNORECASE,
)


def sections_cited(query: str) -> set[str]:
    """Section numbers the text cites as sections, without subsections: {'73', '25F'}."""
    cited = set()
    for match in _CITATION.finditer(query):
        cited.update(n.upper() for n in re.findall(r"\d+[A-Za-z]{0,3}", re.sub(r"\(\w+\)", "", match.group(1))))
    return cited


def act_key(act: str) -> str:
    """An Act name normalised for comparison: case, punctuation and a leading
    'The' ignored (the same as lookup_key's Act part in research_findings)."""
    act = re.sub(r"[^a-z0-9 ]", " ", act.lower())
    act = re.sub(r"\s+", " ", act).strip()
    return re.sub(r"^the ", "", act)


def names_act(text: str, act: str) -> bool:
    """The text names the Act in full (year optional) or by its acronym (RERA, ICA)."""
    name = act_key(re.sub(r",?\s*\d{4}\.?$", "", act))
    if name and name in act_key(text):
        return True
    # An acronym keeps the Act's initials in order and may drop one: "Real Estate
    # (Regulation and Development) Act" has R-E-R-D-A, and is called RERA.
    initials = "".join(w[0] for w in name.split() if w not in ("and", "of", "the", "for")).upper()
    for token in re.findall(r"\b[A-Z]{3,}\b", text):
        letters = iter(initials)
        if token[0] == initials[:1] and len(token) >= len(initials) - 1 and all(c in letters for c in token):
            return True
    return False


def user_named_acts(plan: ResearchPlan) -> set[str]:
    """act_key of every plan Act the USER's query names (in full or by acronym).
    Decided by code from the query, not from the leads' origin labels. An Act
    the analyst added on its own is not in this set."""
    return {act_key(lead.act) for lead in plan.provision_leads if names_act(plan.original_query, lead.act)}


def user_explicit_leads(plan: ResearchPlan) -> set[int]:
    """Positions in plan.provision_leads of the sections the USER named.

    Decided by code from the query, because `origin` is written by the model:
      * the query must cite that number as a section, and
      * the lead must be labelled mentioned_by_user, or (if no lead with that
        number is) the query must name its Act in full.
    Anything else with a section number is only the analyst's suggestion.
    """
    cited = sections_cited(plan.original_query)
    numbers = {}
    for i, lead in enumerate(plan.provision_leads):
        match = re.search(r"\d+[A-Za-z]{0,3}", lead.section or "")
        if match and match.group(0).upper() in cited:
            numbers[i] = match.group(0).upper()
    labelled = {i for i in numbers if plan.provision_leads[i].origin == "mentioned_by_user"}
    labelled_numbers = {numbers[i] for i in labelled}
    return labelled | {
        i for i, number in numbers.items()
        if number not in labelled_numbers and clearly_in_query(plan.provision_leads[i], plan.original_query)
    }


def find_semantic_problems(plan: ResearchPlan) -> list[str]:
    problems = []

    # 1. Lead origin must match what the user actually wrote.
    for lead in plan.provision_leads:
        if lead.origin == "mentioned_by_user" and clearly_not_in_query(lead, plan.original_query):
            problems.append(
                f"'{lead.reference}' is marked mentioned_by_user, but the query "
                "does not name it. Mark it analyst_suggestion."
            )
        if lead.origin == "analyst_suggestion" and clearly_in_query(lead, plan.original_query):
            problems.append(
                f"'{lead.reference}' is named in the user's query, so its origin "
                "must be mentioned_by_user."
            )

    # 2. Unknown jurisdiction + jurisdiction-specific leads = a hidden assumption.
    if plan.jurisdiction_basis == "unknown" and plan.provision_leads:
        mentions_jurisdiction = any(
            "jurisdiction" in a.lower() or "governed by" in a.lower() or "india" in a.lower()
            for a in plan.assumptions
        )
        if not mentions_jurisdiction:
            problems.append(
                "Jurisdiction is Unknown, yet you suggested statutory leads from "
                "specific Acts. Add an explicit entry to assumptions stating which "
                "jurisdiction's law you planned for (e.g. 'Assumed Indian law "
                "applies because ...'), and add the missing jurisdiction to "
                "information_gaps."
            )

    return problems


def research_plan_guardrail(output: TaskOutput) -> tuple[bool, Any]:
    """CrewAI guardrail: (True, output) to accept, (False, feedback) to retry."""
    plan = output.pydantic
    if not isinstance(plan, ResearchPlan):
        return False, "The output was not a valid ResearchPlan. Return JSON matching the schema."

    problems = find_semantic_problems(plan)
    if problems:
        return False, "Fix these problems in the research plan:\n- " + "\n- ".join(problems)
    return True, output
