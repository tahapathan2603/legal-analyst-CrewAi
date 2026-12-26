"""An Act's name as someone wrote it -> its record on India Code. Code only, no guessing.

  matched           one Act has this name
  replaced          no Act has it, and another Act's repeal section lists it as repealed
  ambiguous         several Acts have it (no year was given)
  name_not_matched  none of these. This says something about our search, never about the
                    law: the Act may exist, be a state Act, or be spelt differently.

A name that is only close to a title is never matched. The closest titles are offered as
hints for a person to read.
"""

import re
from collections.abc import Callable
from difflib import get_close_matches
from typing import Literal

from pydantic import BaseModel, Field

from src.guardrails.research_findings import lookup_key
from src.legislation.registry import ActRecord, Registry
from src.schemas.discovery import ActReplacement
from src.schemas.research_plan import ResearchPlan
from src.tools.india_code import _normalise_act, _without_year

# "(India)", "(36 of 1963)" or "(RERA)" after the end of the name proper
_NOTE_AFTER_NAME = re.compile(r"(?P<name>.*\b(?:Act|Code|Sanhita|Adhiniyam)\b(?:,?\s*(?:of\s+)?\d{4})?)(?:\s*\([^()]*\)|,?\s*India\b)+\s*\.?\s*$",
                              re.IGNORECASE)


class ResolvedAct(BaseModel):
    requested: str
    status: Literal["matched", "replaced", "ambiguous", "name_not_matched"]
    act: ActRecord | None = None
    replaced_by: list[ActReplacement] = Field(default_factory=list, description="More than one: none is chosen.")
    candidates: list[str] = Field(default_factory=list, description="Titles that fit equally, or the closest ones. Hints only.")
    note: str = ""


def _clean(name: str) -> str:
    return re.sub(r"\bof (?=\d{4}$)", "", _normalise_act(name.replace("&", " and ")))


def _spellings(name: str) -> list[str]:
    """The name as given, then without what follows the name proper."""
    without = _NOTE_AFTER_NAME.match(name.strip())
    return [_clean(name), *([_clean(without.group("name"))] if without else [])]


def resolve_act(name: str, registry: Registry,
                replacements: Callable[[str], list[ActReplacement]] | None = None) -> ResolvedAct:
    """`replacements` asks India Code which Act repealed this one (IndiaCodeIndex.replacements)."""
    titles = {_clean(a.title): a for a in registry.acts}
    for wanted in _spellings(name):
        if act := titles.get(wanted):
            return ResolvedAct(requested=name, status="matched", act=act)
        if wanted and _without_year(wanted) == wanted:  # no year was given
            same = [a for title, a in titles.items() if _without_year(title) == wanted]
            if len(same) == 1:
                return ResolvedAct(requested=name, status="matched", act=same[0],
                                   note="No year was given; one central Act has this name.")
            if same:
                return ResolvedAct(requested=name, status="ambiguous", candidates=[a.title for a in same],
                                   note="Several central Acts have this name. Give the year.")
    plain = _spellings(name)[-1]
    for amending in registry.amending:
        if _clean(amending.title) == plain:
            return ResolvedAct(requested=name, status="name_not_matched", note=(
                f"India Code lists this only as an amendment to {amending.amends}. Its own sections are not there."))
    if replacements is not None and (found := replacements(name)):
        return ResolvedAct(requested=name, status="replaced", replaced_by=found)
    close = get_close_matches(plain, titles, n=3, cutoff=0.85)
    return ResolvedAct(requested=name, status="name_not_matched", candidates=[titles[c].title for c in close], note=(
        f"No central Act in India Code's list of {registry.built_at:%d %B %Y} was matched to this name."))


def official_name(resolved: ResolvedAct) -> str:
    """The name the plan uses after resolve_plan_acts: the one written, if it differs from
    the official title only in case, punctuation or "The"."""
    if resolved.act is None or lookup_key(resolved.act.title, None) == lookup_key(resolved.requested, None):
        return resolved.requested
    return re.sub(r"^The\s+", "", resolved.act.title).rstrip(". ")


def resolve_plan_acts(plan: ResearchPlan, registry: Registry) -> tuple[ResearchPlan, list[ResolvedAct]]:
    """Each Act of the plan, resolved once. A matched name that differs from the official
    title ("Limitation Act, 1963 (India)") is replaced by it, so every later step searches
    for the same Act. Other names stay as they are."""
    resolved = {name: resolve_act(name, registry) for name in dict.fromkeys(l.act for l in plan.provision_leads)}
    leads = [l.model_copy(update={"act": official_name(resolved[l.act])}) for l in plan.provision_leads]
    return plan.model_copy(update={"provision_leads": leads}), list(resolved.values())
