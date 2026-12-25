"""After retrieval: does each section the analyst suggested match the analyst's reason?

The Query Analyst recalls section numbers from memory and gives a reason for
each. India Code's title shows what the section is really about. This compares
the words of the two; no LLM. It only warns: the retrieved text is official
either way, and a different wording is not proof of a wrong section.

The title alone is not enough. RERA s.18 is titled "Return of amount and
compensation" but was suggested, correctly, for "possession of the project". So
if the title shares no word with the reason, the section's text is checked too.
"""

from typing import Literal

from src.guardrails.research_findings import lookup_key
from src.guardrails.research_plan import user_explicit_leads
from src.schemas.diagnostics import SectionCheck
from src.schemas.discovery import ProvisionCandidate
from src.schemas.research_plan import ProvisionLead, ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.provision_discovery import _section_base, _words

Consistency = Literal["consistent", "mismatch", "unknown"]


def reason_words_shared(lead: ProvisionLead, title: str | None, text: str | None) -> tuple[list[str], list[str], list[str]]:
    """(the analyst's reason words, those in the title, those in the text), with
    stopwords and the Act's own name left out."""
    act_words = set(_words(lead.act, set()))
    reason = list(dict.fromkeys(_words(lead.reason, act_words)))
    in_title = [w for w in reason if w in set(_words(title or "", act_words))]
    in_text = [w for w in reason if w in set(_words(text or "", act_words))]
    return reason, in_title, in_text


def suggestion_consistency(lead: ProvisionLead, candidate: ProvisionCandidate) -> Consistency:
    """Before retrieval: does India Code's title (and the search snippet) for a
    section the analyst suggested agree with the analyst's reason for it?

    consistent  a reason word is in the official title, or at least half the
                reason words are in the snippet
    mismatch    neither: the analyst may have recalled the wrong number (Phase 8:
                "penalties and interest for default" against "Establishment and
                incorporation of Real Estate Regulatory Authority")
    unknown     nothing usable to compare

    Words, not law: consistent means the two descriptions agree, not that the
    section answers the user's question. It only decides whether the analyst's
    suggestion may count as support for the discovered candidate.
    """
    reason, in_title, in_text = reason_words_shared(lead, candidate.section_title, candidate.snippet)
    if not reason or not (candidate.section_title or "").strip():
        return "unknown"
    if in_title or 2 * len(in_text) >= len(reason):
        return "consistent"
    return "mismatch"


TITLE_SHARE = 0.4  # chosen on the ten Phase 8 plans: enough for "Payment of gratuity", not for one word in six


def title_support(lead: ProvisionLead, title: str | None) -> str:
    """Does the official title alone support the analyst's reason? Stricter than
    suggestion_consistency, because one shared word proves little (Phase 8: Consumer
    Protection Act s. 20 and "power"): the reason must cover TITLE_SHARE of the title."""
    if title is None:
        return "no_such_section"
    reason, in_title, _ = reason_words_shared(lead, title, None)
    title_words = set(_words(title, set(_words(lead.act, set()))))
    if not reason or not title_words:
        return "weak"
    if len(in_title) >= TITLE_SHARE * len(title_words):
        return "verified"
    return "weak" if in_title else "mismatch"


def check_section(lead: ProvisionLead, result: StatuteRetrievalResult) -> SectionCheck:
    reason, in_title, in_text = reason_words_shared(lead, result.section_title, result.text)
    title = result.section_title
    if not reason or not title:
        outcome, shared, message = "not_checked", [], "No usable reason or title to compare."
    elif in_title:
        outcome, shared, message = "title_matches", in_title, "The title shares words with the analyst's reason."
    elif 2 * len(in_text) >= len(reason):
        outcome, shared = "text_matches", in_text
        message = "The title is worded differently, but the section's text covers the analyst's reason."
    else:
        outcome, shared = "possible_mismatch", in_text
        message = (f"WARNING: suggested for '{lead.reason}', but India Code titles this section '{title}'. "
                   "The analyst may have recalled the wrong section number.")
    return SectionCheck(act_name=lead.act, section=lead.section, analyst_reason=lead.reason, section_title=title,
                        outcome=outcome, shared_words=shared, message=message)


def check_suggested_sections(plan: ResearchPlan, run: RetrievalRun) -> list[SectionCheck]:
    """One check per retrieved section that the analyst (not the user) suggested."""
    results = {}
    for o in run.outcomes:
        if o.result is not None and o.result.retrieval_status == "retrieved":
            for act in (o.lookup.act_name, o.lookup.lead_act or o.lookup.act_name):
                results.setdefault(lookup_key(act, o.result.section_number), o.result)
    named = user_explicit_leads(plan)
    checks = []
    for i, lead in enumerate(plan.provision_leads):
        if lead.section and i not in named:
            result = results.get(lookup_key(lead.act, _section_base(lead.section)))
            if result is not None:
                checks.append(check_section(lead, result))
    return checks
