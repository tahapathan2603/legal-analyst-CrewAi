"""Discovery for a research plan: find sections of the Acts it names. Code only, no LLM.

A lead without a section cannot be looked up, and a section number the Query
Analyst recalled from memory may be wrong (Phase 8: RERA "s.21, compensation"
is really "Composition of Authority"). So discovery runs for every Act with a
lead the user did not pin to a section, also when the analyst suggested one. This step asks India Code instead (src/tools/india_code_discovery.py)
and offers the sections it finds, with their provenance, to the retrieval queue.

Rules:
  * Search terms come from the plan by code (search_terms_for), never from the
    user's raw query text, and are validated by DiscoveryRequest. Each Act's
    terms come only from the parts of the plan about that Act (_act_scopes).
  * Sections the user named keep priority: they use the lookup budget first
    (MAX_RETRIEVALS per run). Analyst suggestions do not. The retrieval queue shares what is left between the
    Acts, one section each first, and records what did not fit. Discovery stops
    searching once every remaining lookup already has an earlier Act waiting for it.
  * A conservative relevance filter (assess_candidate) holds back weak
    candidates, so they do not spend lookups and Task 2's text budget. Every
    decision is recorded with its reason.
  * Provisions are deduplicated by Act and section: against user-named sections and
    across discoveries (by India Code act_id).
  * With an IndiaCodeIndex, two more things are asked (code, no LLM): the official
    titles of the sections the analyst suggested, so that a misremembered number
    does not use up a lookup; and, for an Act India Code does not list, which Act
    says it repealed it. If exactly one does, that Act is searched too, always
    labelled as a replacement. If several do, they are reported and none is chosen.
  * Discovery never stops the research: failures are recorded per lead and the
    researcher carries on with whatever is available.
"""

import math
import re
from collections.abc import Callable
from typing import NamedTuple

from src.tasks.retrieval_queue import MAX_RETRIEVALS
from src.guardrails.research_findings import lookup_key
from src.guardrails.research_plan import act_key, names_act, user_explicit_leads, user_named_acts
from src.schemas.discovery import (
    MAX_TERMS,
    CandidateDecision,
    DiscoveredProvision,
    DiscoveryRequest,
    DiscoveryResult,
    LeadDiscovery,
    PlanDiscovery,
    ProvisionCandidate,
    SuggestedTitle,
)
from src.schemas.research_plan import ProvisionLead, ResearchPlan
from src.schemas.statute import StatuteRetrievalInput
from src.tools.india_code_discovery import discover_sections
from src.tools.india_code_index import IndexUnavailable, IndiaCodeIndex

Discover = Callable[[DiscoveryRequest], DiscoveryResult]

CANDIDATES_PER_LEAD = 2

# Words that say nothing about which section is relevant.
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


_names_act = names_act  # the plan guardrail's check, used here for Act scopes


class _ActScope(NamedTuple):
    questions: list  # the research questions about this Act
    texts: list[str]  # everything its search terms may be taken from


def _act_scopes(plan: ResearchPlan) -> dict[str, _ActScope]:
    """Which parts of the plan belong to which Act, so one Act's search never uses
    another legal issue's vocabulary. Keyed by lookup_key(act).

      * An Act's own lead reasons always belong to it.
      * A question or key concept that names Acts belongs to exactly those Acts.
      * One that names none belongs to the single Act whose own words it shares
        most. If no Act or several Acts fit equally, it is left out: a missing
        term only narrows a search, a foreign one points it at the wrong sections.

    Questions are assigned first; key concepts are then compared with the Act's
    reasons and its questions.
    """
    acts: dict[str, list[ProvisionLead]] = {}
    for lead in plan.provision_leads:
        acts.setdefault(lookup_key(lead.act, None)[0], []).append(lead)
    texts = {key: [l.reason for l in leads] for key, leads in acts.items()}

    def owners(text: str) -> list[str]:
        named = [key for key, leads in acts.items() if _names_act(text, leads[0].act)]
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


def related_questions(plan: ResearchPlan, lead: ProvisionLead) -> list:
    """The research questions about the lead's Act (_act_scopes)."""
    return _act_scopes(plan)[lookup_key(lead.act, None)[0]].questions


def search_terms_for(plan: ResearchPlan, lead: ProvisionLead, max_terms: int = MAX_TERMS) -> list[str]:
    """Deterministic search terms for one Act.

    Words are taken only from texts about that Act: its leads' reasons, its
    questions and its key concepts (_act_scopes). Stopwords, acronyms, numbers
    and the Act's own name are dropped. Terms are ordered by how many of those
    texts use them, then by first appearance, and capped at max_terms.
    """
    act_words = {_stem(w) for w in _words(lead.act, set())}
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for text in _act_scopes(plan)[lookup_key(lead.act, None)[0]].texts:
        for word in dict.fromkeys(_words(text, act_words)):  # once per text
            counts[word] = counts.get(word, 0) + 1
            first_seen.setdefault(word, len(first_seen))
    ranked = sorted(counts, key=lambda w: (-counts[w], first_seen[w]))
    return ranked[:max_terms]


def assess_candidate(candidate: ProvisionCandidate, terms: list[str]) -> CandidateDecision:
    """Keep a candidate if ANY of these holds; hold it back only if none does.

      * a search term is in its section title (titles state a section's subject);
      * it matches at least half of the search terms in its title or text; the
        bar scales with the number of terms instead of being a fixed count;
      * it is India Code's own top result and matches at least one term locally
        (India Code also stems words, so local matching can undercount).

    Conservative on purpose: a held-back candidate is only not looked up. It
    stays in the discovery record, with this reason, for review.
    """
    k, n = len(candidate.matched_terms), max(1, len(terms))
    half = math.ceil(n / 2)
    facts = f"matched {k} of {n} terms, India Code rank {candidate.rank}"
    if candidate.title_match:
        reason, keep = f"a search term is in the title; {facts}", True
    elif k >= half:
        reason, keep = f"{facts} (at least half)", True
    elif candidate.rank == 1 and k >= 1:
        reason, keep = f"India Code's top result; {facts}", True
    else:
        reason, keep = f"weak match: {facts}, below half ({half}) and no term in the title", False
    return CandidateDecision(section_number=candidate.section_number, rank=candidate.rank,
                             retained=keep, reason=reason)


def _lead_priority(lead: ProvisionLead, user_acts: set[str] = frozenset()) -> tuple:
    """Acts the user's query names come first (checked by code), then the
    analyst's own label, then its confidence."""
    return (act_key(lead.act) not in user_acts, lead.origin != "mentioned_by_user",
            {"high": 0, "medium": 1, "low": 2}[lead.confidence])


def _leads_by_act(plan: ResearchPlan) -> list[tuple[ProvisionLead, bool]]:
    """One discovery per Act: (the lead to search from, whether the analyst also
    suggested sections). Acts whose every lead is a user-named section are left
    out. An Act-only lead is preferred: its reason describes the Act's relevance."""
    named = user_explicit_leads(plan)
    user_acts = user_named_acts(plan)
    acts: dict[str, list[ProvisionLead]] = {}
    for lead in sorted((l for i, l in enumerate(plan.provision_leads) if i not in named),
                       key=lambda l: _lead_priority(l, user_acts)):
        acts.setdefault(lookup_key(lead.act, None)[0], []).append(lead)
    return [(next((l for l in leads if not l.section), leads[0]), any(l.section for l in leads))
            for leads in acts.values()]


def _section_base(section: str) -> str:
    try:
        return StatuteRetrievalInput(act_name="x", section=section).section_base
    except ValueError:
        return section.strip().upper()


def discover_for_plan(
    plan: ResearchPlan, discover: Discover | None = None, max_lookups: int = MAX_RETRIEVALS,
    index: IndiaCodeIndex | None = None,
) -> PlanDiscovery:
    """Run discovery for every Act, not pinned to user-named sections, that could still get a lookup.
    Without `index`, suggested sections are not checked and repealed Acts are not followed."""
    discover = discover or discover_sections
    explicit = {lookup_key(plan.provision_leads[i].act, _section_base(plan.provision_leads[i].section))
                for i in user_explicit_leads(plan)}
    budget = max(0, max_lookups - len(explicit))
    taken: set = set(explicit)  # (act key, section) already going to retrieval
    taken_ids: set[tuple[str, str]] = set()  # (act_id, section) from discoveries

    acts_ahead: set[str] = set()  # earlier Acts that already have a candidate
    leads: list[LeadDiscovery] = []
    provisions: list[DiscoveredProvision] = []

    def search(act: str, terms: list[str], question_ids: list[str], replaces: str | None = None) -> DiscoveryResult | None:
        """One discovery for one Act; records the outcome and keeps the relevant candidates."""
        request = {"act_name": act, "terms": terms, "question_ids": question_ids, "max_candidates": CANDIDATES_PER_LEAD}
        try:
            validated = DiscoveryRequest.model_validate(request)
        except ValueError:
            validated = None
        if validated is None:
            result = discover_sections(request)  # invalid_input result; nothing is sent
        else:
            try:
                result = discover(validated)
            except Exception as error:  # discover_sections returns statuses; this is a safety net
                leads.append(LeadDiscovery(lead_act=act, terms=terms, result=None,
                                           skipped_reason=f"Discovery failed unexpectedly: {error}"))
                return None

        selected, decisions = [], []
        for candidate in result.candidates:
            decision = assess_candidate(candidate, terms)
            key = lookup_key(candidate.act_name, candidate.section_number)
            requested_key = lookup_key(act, candidate.section_number)
            id_key = (candidate.act_id, candidate.section_number.upper())
            if decision.retained and (key in taken or requested_key in taken or id_key in taken_ids):
                decision = decision.model_copy(update={
                    "retained": False,
                    "reason": "duplicate: already named by the user or an earlier discovery",
                })
            decisions.append(decision)
            if not decision.retained:
                continue
            taken.update({key, requested_key})
            taken_ids.add(id_key)
            provisions.append(DiscoveredProvision(lead_act=act, question_ids=question_ids, candidate=candidate,
                                                  replaces=replaces))
            selected.append(candidate.section_number)
            acts_ahead.add(lookup_key(act, None)[0])
        leads.append(LeadDiscovery(lead_act=act, terms=terms, result=result, selected_sections=selected, decisions=decisions))
        return result

    replacements, index_errors = [], []
    plan_acts = {lookup_key(l.act, None)[0] for l in plan.provision_leads}
    for lead, has_suggestions in _leads_by_act(plan):
        terms = search_terms_for(plan, lead)
        # Each Act with candidates gets one lookup before any gets a second.
        if len(acts_ahead) >= budget:
            leads.append(LeadDiscovery(
                lead_act=lead.act, terms=terms, result=None,
                skipped_reason=f"The {max_lookups}-lookup budget is already used by sections the user named "
                               "or one section for each earlier Act.",
            ))
            continue
        if not terms:
            if has_suggestions:
                acts_ahead.add(lookup_key(lead.act, None)[0])
            leads.append(LeadDiscovery(
                lead_act=lead.act, terms=[], result=None,
                skipped_reason="The plan gives no usable search terms for this Act.",
            ))
            continue
        question_ids = [q.question_id for q in related_questions(plan, lead)]
        result = search(lead.act, terms, question_ids)
        if result is not None and result.discovery_status == "act_not_found":
            if index is None:
                continue
            try:
                found = index.replacements(lead.act)
            except IndexUnavailable as error:
                index_errors.append(f"Whether {lead.act} was replaced could not be checked: {error}")
                continue
            replacements += found
            if len(found) == 1 and lookup_key(found[0].new_act, None)[0] not in plan_acts:
                search(found[0].new_act, terms, question_ids, replaces=lead.act)
        elif has_suggestions:
            acts_ahead.add(lookup_key(lead.act, None)[0])  # its suggested sections can be looked up

    titles = []
    if index is not None:
        titles, errors = _check_suggested_titles(plan, leads, index)
        index_errors += errors
    return PlanDiscovery(leads=leads, provisions=provisions, explicit_lookups=len(explicit), lookup_budget=max_lookups,
                         suggested_titles=titles, replacements=replacements, index_errors=index_errors)


def _check_suggested_titles(plan: ResearchPlan, leads: list[LeadDiscovery],
                            index: IndiaCodeIndex) -> tuple[list[SuggestedTitle], list[str]]:
    """Every section the analyst suggested against its official title: one request per Act."""
    from src.tasks.section_check import title_support  # here: section_check imports this module

    act_ids = {lookup_key(l.lead_act, None)[0]: l.result.act_id for l in leads if l.result is not None and l.result.act_id}
    named = user_explicit_leads(plan)
    by_act: dict[str, list[ProvisionLead]] = {}
    for i, lead in enumerate(plan.provision_leads):
        key = lookup_key(lead.act, None)[0]
        if lead.section and i not in named and key in act_ids:
            by_act.setdefault(key, []).append(lead)
    checked, errors = [], []
    for key, suggested in by_act.items():
        try:
            titles = index.section_titles(act_ids[key], [_section_base(l.section) for l in suggested])
        except IndexUnavailable as error:
            errors.append(f"The suggested sections of {suggested[0].act} could not be checked: {error}")
            continue
        for lead in suggested:
            title = titles.get(_section_base(lead.section))
            checked.append(SuggestedTitle(act_name=lead.act, section=lead.section, title=title,
                                          outcome=title_support(lead, title)))
    return checked, errors


# --- Terms for evidence selection (src/tasks/evidence_selection.py) ---------------

EVIDENCE_TERMS = 12  # more than a search query needs: matching is local and free


def plan_lead_for_act(plan: ResearchPlan, act_name: str) -> ProvisionLead | None:
    """The plan lead for an Act, under the plan's or India Code's name for it."""
    key = lookup_key(act_name, None)[0]
    return next((l for l in plan.provision_leads if lookup_key(l.act, None)[0] == key), None)


def act_terms(plan: ResearchPlan, act_name: str, max_terms: int = EVIDENCE_TERMS) -> list[str]:
    """The Act's own search terms (search_terms_for), for matching parts of a
    retrieved section against the plan; [] if the plan does not name the Act."""
    lead = plan_lead_for_act(plan, act_name)
    return search_terms_for(plan, lead, max_terms) if lead is not None else []


def act_question_words(plan: ResearchPlan, act_name: str) -> dict[str, list[str]]:
    """question_id -> the (stemmed) words of each research question about the Act."""
    lead = plan_lead_for_act(plan, act_name)
    if lead is None:
        return {}
    act_words = {_stem(w) for w in _words(lead.act, set())}
    return {q.question_id: list(dict.fromkeys(_words(q.question, act_words))) for q in related_questions(plan, lead)}
