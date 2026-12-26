"""Deterministic statute retrieval for a research plan. Code only, no LLM.

The Legal Researcher used to choose which provisions to look up (with the
statute_retrieval tool in its own task), and could skip an explicit lead.
Retrieval is now planned and run here; the researcher only analyses the results.

build_retrieval_queue():
  1. Sections the user named (user_explicit_leads: code checks the query; the
     plan's own label is not enough), in plan order. Guaranteed priority.
  2. Candidates share what is left: sections found by India Code discovery
     (src/tasks/provision_discovery.py) and sections the Query Analyst suggested
     from memory. First one candidate per Act (Acts the user's query names
     first), so an earlier Act cannot use up the lookups; then the remaining
     candidates. Candidate order (candidate_priority):
       a. discovered candidates of Acts the user named, then of Acts the analyst
          added on its own; within an Act, one the analyst also suggested goes
          first ONLY if the analyst's reason agrees with India Code's title or
          snippet (section_check.suggestion_consistency);
       b. discovered candidates whose analyst reason contradicts the title
          (Phase 8: RERA s.20 "penalties" was really "Establishment of the
          Authority"): still eligible, after every plain discovered candidate;
       c. sections only the analyst suggested, by confidence: unverifiable until
          retrieved, so they fill what is left.
     When discovery has checked the suggestions against the official titles, a
     suggestion whose title agrees ranks just before plain discovered candidates
     (two sources agree, not one keyword search); one whose title does not goes last; one the Act does not have is not looked up.
     "One per Act first" applies to strong candidates before weak ones, so a stray
     hit in one Act (Phase 8: mortgage sales, for a question on a delayed flat)
     cannot push out a second good section of another. A number whose official title is
     about something else gets no such turn: it only fills what is left. Strong: a verified
     suggestion, or a discovered section matching at least half of the search terms
     and among India Code's first STRONG_RANK results, or one that was also
     suggested with an agreeing title.
     "Consistent" compares words, not law: it never establishes relevance, only
     whether the analyst's suggestion may count as support.
  Deduplicated by Act and section (and by India Code act_id where known), capped
  at MAX_RETRIEVALS; everything left out is recorded with its reason.

execute_retrieval():
  Runs the queue through the existing StatuteRetrievalTool, in order. A failed
  lookup is recorded and the next one still runs. Two lookups that turn out to be
  the same India Code section (e.g. an Act named two ways) are kept once.
"""

from collections.abc import Sequence
from functools import partial

from pydantic import ValidationError

from src.guardrails.research_findings import lookup_key
from src.guardrails.research_plan import act_key, user_explicit_leads, user_named_acts
from src.legislation.resolver import ResolvedAct, official_name
from src.legislation.schedules import schedule_evidence
from src.legislation.store import ActStore
from src.schemas.discovery import DiscoveredProvision, PlanDiscovery, ScheduleNotice
from src.schemas.research_plan import ProvisionLead, ResearchPlan
from src.schemas.retrieval import MAX_RETRIEVALS, LookupOutcome, QueuedLookup, RetrievalQueue, RetrievalRun, SkippedLookup
from src.schemas.statute import StatuteRetrievalInput, StatuteRetrievalResult
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

# Groq's free tier and Task 2's text budget allow about five sections per run.

_CONFIDENCE = {"high": 0, "medium": 1, "low": 2}

# Support levels of a candidate (lower is queued earlier within its group).
AGREED, VERIFIED, DISCOVERED, MISMATCHED, SUGGESTED_ONLY, WRONG_TITLE = 0, 1, 2, 3, 4, 5
_GROUP = {AGREED: 0, DISCOVERED: 0, VERIFIED: 0, MISMATCHED: 1, SUGGESTED_ONLY: 2, WRONG_TITLE: 3}
STRONG_RANK = 4
_SUPPORT_WORDS = {AGREED: "discovered and suggested (consistent)", DISCOVERED: "discovered",
                  MISMATCHED: "discovered, but the analyst's reason does not match its title (no combined boost)",
                  SUGGESTED_ONLY: "only suggested by the analyst",
                  VERIFIED: "suggested by the analyst, and the official title agrees",
                  WRONG_TITLE: "suggested by the analyst, but the official title is about something else"}


def candidate_priority(support: int, user_named_act: bool, confidence: str = "high") -> tuple:
    """Sort key: plain discovered candidates (user-named Acts first), then
    mismatched ones, then analyst-only suggestions by confidence. Ties keep
    discovery order."""
    return (_GROUP[support], not user_named_act, support, _CONFIDENCE[confidence])


def describe_priority(support: int, user_named_act: bool) -> str:
    return ("Act named by the user; " if user_named_act else "Act added by the analyst; ") + _SUPPORT_WORDS[support]


def _section_base(section: str) -> str | None:
    try:
        return StatuteRetrievalInput(act_name="x", section=section).section_base
    except ValidationError:
        return None


def build_retrieval_queue(
    plan: ResearchPlan, discovery: PlanDiscovery | None = None, max_lookups: int = MAX_RETRIEVALS
) -> RetrievalQueue:
    lookups: list[QueuedLookup] = []
    skipped: list[SkippedLookup] = []
    seen: dict[tuple[str, str], int] = {}  # (act key, section base) -> queue position
    seen_ids: dict[tuple[str, str], int] = {}  # (act_id, section base) -> queue position

    def add(act: str, section: str, origin: str, names: list[str], act_id: str | None = None, **extra) -> bool:
        """Queue the lookup, or record why not. True if this section is now queued."""
        base = _section_base(section)
        if base is None:
            skipped.append(SkippedLookup(act_name=act, section=section, origin=origin,
                                         reason=f"'{section}' is not a section number the tool accepts."))
            return False
        keys = [(lookup_key(name, None)[0], base) for name in names]
        earlier = next((seen[k] for k in keys if k in seen), None)
        if earlier is None and act_id:
            earlier = seen_ids.get((act_id, base))
        if earlier is not None:
            skipped.append(SkippedLookup(act_name=act, section=section, origin=origin,
                                         reason=f"duplicate of lookup {earlier}"))
            return False
        if len(lookups) >= max_lookups:
            skipped.append(SkippedLookup(act_name=act, section=section, origin=origin,
                                         reason=f"over the {max_lookups}-lookup limit"))
            return False
        position = len(lookups) + 1
        lookups.append(QueuedLookup(position=position, act_name=act, section=section, origin=origin,
                                    act_id=act_id, **extra))
        for k in keys:
            seen[k] = position
        if act_id:
            seen_ids[(act_id, base)] = position
        return True

    provisions = discovery.provisions if discovery else []
    # India Code's act_id for each Act name discovery has resolved.
    act_ids: dict[str, str] = {}
    for outcome in (discovery.leads if discovery else []):
        if outcome.result is not None and outcome.result.act_id:
            act_ids[lookup_key(outcome.lead_act, None)[0]] = outcome.result.act_id
    for d in provisions:
        for name in (d.lead_act, d.candidate.act_name):
            act_ids[lookup_key(name, None)[0]] = d.candidate.act_id

    def act_of(name: str) -> str:
        key = lookup_key(name, None)[0]
        return act_ids.get(key, key)

    from src.tasks.section_check import suggestion_consistency  # here: section_check imports discovery, which imports MAX_RETRIEVALS

    user_acts = user_named_acts(plan)

    def named_by_user(*names: str) -> bool:
        return any(act_key(n) in user_acts for n in names)

    def add_lead(lead: ProvisionLead, origin: str, support: int | None = None) -> bool:
        user_act = named_by_user(lead.act)
        extra = {} if support is None else {"priority": describe_priority(support, user_act)}
        return add(lead.act, lead.section, origin, [lead.act], act_id=act_ids.get(lookup_key(lead.act, None)[0]),
                   analyst_suggested=origin == "analyst_suggestion", user_named_act=user_act, **extra)

    def add_discovered(d: DiscoveredProvision, support: int, check: str | None) -> bool:
        c = d.candidate
        user_act = named_by_user(d.lead_act, c.act_name)
        return add(c.act_name, c.section_number, "india_code_discovery", [c.act_name, d.lead_act], act_id=c.act_id,
                   lead_act=d.lead_act, discovery_rank=c.rank, analyst_suggested=check is not None,
                   suggestion_check=check, user_named_act=user_act, priority=describe_priority(support, user_act))

    def _section_of(d: DiscoveredProvision) -> tuple[str, str]:
        return d.candidate.act_id, _section_base(d.candidate.section_number)

    named = user_explicit_leads(plan)
    for i in sorted(named):
        add_lead(plan.provision_leads[i], "user_explicit")

    suggested = sorted((l for i, l in enumerate(plan.provision_leads) if l.section and i not in named),
                       key=lambda l: _CONFIDENCE[l.confidence])
    suggested_by_section = {}
    for l in suggested:
        suggested_by_section.setdefault((act_of(l.act), _section_base(l.section)), l)

    checked = {(lookup_key(t.act_name, None)[0], _section_base(t.section)): t
               for t in (discovery.suggested_titles if discovery else [])}
    unlisted = {lookup_key(o.lead_act, None)[0] for o in (discovery.leads if discovery else [])
                if o.result is not None and o.result.discovery_status == "act_not_found"}
    terms = {lookup_key(o.lead_act, None)[0]: o.terms for o in (discovery.leads if discovery else [])}

    def is_strong(d: DiscoveredProvision) -> bool:
        wanted = terms.get(lookup_key(d.lead_act, None)[0]) or []
        return bool(wanted) and d.candidate.rank <= STRONG_RANK and 2 * len(d.candidate.matched_terms) >= len(wanted)

    def is_verified(d: DiscoveredProvision) -> bool:
        title = checked.get((lookup_key(d.lead_act, None)[0], _section_base(d.candidate.section_number)))
        return title is not None and title.outcome == "verified"

    # (priority key, Act, how to queue it, strong); sorted stably, so ties keep discovery order
    candidates = []
    for d in provisions:
        lead = suggested_by_section.get(_section_of(d))
        check = suggestion_consistency(lead, d.candidate) if lead is not None else None
        support = DISCOVERED if check is None else MISMATCHED if check == "mismatch" else AGREED
        user_act = named_by_user(d.lead_act, d.candidate.act_name)
        candidates.append((candidate_priority(support, user_act), d.candidate.act_id, partial(add_discovered, d, support, check),
                           support != MISMATCHED and (is_strong(d) or is_verified(d))))
    for l in suggested:
        key = lookup_key(l.act, None)[0]
        if key in unlisted:
            skipped.append(SkippedLookup(act_name=l.act, section=l.section, origin="analyst_suggestion",
                                         reason=f"No central Act on India Code was matched to this name. {NOT_MATCHED_MEANS}"))
            continue
        title = checked.get((key, _section_base(l.section)))
        outcome = title.outcome if title else None
        if outcome == "no_such_section":
            skipped.append(SkippedLookup(act_name=l.act, section=l.section, origin="analyst_suggestion",
                                         reason="India Code has no such section in this Act"))
            continue
        support = {"verified": VERIFIED, "mismatch": WRONG_TITLE}.get(outcome, SUGGESTED_ONLY)
        candidates.append((candidate_priority(support, named_by_user(l.act), l.confidence), act_of(l.act),
                           partial(add_lead, l, "analyst_suggestion", support), support == VERIFIED))
    candidates.sort(key=lambda c: c[0])

    acts = [act_of(o.lead_act) for o in (discovery.leads if discovery else [])]
    acts += [d.candidate.act_id for d in provisions] + [act_of(l.act) for l in suggested]
    served: set[str] = set()
    for tier in ([c for c in candidates if c[3]], [c for c in candidates if not c[3]]):  # strong ones first
        first_candidate = {}
        for key, act, _, _ in tier:
            first_candidate.setdefault(act, key)
        # one lookup per Act not served yet, Acts ordered by their best candidate (user-named Acts first)
        for act in sorted(dict.fromkeys(acts), key=lambda a: first_candidate.get(a, (9,))):
            for candidate in [c for c in tier if c[1] == act and act not in served and c[0][0] != _GROUP[WRONG_TITLE]]:
                if len(lookups) >= max_lookups:
                    break
                tier.remove(candidate)
                if candidate[2]():  # a duplicate does not use up the Act's turn
                    served.add(act)
                    break
        for _, _, queue_it, _ in tier:  # then the rest of this tier
            queue_it()
    return RetrievalQueue(lookups=lookups, skipped=skipped, max_lookups=max_lookups)


def execute_retrieval(queue: RetrievalQueue, tool: StatuteRetrievalTool) -> RetrievalRun:
    """Run every queued lookup through the tool, in order."""
    tool.max_usage_count = queue.max_lookups or 1  # backstop: the queue is already capped
    tool.start_run()  # a reused tool must not carry results or lookups between runs
    outcomes: list[LookupOutcome] = []
    retrieved: dict[tuple[str, str], int] = {}  # (act_id, section_number) -> position
    for lookup in queue.lookups:
        try:
            result = tool.run(act_name=lookup.act_name, section=lookup.section)
        except Exception as error:  # the tool returns statuses; this is a safety net
            outcomes.append(LookupOutcome(lookup=lookup, result=None, error=f"{type(error).__name__}: {error}"[:300]))
            continue
        if not isinstance(result, StatuteRetrievalResult):  # e.g. CrewAI's usage-limit message
            outcomes.append(LookupOutcome(lookup=lookup, result=None, error=str(result)[:300]))
            continue
        duplicate_of = None
        if result.retrieval_status == "retrieved" and result.act_id and result.section_number:
            key = (result.act_id, result.section_number.upper())
            duplicate_of = retrieved.get(key)
            retrieved.setdefault(key, lookup.position)
        outcomes.append(LookupOutcome(lookup=lookup, result=result, duplicate_of=duplicate_of))
    return RetrievalRun(queue=queue, outcomes=outcomes)


def retrieve_for_plan(
    plan: ResearchPlan, tool: StatuteRetrievalTool, discovery: PlanDiscovery | None = None,
    max_lookups: int = MAX_RETRIEVALS, store: ActStore | None = None,
    resolved: Sequence[ResolvedAct] = (),
) -> RetrievalRun:
    """Build the queue and run it. With `store`, the Schedules of the Acts retrieved, and
    of the plan's Acts (`resolved`), are read too; their entries do not use up lookups."""
    run = execute_retrieval(build_retrieval_queue(plan, discovery, max_lookups), tool)
    if store is not None:
        acts = {r.act.act_id: (official_name(r), r.act.title) for r in resolved if r.act is not None}
        for o in run.outcomes:
            if (r := o.result) is not None and r.retrieval_status == "retrieved" and r.act_id:
                acts.setdefault(r.act_id, (r.requested_act, r.act_name or r.requested_act))
        entries, run.schedules = schedule_evidence(plan, acts, store, first_position=len(run.outcomes) + 1)
        run.outcomes += entries
    return run


# A failed name lookup says something about our search, never about the law.
NOT_MATCHED_MEANS = "This does not show that the Act does not exist or is not in force."


def retrieval_limitations(discovery: PlanDiscovery | None, retrieval: RetrievalRun) -> list[str]:
    """What the report must say about the Acts themselves."""
    notes = []
    found: dict[str, list] = {}
    picker = retrieval.picker
    for r in (discovery.replacements if discovery else picker.replacements if picker else []):
        found.setdefault(r.old_act, []).append(r)
    for old, new in found.items():
        repealed_by = " and ".join(f"{r.new_act}, s. {r.repeal_section} ({r.source_url})" for r in new)
        notes.append(f"{old} was not matched to a central Act on India Code. It is named as repealed by {repealed_by}. "
                     + ("The newer Act was searched instead. " if len(new) == 1 else "No choice was made between them. ")
                     + "The old Act may still govern events before the change; that was not checked.")
    names = [o.lead_act for o in (discovery.leads if discovery else [])
             if o.result is not None and o.result.discovery_status == "act_not_found"]
    names += [o.lookup.act_name for o in retrieval.outcomes
              if o.result is not None and o.result.retrieval_status == "act_not_found"]
    replaced = {lookup_key(old, None)[0] for old in found}
    unmatched = {key: name for name in reversed(names) if (key := lookup_key(name, None)[0]) not in replaced}
    for name in reversed(unmatched.values()):
        notes.append(f"{name} was not read: no central Act on India Code was matched to this name. {NOT_MATCHED_MEANS}")
    if picker is not None:
        notes += [f"{name} was not read: {why}" for name, why in picker.unread_acts.items() if name not in found]
        notes += [f"{title.strip().rstrip('.')} has {total} sections. Only the {picker.offered[title]} that seem closest to the "
                  "question were considered. Another one may matter." for title, total in picker.shortened.items()]
        read = {o.result.act_name for o in retrieval.outcomes if o.result is not None}
        if unused := [title.strip().rstrip(".") for title in picker.offered if title not in read]:
            notes.append(f"No section was chosen from the list of sections of: {'; '.join(unused)}.")
    not_read: dict[str, list[ScheduleNotice]] = {}
    for s in retrieval.schedules:
        if s.outcome == "not_read":
            not_read.setdefault(s.act_id, []).append(s)
        else:
            notes.append(_schedule_note(s))
    for group in not_read.values():  # one note per Act: the Code of Civil Procedure has five
        links = "; ".join(f"{s.title.strip()} ({s.source_url})" for s in group)
        notes.append(f"{group[0].act_name.strip().rstrip('.')}: not read, because the layout could not be split "
                     f"safely into entries. It may matter: {links}")
    return notes + list(discovery.index_errors if discovery else [])


def _schedule_note(s: ScheduleNotice) -> str:
    name = f"{s.act_name.strip().rstrip('.')}: {s.title.strip()}"
    if s.outcome == "unavailable":
        return f"Whether {s.act_name.strip().rstrip('.')} has a Schedule that matters could not be checked: {s.note}"
    if s.outcome == "none_matched":
        why = "None was chosen as relevant" if s.chosen_by == "model" else "None shares enough words with the question"
        return f"{name} has {s.entries} {s.entry_word}s. {why}, so none was shown. It may still matter: {s.source_url}"
    return (f"{name} has {s.entries} {s.entry_word}s. Only {s.entry_word}{'s' * (len(s.shown) > 1)} {', '.join(map(str, sorted(s.shown)))} "
            f"{'was' if len(s.shown) == 1 else 'were'} shown, {'chosen by the model' if s.chosen_by == 'model' else 'picked by shared words'}. Another may fit the facts better: {s.source_url}")
