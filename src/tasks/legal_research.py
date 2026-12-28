"""Legal research: code retrieves the statutes, the Legal Researcher analyses them.

Retrieval (code, src/tasks/retrieval_queue.py): the model does not choose what is
    looked up and cannot skip an eligible provision.
Findings (Task 2, the researcher): one request, no tools. The prompt shows the
    retrieved text as numbered passages ([E1], [E2], ...). The model returns
    statements and passage ids (ResearcherAnswer); it copies nothing.
Report (code, src/guardrails/findings_review.py): inserts the verbatim passages and
    the retrieval records, checks every finding on its own, and withholds only the
    ones that fail.

Tokens. Groq's free tier admits 8,000 tokens per minute and counts the prompt plus
an estimate of the answer (measured in Phase 8: the length of one of our recent
answers, 2,100-4,960 tokens). So the prompt is kept under PROMPT_TOKEN_LIMIT,
leaving ANSWER_TOKEN_RESERVE. Space comes from what the model does not need
(URLs, footnotes, provenance, records of failed lookups: all still in the report),
not from statutory text.

Retries. At most MAX_ANSWERS answers: a second one is asked for only if the first
cannot be read, leaves out a question, or lost every finding of a question. It gets
the same material plus a short list of what was refused, never the refused answer,
and the better of the two is reported. Failed requests are a separate matter
(src/config/llm_errors.py); no failure ever shortens the evidence.
"""

import json
import math
from collections.abc import Sequence
from functools import cache
from typing import NamedTuple

from crewai import Agent, Task

from src.config.llm_errors import LLMCallBudget, LLMStopped, redact
from src.guardrails.findings_review import Review, report_outcome, review_answer
from src.guardrails.research_findings import (
    MIN_EXCERPT_CHARS,
    LookupKey,
    Passage,
    RecordedLookup,
    attach_provenance,
    eligible_leads,
    find_evidence_problems,
    lookup_key,
    make_findings_guardrail,
    plan_section_leads,
    provenance_lookup,
)
from src.schemas.diagnostics import EvidenceRef, FindingsAttempt
from src.schemas.discovery import PlanDiscovery
from src.schemas.research_findings import ProvisionReport, ResearcherAnswer, ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.evidence_selection import (  # noqa: F401  (allocate_text_budget, cut_text re-exported)
    SelectedEvidence,
    allocate_text_budget,
    cut_text,
    prepare_evidence,
)
from src.tasks.provision_discovery import _words, act_question_words, act_terms
from src.tasks.retrieval_queue import retrieval_limitations, retrieve_for_plan
from src.tasks.statute_structure import compact_labels
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# Characters of statutory text shown to Task 2, shared by all retrieved sections.
# Which parts are shown is decided in src/tasks/evidence_selection.py.
# 11,000 for up to 10 sections: with 9,000 for 8, less of the needed sections was shown. The largest
# request saved so far would become about 4,200 tokens; with Groq's varying extra (up to 3,317) that
# stays under its 8,000 a minute (evaluation_runs/phase10_picker/REPORT.md).
TEXT_BUDGET_CHARS = 11000

# Measured on 13 Groq requests of Phase 8: 4.22-4.49 characters per prompt token.
CHARS_PER_TOKEN = 3.8
REQUEST_TOKEN_LIMIT = 8000  # Groq free tier, per minute
ANSWER_TOKEN_RESERVE = 3500  # hidden reasoning included
PROMPT_TOKEN_LIMIT = REQUEST_TOKEN_LIMIT - ANSWER_TOKEN_RESERVE
MIN_TEXT_BUDGET = 3000
PROMPT_OVERHEAD_CHARS = 250  # CrewAI's own wrapper text around the task (measured ~220)
MAX_ANSWERS = 2  # the first, and one corrected retry
FEEDBACK_ITEM_CHARS = 320
FEEDBACK_LIMIT_CHARS = 1500


def research_inputs_from_plan(plan: ResearchPlan) -> dict[str, str]:
    questions = "\n".join(
        f"- {q.question_id} [{q.priority}]: {q.question}"
        for q in sorted(plan.research_questions, key=lambda q: _PRIORITY_ORDER[q.priority])
    )
    return {"original_query": plan.original_query, "research_questions": questions}


# --- The evidence, numbered: what the prompt shows and the review checks against --------

class ShownResult(NamedTuple):
    result: StatuteRetrievalResult
    text: str  # the statutory text Task 2 is shown; "" if nothing was retrieved
    complete: bool
    evidence: SelectedEvidence | None = None  # which parts, and which not (None: nothing retrieved)


def shown_results(
    plan: ResearchPlan, results: list[StatuteRetrievalResult], text_budget: int, discovery: PlanDiscovery | None
) -> dict[LookupKey, ShownResult]:
    """What Task 2 is shown of each eligible lookup, within the text budget. Used
    for the prompt AND the guardrail's evidence, so the two cannot differ.

    The parts of each section are chosen by src/tasks/evidence_selection.py from
    the Act's own plan terms (the words that found the section), never from the
    model, and everything not shown is named."""
    allowed = eligible_leads(plan, discovery.provisions if discovery else [])
    used: dict[LookupKey, StatuteRetrievalResult] = {}
    for r in results:
        key = lookup_key(r.requested_act, r.requested_section)
        if key in allowed or r.selected_by:
            used.setdefault(key, r)  # first result per lookup
    retrieved = [key for key, r in used.items() if r.retrieval_status == "retrieved" and r.text]
    # A section of a replacement Act is read with the terms of the Act the plan named.
    named = {lookup_key(name, None)[0]: d.replaces for d in (discovery.provisions if discovery else []) if d.replaces
             for name in (d.lead_act, d.candidate.act_name)}

    def plan_act(key: LookupKey) -> str:
        return used[key].plan_act or named.get(key[0], used[key].requested_act)

    def scope(key: LookupKey) -> tuple[list[str], dict[str, list[str]]]:
        """The words that decide which parts matter: of the questions the section was
        picked for, or else of the Act's part of the plan."""
        if wanted := used[key].for_questions:
            by_question = {q.question_id: list(dict.fromkeys(_words(q.question, set())))
                           for q in plan.research_questions if q.question_id in wanted}
            return list(dict.fromkeys(w for words in by_question.values() for w in words)), by_question
        return act_terms(plan, plan_act(key)), act_question_words(plan, plan_act(key))

    selected = prepare_evidence(
        [(used[key].text, *scope(key)) for key in retrieved],
        text_budget,
    )
    chosen = dict(zip(retrieved, selected))
    return {
        key: (ShownResult(r, chosen[key].shown_text, chosen[key].complete, chosen[key]) if key in chosen
              else ShownResult(r, "", False, None))
        for key, r in used.items()
    }


def performed_lookups(retrieval: RetrievalRun) -> list[set[LookupKey]]:
    """The lookups actually made, each as the set of names it may be reported
    under (as queued, as passed to the tool, and the plan's name for a discovered
    section). A duplicate's names join the lookup it duplicated."""
    groups: dict[int, set[LookupKey]] = {}
    for o in retrieval.outcomes:
        if o.result is None:
            continue
        names = {lookup_key(o.lookup.act_name, o.lookup.section),
                 lookup_key(o.result.requested_act, o.result.requested_section)}
        if o.lookup.lead_act:
            names.add(lookup_key(o.lookup.lead_act, o.lookup.section))
        groups.setdefault(o.duplicate_of or o.lookup.position, set()).update(names)
    return list(groups.values())


def recorded_evidence(
    plan: ResearchPlan,
    results: list[StatuteRetrievalResult],
    text_budget: int = TEXT_BUDGET_CHARS,
    discovery: PlanDiscovery | None = None,
    retrieval: RetrievalRun | None = None,
) -> list[RecordedLookup]:
    """The single record of what Task 2 is shown: each lookup, its result and its
    numbered passages. The prompt is rendered from it and the review checks against
    it, so an id cannot mean two things. `retrieval` adds the other names a lookup
    may be reported under."""
    groups = performed_lookups(retrieval) if retrieval is not None else []
    count = 0

    def passages(e: SelectedEvidence | None) -> tuple[Passage, ...]:
        nonlocal count
        out = []
        for kind, label, text in (e.parts if e else ()):
            citable = kind == "text" and len(text.strip()) >= MIN_EXCERPT_CHARS
            count += citable
            out.append(Passage(f"E{count}" if citable else "", label, text))
        return tuple(out)

    return [
        RecordedLookup(
            frozenset({key}.union(*(g for g in groups if key in g))), s.result, s.text, s.complete,
            shown_runs=s.evidence.runs if s.evidence else (),
            shown_units=tuple(s.evidence.included) if s.evidence else (),
            omitted=tuple(s.evidence.omitted) if s.evidence else (),
            question_ids=frozenset(s.evidence.question_ids) if s.evidence else frozenset(),
            passages=passages(s.evidence),
        )
        for key, s in shown_results(plan, results, text_budget, discovery).items()
    ]


class MissingLead(NamedTuple):
    """Something the plan or discovery pointed to that was not looked up."""

    act_name: str
    section: str  # "none given" for an Act-only lead
    reason: str


def missing_leads(plan: ResearchPlan, looked_up: set[LookupKey], discovery: PlanDiscovery | None = None,
                  retrieval: RetrievalRun | None = None) -> list[MissingLead]:
    """Every lead without a result, with code's reason. If the sections were chosen from
    the Acts' contents lists, the analyst's section numbers were only guesses about what
    is there, so they are not reported as missing."""
    if retrieval is not None and retrieval.picker is not None:
        return [MissingLead(k.act_name, k.section, k.reason) for k in retrieval.queue.skipped] + [
            MissingLead(act, "none given", why) for act, why in retrieval.picker.unread_acts.items()]
    discovered = discovery.provisions if discovery else []
    reasons: dict[LookupKey, str] = {}
    if retrieval is not None:
        for skip in retrieval.queue.skipped:
            reasons[lookup_key(skip.act_name, skip.section)] = skip.reason
        for o in retrieval.outcomes:
            if o.result is None:
                reasons[lookup_key(o.lookup.act_name, o.lookup.section)] = f"the lookup failed: {o.error}"
    outcomes = {lookup_key(o.lead_act, None)[0]: o for o in (discovery.leads if discovery else [])}
    missing: list[MissingLead] = []
    for lead in plan.provision_leads:
        if lead.section:
            if lookup_key(lead.act, lead.section) not in looked_up:
                reason = reasons.get(lookup_key(lead.act, lead.section), "not looked up during retrieval")
                missing.append(MissingLead(lead.act, lead.section, reason))
            continue
        outcome = outcomes.get(lookup_key(lead.act, None)[0])
        if outcome is None:
            missing.append(MissingLead(lead.act, "none given", "the plan gives no section number, so no search was done"))
        elif not outcome.selected_sections:
            held_back = [d for d in outcome.decisions if not d.retained]
            if outcome.skipped_reason:
                why = outcome.skipped_reason
            elif held_back:
                why = "India Code search found only weak candidates, not looked up: " + "; ".join(
                    f"s. {d.section_number} ({d.reason})" for d in held_back)
            else:
                why = f"{outcome.result.discovery_status}: {outcome.result.message}"
            missing.append(MissingLead(lead.act, "none given", why))
    for d in discovered:
        keys = {lookup_key(d.candidate.act_name, d.candidate.section_number),
                lookup_key(d.lead_act, d.candidate.section_number)}
        if not keys & (looked_up | plan_section_leads(plan)):  # plan leads are listed above
            reason = next((reasons[k] for k in keys if k in reasons), "not looked up during retrieval")
            missing.append(MissingLead(d.candidate.act_name, d.candidate.section_number, reason))
    return missing


def render_evidence(evidence: Sequence[RecordedLookup], missing: Sequence[MissingLead] = ()) -> str:
    """The retrieved text for the prompt: numbered passages, and what is not there."""
    blocks, failed = [], []
    for lookup in evidence:
        r = lookup.result
        if not lookup.shown_text:
            failed.append(f"- {lookup.label}: {r.retrieval_status}")
            continue
        header = f"{r.source_type.upper()} {len(blocks) + 1}: {lookup.label}"
        if r.section_title:
            header += f" ({r.section_title.strip().rstrip('.')})"
        if lookup.text_complete:
            header += " | shown whole"
        else:
            header += f" | PARTLY SHOWN; not shown: {compact_labels(list(lookup.omitted))}"
        lines = [f"[{p.evidence_id}] {p.text}" if p.evidence_id else p.text if p.text else f"[not shown: {p.part}]"
                 for p in lookup.passages]
        blocks.append("\n".join([header, *lines]))
    absent = failed + [f"- {m.act_name}" + ("" if m.section == "none given" else f", s. {m.section}") for m in missing]
    parts = ["RETRIEVED TEXT:", "\n\n".join(blocks) or "(none)"]
    if absent:
        parts += ["", "NOT RETRIEVED (you know nothing about what these say):", *dict.fromkeys(absent)]
    return "\n".join(parts)


def build_retrieved_material(
    plan: ResearchPlan,
    results: list[StatuteRetrievalResult],
    text_budget: int = TEXT_BUDGET_CHARS,
    discovery: PlanDiscovery | None = None,
    retrieval: RetrievalRun | None = None,
) -> tuple[str, dict[LookupKey, bool]]:
    """The prompt's evidence block and, per lookup, whether its whole text is shown.
    Results that are neither a plan lead nor a discovered section are left out."""
    evidence = recorded_evidence(plan, results, text_budget, discovery, retrieval)
    looked_up = set().union(*(l.names for l in evidence)) if evidence else set()
    material = render_evidence(evidence, missing_leads(plan, looked_up, discovery, retrieval))
    return material, {lookup_key(l.result.requested_act, l.result.requested_section): l.text_complete for l in evidence}


# --- Task 2: findings --------------------------------------------------------------

def create_findings_task(
    agent: Agent,
    plan: ResearchPlan,
    results: list[StatuteRetrievalResult],
    text_budget: int = TEXT_BUDGET_CHARS,
    discovery: PlanDiscovery | None = None,
    corrections: Sequence[str] = (),
    record=None,
    retrieval: RetrievalRun | None = None,
) -> Task:
    """Task 2: statements with passage ids, from the retrieved text. No tools.

    `corrections` say what was refused in the previous answer; `record` receives
    every guardrail check (was the answer readable?)."""
    material, _ = build_retrieved_material(plan, results, text_budget, discovery, retrieval)
    task = Task(
        name="legal_findings",
        description=(
            "Answer the research questions using ONLY the numbered passages below.\n\n"
            "USER'S QUERY:\n{original_query}\n\n"
            "RESEARCH QUESTIONS:\n{research_questions}\n\n"
            "{retrieved_material}\n\n"
            "Rules:\n"
            "1. A finding is one statement in your own words plus evidence_ids: the passages that "
            "support it, e.g. [\"E3\"]. Do not copy statutory text, section lists or URLs; the passages "
            "are added to the report for you.\n"
            "2. Say no more than the cited passages say. Do not use a section for something it is not about. "
            "conditions: list what the statement depends on, such as \"before\", \"within\", \"provided that\", "
            "\"unless\", \"subject to\", \"as may be prescribed\". A rule without its condition misleads the reader; "
            "do not repeat the statement there.\n"
            "3. Report every passage that bears on a question, including one that cuts the other way.\n"
            "4. status: answered (fully; gap_type none, gap null), partially_answered (findings and a gap), "
            "or unanswered (no findings, a gap).\n"
            "5. gap: one sentence on what is not answered. Not finding something here does not mean the "
            "law lacks it: parts marked \"not shown\" and texts under NOT RETRIEVED may contain it."
            "{corrections}"
        ),
        expected_output="One entry per research question: status, findings with evidence_ids, gap_type and gap.",
        agent=agent,
        output_pydantic=ResearcherAnswer,
        # Sent to Groq as response_format. Setting it also stops CrewAI pasting the
        # same schema into the prompt text.
        response_model=ResearcherAnswer,
        guardrail=make_findings_guardrail(record),
        # No CrewAI retries: they would re-send the whole rejected answer.
        guardrail_max_retries=0,
    )
    task.tools = []  # Task.check_tools copied the agent's tools in; take them out
    inputs = research_inputs_from_plan(plan) | {
        "retrieved_material": material,
        "corrections": corrections_text(corrections),  # an input value, so braces in it are safe
    }
    task.interpolate_inputs_and_add_conversation_history(inputs)
    return task


# --- Running it ------------------------------------------------------------------

def corrections_text(corrections: Sequence[str]) -> str:
    """The retry instruction: concise and specific, without the rejected answer."""
    if not corrections:
        return ""
    items = "\n".join(f"{n}. {c}" for n, c in enumerate(corrections, start=1))
    return (
        "\n\nCORRECTIONS REQUIRED: parts of your previous answer were refused for the reasons "
        "below. Write the complete answer again from the passages above, correcting exactly "
        "these points:\n" + items
    )


def format_corrections(problems: Sequence[str]) -> list[str]:
    """Guardrail problems as short correction items, within FEEDBACK_LIMIT_CHARS."""
    items, used = [], 0
    for problem in dict.fromkeys(p.strip() for p in problems if p and p.strip()):
        item = problem if len(problem) <= FEEDBACK_ITEM_CHARS else problem[: FEEDBACK_ITEM_CHARS - 3].rstrip() + "..."
        if used + len(item) > FEEDBACK_LIMIT_CHARS:
            items.append(f"(and {len(problems) - len(items)} more problems of the same kinds)")
            break
        items.append(item)
        used += len(item)
    return items


@cache
def _schema_chars() -> int:
    return len(json.dumps(ResearcherAnswer.model_json_schema()))


def estimate_request_tokens(task: Task, agent: Agent) -> int:
    """Estimated prompt tokens of Task 2's request: prompt text plus the
    response_format schema, at CHARS_PER_TOKEN. The answer comes on top."""
    chars = (len(task.description) + len(task.expected_output or "") + len(agent.role)
             + len(agent.goal) + len(agent.backstory) + PROMPT_OVERHEAD_CHARS + _schema_chars())
    return math.ceil(chars / CHARS_PER_TOKEN)


def evidence_refs(plan, results, text_budget, discovery) -> list[EvidenceRef]:
    """Identifiers of the provisions a Task 2 request shows (no statutory text)."""
    origin_of = provenance_lookup(plan, discovery.provisions if discovery else [])
    refs = []
    for s in shown_results(plan, results, text_budget, discovery).values():
        e = s.evidence
        refs.append(EvidenceRef(
            act_name=s.result.requested_act, section=s.result.requested_section,
            retrieval_status=s.result.retrieval_status, source_url=s.result.source_url,
            text_complete=s.complete, origin=s.result.selected_by or origin_of(s.result.requested_act, s.result.requested_section)[0],
            total_chars=len(s.result.text or ""), shown_chars=len(s.text),
            shown_units=list(e.included) if e else [], omitted_units=list(e.omitted) if e else [],
            selection_reason=e.reason if e else None, question_ids=list(e.question_ids) if e else [],
            structure_known=e.structure_known if e else None,
        ))
    return refs


def lookup_notes(retrieval: RetrievalRun) -> dict[LookupKey, str]:
    """What happened to every queued or skipped lookup, in code's words."""
    notes = {lookup_key(k.act_name, k.section): f"Not looked up: {k.reason}." for k in retrieval.queue.skipped}
    for o in retrieval.outcomes:
        text = o.result.message if o.result is not None else f"The lookup failed: {o.error}"
        for act in (o.lookup.act_name, o.lookup.lead_act or o.lookup.act_name):
            notes[lookup_key(act, o.lookup.section)] = text
    return notes


def held_back_notes(discovery: PlanDiscovery | None) -> dict[LookupKey, str]:
    """Candidates discovery found but did not offer for retrieval, with its reason."""
    return {
        lookup_key(act, d.section_number): f"Not looked up: {d.reason}."
        for lead in (discovery.leads if discovery else []) for d in lead.decisions if not d.retained
        for act in (lead.lead_act, lead.result.act_name or lead.lead_act)
    }


def lead_notes(missing: Sequence[MissingLead]) -> dict[LookupKey, str]:
    return {lookup_key(m.act_name, m.section): f"Not looked up: {m.reason}." for m in missing}


def provision_reports(evidence: Sequence[RecordedLookup], missing: Sequence[MissingLead]) -> list[ProvisionReport]:
    """Every provision and what happened to it, from the records (no model involved)."""
    reports = [ProvisionReport(
        act_name=l.result.requested_act, section=l.result.requested_section, retrieval_status=l.result.retrieval_status,
        text_complete=l.text_complete, verification_status="unverified", source_url=l.result.source_url,
        section_title=l.result.section_title) for l in evidence]
    seen = {name for l in evidence for name in l.names}
    for m in missing:
        key = lookup_key(m.act_name, m.section)
        if key not in seen:
            seen.add(key)
            reports.append(ProvisionReport(act_name=m.act_name, section=m.section, retrieval_status="not_attempted",
                                           text_complete=False, verification_status="unverified", source_url=None,
                                           section_title=None))
    return reports


def _raw_output(raw: str):
    """An unreadable answer, for diagnostics."""
    return redact(raw[:4000])


class FindingsRejectedError(RuntimeError):
    """No answer left a single usable finding: every one failed the integrity checks,
    or the answers could not be read."""

    def __init__(self, attempts: list[FindingsAttempt]):
        last = next((a.feedback for a in reversed(attempts) if a.feedback), [])
        super().__init__(
            f"No usable findings after {len(attempts)} answer(s). Last problems: " + "; ".join(last)[:600]
        )
        self.attempts = attempts
        self.kind = "findings_rejected" if any(a.rejected_output and isinstance(a.rejected_output, dict)
                                               for a in attempts) else "invalid_output"


class ReportIntegrityError(RuntimeError):
    """The report code assembled fails the independent evidence check: a defect in
    this program, not in the model's answer. Nothing is reported."""


class ResearchRun(NamedTuple):
    retrieval: RetrievalRun  # what code looked up, and every result
    findings_task: Task
    findings: ResearchFindings
    text_budget: int  # statutory text characters Task 2 was given
    diagnostics: list[FindingsAttempt] = []  # one record per answer asked for


def _fitted_findings_task(agent, plan, results, budget, discovery, corrections, record, retrieval):
    """Build Task 2; if its estimate exceeds PROMPT_TOKEN_LIMIT, give the statutory
    text a smaller share (never below MIN_TEXT_BUDGET; whole parts are chosen again,
    and what no longer fits is named). Returns (task, budget, estimate)."""
    while True:
        task = create_findings_task(agent, plan, results, budget, discovery, corrections, record, retrieval)
        estimate = estimate_request_tokens(task, agent)
        if estimate <= PROMPT_TOKEN_LIMIT or budget <= MIN_TEXT_BUDGET:
            return task, budget, estimate
        budget = max(MIN_TEXT_BUDGET, budget - math.ceil((estimate - PROMPT_TOKEN_LIMIT) * CHARS_PER_TOKEN) - 200)


def _outcome(review: Review) -> str:
    return "rejected" if not review.usable else "partly_accepted" if review.withheld else "accepted"


def run_legal_research(
    agent: Agent,
    plan: ResearchPlan,
    discovery: PlanDiscovery | None = None,
    diagnostics: list[FindingsAttempt] | None = None,
    retrieval: RetrievalRun | None = None,
    tool: StatuteRetrievalTool | None = None,
    calls: LLMCallBudget | None = None,
    limitations: Sequence[str] = (),
) -> ResearchRun:
    """Retrieve (code), analyse (Task 2, the researcher), then assemble and review (code).

    `retrieval` is a finished retrieval run (the Flow's retrieve_provisions step);
    without one, the plan is retrieved here with `tool`. `calls` is the run's request
    budget, shared with the analyst's step. `limitations` are added to the report.

    Raises LLMStopped if a request failed for good and no earlier answer is usable,
    FindingsRejectedError if no answer is. Every answer is recorded in `diagnostics`
    (the caller's list, if given, so it survives a failure)."""
    if retrieval is None:
        retrieval = retrieve_for_plan(plan, tool or StatuteRetrievalTool(), discovery)
    calls = calls or LLMCallBudget()
    results = retrieval.results
    attempts = diagnostics if diagnostics is not None else []
    checks: list[tuple[ResearcherAnswer | None, str, str | None]] = []  # what the guardrail saw

    best = None  # (review, task, budget, evidence, missing)
    corrections: list[str] = []
    notes = [*limitations, *retrieval_limitations(discovery, retrieval)]
    for number in range(1, MAX_ANSWERS + 1):
        checks.clear()
        task, budget, estimate = _fitted_findings_task(
            agent, plan, results, TEXT_BUDGET_CHARS, discovery, corrections,
            lambda *check: checks.append(check), retrieval)
        evidence = recorded_evidence(plan, results, budget, discovery, retrieval)
        missing = missing_leads(plan, set().union(*(l.names for l in evidence)), discovery, retrieval)
        entry = dict(attempt=number, estimated_tokens=estimate, text_budget=budget,
                     evidence=evidence_refs(plan, results, budget, discovery), corrections_sent=list(corrections))
        first_call = len(calls.calls)
        answer, problem = None, None
        try:
            output = calls.run("research_plan", task.execute_sync, passes=lambda e: bool(checks))
            answer = output.pydantic
        except LLMStopped as stopped:
            entry["calls"] = calls.calls[first_call:]
            if stopped.failure.kind != "invalid_output":
                attempts.append(FindingsAttempt(**entry, outcome="failed", error=str(stopped)[:600]))
                if best is None:
                    raise
                notes.append("A second, corrected answer was asked for but the request failed "
                             f"({stopped.failure.kind}), so this report uses the first answer.")
                break
            problem = f"The output could not be read ({stopped.failure.message[:200]}). Return JSON matching the schema."
        except Exception:  # the guardrail could not read the answer
            if not checks or checks[-1][2] is None:
                raise
            problem = checks[-1][2]
        entry["calls"] = calls.calls[first_call:]
        if problem is not None:
            attempts.append(FindingsAttempt(**entry, outcome="rejected", feedback=[problem],
                                            rejected_output=_raw_output(checks[-1][1]) if checks else None))
            corrections = format_corrections([problem])
            continue

        review = review_answer(answer, plan, evidence, provision_reports(evidence, missing), notes)
        attempts.append(FindingsAttempt(**entry, outcome=_outcome(review), feedback=review.problems,
                                        rejected_output=answer.model_dump() if review.problems else None))
        if review.usable and (best is None or review.score >= best[0].score):
            best = (review, task, budget, evidence, missing)
        if not review.corrections:
            break
        corrections = format_corrections(review.corrections)

    if best is None:
        raise FindingsRejectedError(attempts)
    review, task, budget, evidence, missing = best
    draft = review.draft
    if late := [n for n in notes if n not in draft.limitations]:
        draft = draft.model_copy(update={"limitations": [*draft.limitations, *late]})
    discovered = discovery.provisions if discovery else []
    if problems := find_evidence_problems(draft, plan, evidence, discovered):
        raise ReportIntegrityError("The assembled report failed its evidence check: " + "; ".join(problems)[:600])
    held_back = held_back_notes(discovery)
    over_limit = {lookup_key(k.act_name, k.section) for k in retrieval.queue.skipped if k.origin == "section_picker"}
    findings = attach_provenance(draft, plan, discovered, held_back | lead_notes(missing) | lookup_notes(retrieval),
                                 held_back, evidence, over_limit)
    findings = findings.model_copy(update={"outcome": report_outcome(review), "withheld": review.withheld})
    return ResearchRun(retrieval, task, findings, budget, attempts)
