"""Legal research: the Legal Researcher analyses the statutory text that was read.

Sections (src/tasks/section_picker.py): chosen and read before this step.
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
    find_evidence_problems,
    lookup_key,
    make_findings_guardrail,
    origin_of,
)
from src.schemas.diagnostics import EvidenceRef, FindingsAttempt
from src.schemas.research_findings import ProvisionReport, ResearcherAnswer, ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import ActReplacement, RetrievalRun
from src.schemas.statute import StatuteRetrievalResult
from src.tasks.evidence_selection import (  # noqa: F401  (allocate_text_budget, cut_text re-exported)
    SelectedEvidence,
    allocate_text_budget,
    cut_text,
    definition_terms,
    prepare_evidence,
)
from src.tasks.search_words import _words, act_question_words, act_terms
from src.tasks.source_notes import source_notes
from src.tasks.statute_structure import compact_labels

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
    plan: ResearchPlan, results: Sequence[StatuteRetrievalResult], text_budget: int
) -> dict[LookupKey, ShownResult]:
    """What Task 2 is shown of each section read, within the text budget. Used
    for the prompt AND the guardrail's evidence, so the two cannot differ.

    The parts of each section are chosen by src/tasks/evidence_selection.py with the
    words of the questions, never by the model, and everything not shown is named."""
    used: dict[LookupKey, StatuteRetrievalResult] = {}
    for r in results:
        used.setdefault(lookup_key(r.requested_act, r.requested_section), r)
    asked = " ".join([plan.original_query, *(q.question for q in plan.research_questions)])
    retrieved = [key for key, r in used.items() if r.retrieval_status == "retrieved" and r.text]

    def scope(r: StatuteRetrievalResult) -> tuple[list[str], dict[str, list[str]]]:
        """The words that decide which parts matter: of the questions the section was
        picked for, or else of the Act's part of the plan (under the plan's name for it,
        if this Act replaced the one the plan named). Of a list of definitions, the terms to show."""
        same_act = "\n".join(o.text or "" for o in used.values() if o.act_id == r.act_id and o is not r)
        if terms := definition_terms(r.text or "", asked, same_act):
            return terms, {q.question_id: list(dict.fromkeys(_words(q.question, set()))) for q in plan.research_questions
                           if q.question_id in r.for_questions}
        if r.for_questions:
            by_question = {q.question_id: list(dict.fromkeys(_words(q.question, set())))
                           for q in plan.research_questions if q.question_id in r.for_questions}
            return list(dict.fromkeys(w for words in by_question.values() for w in words)), by_question
        act = r.plan_act or r.requested_act
        return act_terms(plan, act), act_question_words(plan, act)

    chosen = dict(zip(retrieved, prepare_evidence([(used[key].text, *scope(used[key])) for key in retrieved], text_budget)))
    return {
        key: (ShownResult(r, chosen[key].shown_text, chosen[key].complete, chosen[key]) if key in chosen
              else ShownResult(r, "", False, None))
        for key, r in used.items()
    }


def recorded_evidence(
    plan: ResearchPlan, results: Sequence[StatuteRetrievalResult], text_budget: int = TEXT_BUDGET_CHARS,
) -> list[RecordedLookup]:
    """The single record of what Task 2 is shown: each section, its text and its
    numbered passages. The prompt is rendered from it and the review checks against
    it, so an id cannot mean two things."""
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
            frozenset({key}), s.result, s.text, s.complete,
            shown_runs=s.evidence.runs if s.evidence else (),
            shown_units=tuple(s.evidence.included) if s.evidence else (),
            omitted=tuple(s.evidence.omitted) if s.evidence else (),
            question_ids=frozenset(s.evidence.question_ids) if s.evidence else frozenset(),
            passages=passages(s.evidence),
        )
        for key, s in shown_results(plan, results, text_budget).items()
    ]


class MissingLead(NamedTuple):
    """A section that was named or chosen but not read, or an Act that could not be read."""

    act_name: str
    section: str  # "none given" for an Act
    reason: str


def missing_leads(retrieval: RetrievalRun) -> list[MissingLead]:
    """The analyst's section numbers are only guesses about what an Act contains, so
    they are not reported as missing."""
    return [MissingLead(k.act_name, k.section, k.reason) for k in retrieval.queue.skipped] + [
        MissingLead(act, "none given", why) for act, why in retrieval.picker.unread_acts.items()]


def render_evidence(evidence: Sequence[RecordedLookup], missing: Sequence[MissingLead] = (),
                    replacements: Sequence[ActReplacement] = ()) -> str:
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
    if replacements:
        parts = ["REPEALED ACTS (where a question names the old Act, look at the newer one):",
                 *(f"- {r.old_act}: named as repealed by {r.new_act}, s. {r.repeal_section}" for r in replacements), "", *parts]
    if absent:
        parts += ["", "NOT RETRIEVED (you know nothing about what these say):", *dict.fromkeys(absent)]
    return "\n".join(parts)


def build_retrieved_material(plan: ResearchPlan, retrieval: RetrievalRun, text_budget: int = TEXT_BUDGET_CHARS) -> str:
    """The prompt's evidence block."""
    found = retrieval.picker.replacements
    searched = [r for r in found if sum(o.old_act == r.old_act for o in found) == 1]  # of several, none was searched
    return render_evidence(recorded_evidence(plan, retrieval.results, text_budget), missing_leads(retrieval), searched)


# --- Task 2: findings --------------------------------------------------------------

def create_findings_task(
    agent: Agent,
    plan: ResearchPlan,
    retrieval: RetrievalRun,
    text_budget: int = TEXT_BUDGET_CHARS,
    corrections: Sequence[str] = (),
    record=None,
) -> Task:
    """Task 2: statements with passage ids, from the retrieved text. No tools.

    `corrections` say what was refused in the previous answer; `record` receives
    every guardrail check (was the answer readable?)."""
    material = build_retrieved_material(plan, retrieval, text_budget)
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


def evidence_refs(plan, results, text_budget) -> list[EvidenceRef]:
    """Identifiers of the provisions a Task 2 request shows (no statutory text)."""
    refs = []
    for s in shown_results(plan, results, text_budget).values():
        e = s.evidence
        refs.append(EvidenceRef(
            act_name=s.result.requested_act, section=s.result.requested_section,
            retrieval_status=s.result.retrieval_status, source_url=s.result.source_url,
            text_complete=s.complete, origin=origin_of(plan, s.result),
            total_chars=len(s.result.text or ""), shown_chars=len(s.text),
            shown_units=list(e.included) if e else [], omitted_units=list(e.omitted) if e else [],
            selection_reason=e.reason if e else None, question_ids=list(e.question_ids) if e else [],
            structure_known=e.structure_known if e else None,
        ))
    return refs


def lookup_notes(retrieval: RetrievalRun) -> dict[LookupKey, str]:
    """What happened to every section and Act, in code's words."""
    return {lookup_key(m.act_name, m.section): f"Not looked up: {m.reason}." for m in missing_leads(retrieval)} | {
        lookup_key(o.lookup.act_name, o.lookup.section): o.result.message for o in retrieval.outcomes}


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
    findings_task: Task
    findings: ResearchFindings
    text_budget: int  # statutory text characters Task 2 was given
    diagnostics: list[FindingsAttempt] = []  # one record per answer asked for


def _fitted_findings_task(agent, plan, retrieval, budget, corrections, record):
    """Build Task 2; if its estimate exceeds PROMPT_TOKEN_LIMIT, give the statutory
    text a smaller share (never below MIN_TEXT_BUDGET; whole parts are chosen again,
    and what no longer fits is named). Returns (task, budget, estimate)."""
    while True:
        task = create_findings_task(agent, plan, retrieval, budget, corrections, record)
        estimate = estimate_request_tokens(task, agent)
        if estimate <= PROMPT_TOKEN_LIMIT or budget <= MIN_TEXT_BUDGET:
            return task, budget, estimate
        budget = max(MIN_TEXT_BUDGET, budget - math.ceil((estimate - PROMPT_TOKEN_LIMIT) * CHARS_PER_TOKEN) - 200)


def _outcome(review: Review) -> str:
    return "rejected" if not review.usable else "partly_accepted" if review.withheld else "accepted"


def run_legal_research(
    agent: Agent,
    plan: ResearchPlan,
    retrieval: RetrievalRun,
    diagnostics: list[FindingsAttempt] | None = None,
    calls: LLMCallBudget | None = None,
    limitations: Sequence[str] = (),
) -> ResearchRun:
    """Analyse the text that was read (Task 2, the researcher), then assemble and review (code).

    `calls` is the run's request budget, shared with the earlier steps. `limitations` are
    added to the report.

    Raises LLMStopped if a request failed for good and no earlier answer is usable,
    FindingsRejectedError if no answer is. Every answer is recorded in `diagnostics`
    (the caller's list, if given, so it survives a failure)."""
    calls = calls or LLMCallBudget()
    results, missing = retrieval.results, missing_leads(retrieval)
    attempts = diagnostics if diagnostics is not None else []
    checks: list[tuple[ResearcherAnswer | None, str, str | None]] = []  # what the guardrail saw

    best = None  # (review, task, budget, evidence)
    corrections: list[str] = []
    notes = [*limitations, *source_notes(retrieval)]
    for number in range(1, MAX_ANSWERS + 1):
        checks.clear()
        task, budget, estimate = _fitted_findings_task(
            agent, plan, retrieval, TEXT_BUDGET_CHARS, corrections, lambda *check: checks.append(check))
        evidence = recorded_evidence(plan, results, budget)
        entry = dict(attempt=number, estimated_tokens=estimate, text_budget=budget,
                     evidence=evidence_refs(plan, results, budget), corrections_sent=list(corrections))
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
            best = (review, task, budget, evidence)
        if not review.corrections:
            break
        corrections = format_corrections(review.corrections)

    if best is None:
        raise FindingsRejectedError(attempts)
    review, task, budget, evidence = best
    draft = review.draft
    if late := [n for n in notes if n not in draft.limitations]:
        draft = draft.model_copy(update={"limitations": [*draft.limitations, *late]})
    if problems := find_evidence_problems(draft, plan, evidence):
        raise ReportIntegrityError("The assembled report failed its evidence check: " + "; ".join(problems)[:600])
    not_read = {lookup_key(k.act_name, k.section): k.origin for k in retrieval.queue.skipped}
    findings = attach_provenance(draft, plan, lookup_notes(retrieval), evidence, not_read)
    findings = findings.model_copy(update={"outcome": report_outcome(review), "withheld": review.withheld})
    return ResearchRun(task, findings, budget, attempts)
