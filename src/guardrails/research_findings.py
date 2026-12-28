"""The strict evidence check, the evidence record it checks against, and provenance.

find_evidence_problems() compares a report with the recorded retrieval run: the
exact results of the lookups code made, and the exact text Task 2 was shown
(RecordedLookup). It makes no network requests. The model no longer writes the
quotes, URLs or statuses in a report (code inserts them from passage ids,
src/guardrails/findings_review.py), so this is the independent second check on
what code assembled. It is not legal verification.

The task guardrail itself (make_findings_guardrail) only makes sure the answer
can be read. What is in it is reviewed finding by finding afterwards, so one bad
finding no longer throws away the good ones.

Provenance (did the user name a section, or was it chosen?) is not something the
model reports: attach_provenance() derives it in code after the evidence check passes.
"""

import re
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from crewai.tasks.task_output import TaskOutput
from pydantic import ValidationError

from src.guardrails.absence_claims import absence_claims, contradicted_by, unqualified_absence_claim  # noqa: F401
from src.guardrails.research_plan import user_explicit_leads
from src.schemas.research_findings import (
    ProvisionOrigin,
    ProvisionReport,
    ProvisionResult,
    ResearchFindings,
    ResearchFindingsDraft,
    ResearcherAnswer,
)
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult, cite

LookupKey = tuple[str, str]
MIN_EXCERPT_CHARS = 20
EXCERPT_PREVIEW_CHARS = 80  # how much of a rejected quote the feedback repeats
# Called after every guardrail check: (parsed answer or None, raw output, problem or None).
CheckRecorder = Callable[[ResearcherAnswer | None, str, str | None], None]


class Passage(NamedTuple):
    """One unbroken slice of a retrieved section, as shown to the researcher."""

    evidence_id: str  # "E3"; "" for a slice too short to cite, or for a gap
    part: str  # "sub-section (4)"; for a gap, the names of the parts not shown
    text: str  # verbatim; "" for a gap


class RecordedLookup(NamedTuple):
    """One lookup code made, as Task 2 was given it: the guardrail's ground truth."""

    names: frozenset[LookupKey]  # every (Act, section) it may be reported under
    result: StatuteRetrievalResult
    shown_text: str  # the statutory text in the prompt; "" if nothing was retrieved
    text_complete: bool  # whether shown_text is the whole section
    shown_runs: tuple[str, ...] = ()  # contiguous passages shown; () means shown_text is one passage
    shown_units: tuple[str, ...] = ()  # the parts shown, by name ("sub-section (4)")
    omitted: tuple[str, ...] = ()  # the parts not shown, by name ("sub-sections (5)-(11)")
    question_ids: frozenset[str] = frozenset()  # plan questions the shown text speaks to
    passages: tuple[Passage, ...] = ()  # the text shown, in order, with gaps; what findings cite

    @property
    def label(self) -> str:
        return cite(self.result.requested_act, self.result.requested_section)

    @property
    def unseen_parts(self) -> list[str]:
        """Every line of the section that was not shown (code has the whole text)."""
        if self.text_complete:
            return []
        shown_lines = {line.strip() for line in self.shown_text.split("\n")}
        unseen = []
        for line in (self.result.text or "").split("\n"):
            if not line.strip() or line.strip() in shown_lines:
                continue
            cut = next((s for s in shown_lines if len(s) >= MIN_EXCERPT_CHARS and line.strip().startswith(s)), "")
            unseen.append(line.strip()[len(cut):])
        return unseen

    @property
    def runs(self) -> tuple[str, ...]:
        return self.shown_runs or ((self.shown_text,) if self.shown_text else ())


def lookup_key(act: str, section: str | None) -> LookupKey:
    """Match Act names loosely: case, punctuation and a leading 'The' are ignored,
    so the plan's "Real Estate (...) Act, 2016" matches India Code's
    "The Real Estate (...) Act, 2016."."""
    act = re.sub(r"[^a-z0-9 ]", " ", act.lower())
    act = re.sub(r"\s+", " ", act).strip()
    act = re.sub(r"^the ", "", act)
    return act, (section or "").strip().lower()


def plan_section_leads(plan: ResearchPlan) -> set[LookupKey]:
    """Plan leads with an explicit Act AND section."""
    return {lookup_key(lead.act, lead.section) for lead in plan.provision_leads if lead.section}


def user_explicit_keys(plan: ResearchPlan) -> set[LookupKey]:
    """Plan leads whose section the user's query cites (decided by code)."""
    return {lookup_key(plan.provision_leads[i].act, plan.provision_leads[i].section) for i in user_explicit_leads(plan)}


def _normalise(text: str) -> str:
    """Compare text ignoring only typography: whitespace, quote styles, India Code's
    footnote markers ("^1", "***"), a stray full stop stuck to the front of a word
    (".repudiated", a source artefact) and "..." at the very start or end. Letters,
    digits, their order and any "..." in the middle always count."""
    text = re.sub(r"\^\d+\s*", "", text)
    text = re.sub(r"\*{2,}", " ", text)
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'").replace("…", "...")
    text = re.sub(r"^\s*\.{3,}|\.{3,}\s*$", " ", text)
    text = re.sub(r"(?:(?<=\s)|^)\.(?=[A-Za-z])", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def find_evidence_problems(
    findings: ResearchFindingsDraft | ResearchFindings,
    plan: ResearchPlan,
    evidence: Iterable[RecordedLookup],
) -> list[str]:
    """`evidence` is every lookup code made, as shown to the researcher. Each one
    must be reported, with its recorded status, URL and text_complete; nothing else
    may be reported as looked up; and quotes must come from the text shown."""
    problems: list[str] = []
    evidence = list(evidence)

    # 1. Every plan question answered or explicitly marked unanswered, once.
    plan_ids = [q.question_id for q in plan.research_questions]
    reported = [q.question_id for q in findings.question_results]
    missing = [i for i in plan_ids if i not in reported]
    extra = sorted(set(reported) - set(plan_ids))
    duplicated = sorted({i for i in reported if reported.count(i) > 1})
    if missing:
        problems.append(f"Missing results for research questions {missing}; include every plan question.")
    if extra:
        problems.append(f"Question ids {extra} are not in the research plan.")
    if duplicated:
        problems.append(f"Question ids {duplicated} appear more than once.")

    # 2. Reported retrievals must match the lookups made and their recorded results.
    reported_lookups = {lookup_key(p.act_name, p.section) for p in findings.provisions
                        if p.retrieval_status != "not_attempted"}
    recorded = {name: lookup for lookup in evidence for name in lookup.names}
    for lookup in evidence:
        if not lookup.names & reported_lookups:
            act, section = sorted(lookup.names)[0]
            problems.append(
                f"A provision that was looked up is missing from provisions ({cite(act, section)}). "
                "Record every entry under RETRIEVED PROVISIONS with its retrieval_status."
            )
    truth: dict[tuple[str, str], RecordedLookup] = {}
    for p in findings.provisions:
        label = cite(p.act_name, p.section)
        if p.retrieval_status == "not_attempted":
            if p.text_complete:
                problems.append(f"{label}: text_complete must be false for a provision that was not retrieved.")
            continue
        key = lookup_key(p.act_name, p.section)
        if key not in recorded:
            problems.append(f"{label}: this provision was not looked up in this run, so record it as not_attempted.")
            continue
        truth[(p.act_name, p.section)] = recorded[key]
        actual, complete = recorded[key].result, recorded[key].text_complete
        if p.retrieval_status != actual.retrieval_status:
            problems.append(
                f"{label}: you reported retrieval_status '{p.retrieval_status}', but the tool "
                f"returns '{actual.retrieval_status}'. Report the tool's status exactly."
            )
        elif p.source_url != actual.source_url:
            problems.append(
                f"{label}: source_url must be copied exactly from the tool result "
                f"({actual.source_url!r}), not {p.source_url!r}."
            )
        elif p.text_complete != complete:
            problems.append(
                f"{label}: text_complete must be {str(complete).lower()}: "
                + ("the whole section text was shown." if complete
                   else "no text was retrieved." if actual.retrieval_status != "retrieved"
                   else "only part of the section text was shown (marked INCOMPLETE).")
            )

    # 3. Status and findings must agree; every finding must quote retrieved text.
    for q in findings.question_results:
        if q.status != "unanswered" and not q.findings:
            problems.append(f"{q.question_id} is '{q.status}' but has no findings. Mark it unanswered or add findings.")
        if q.status != "answered" and not (q.unanswered_reason or "").strip():
            problems.append(
                f"{q.question_id} is '{q.status}': unanswered_reason is required for "
                "partially_answered and unanswered questions. Say which part the retrieved "
                "text does not answer and why."
            )
        elif q.unanswered_reason and (found := contradiction(
                q.unanswered_reason, lookups_about(q.question_id, evidence), evidence)):
            problems.append(f"{q.question_id} unanswered_reason {found}")

        for f in q.findings:
            label = f"{q.question_id} finding citing {cite(f.act_name, f.section)}"
            cited = truth.get((f.act_name, f.section))
            quotes = [(cited, label, f.supporting_excerpt)] + [
                (truth.get((p.act_name, p.section)), f"{q.question_id} finding citing {cite(p.act_name, p.section)}", p.text)
                for p in f.further_passages]
            for lookup, where, quote in quotes:
                if problem := quote_problem(lookup, quote):
                    problems.append(f"{where}: {problem}")
            sources = list({id(l): l for l, _, _ in quotes if l is not None and l.result.retrieval_status == "retrieved"}.values())
            if found := contradiction(f.statement, sources):
                problems.append(f"{label}: statement {found}")

    return problems


def quote_problem(cited: RecordedLookup | None, quote: str) -> str | None:
    """Why `quote` is not acceptable evidence from that lookup, or None."""
    if cited is None:
        return "that section is not in provisions as looked up. Cite only sections you retrieved."
    if cited.result.retrieval_status != "retrieved":
        return f"that section was not retrieved ({cited.result.retrieval_status}), so it cannot support a finding."
    excerpt = _normalise(quote)
    if len(excerpt) < MIN_EXCERPT_CHARS:
        return "supporting_excerpt is too short to be meaningful evidence."
    if not any(excerpt in _normalise(run) for run in cited.runs):
        return (f"supporting_excerpt does not appear in the retrieved text (it begins "
                f"\"{quote.strip()[:EXCERPT_PREVIEW_CHARS]}\"). Quote one unbroken passage exactly as shown, "
                "with no '...', no joined passages, nothing across a '[not shown: ...]' gap and "
                "nothing from text that was not shown; put your own wording in statement.")
    return None


def lookups_about(question_id: str, evidence: Iterable[RecordedLookup]) -> list[RecordedLookup]:
    """The retrieved sections whose text bears on a question; all of them if no
    section is linked to any question (older evidence records)."""
    retrieved = [l for l in evidence if l.result.retrieval_status == "retrieved" and l.shown_text]
    return [l for l in retrieved if question_id in l.question_ids] or (
        [] if any(l.question_ids for l in retrieved) else retrieved)


def contradiction(text: str, about: Iterable[RecordedLookup], everything: Iterable[RecordedLookup] = ()) -> str | None:
    """If `text` says these sections lack something that stands in a part of them
    that was NOT shown: what, and where. None if nothing contradicts it. A claim that
    names no section ("no retrieved provision ...") is checked against `everything`."""
    everything = [l for l in everything if l.shown_text]
    for claim in absence_claims(text):
        if claim.qualified:
            continue
        for lookup in (everything if claim.general and everything else about):
            if found := contradicted_by(claim, lookup.shown_text, lookup.unseen_parts):
                what, part = found
                return (f"says a provision lacks something (\"{claim.sentence[:160]}\"), but a part of {lookup.label} "
                        f"that was not shown mentions \"{what}\": \"{part[:160]}\". Do not conclude that the "
                        "provision lacks it.")
    return None


def parse_answer(output: TaskOutput) -> tuple[ResearcherAnswer | None, str | None]:
    """The researcher's answer from a task output. CrewAI only fills output.pydantic
    after the guardrail passes, and text around the JSON is possible, so parse .raw."""
    if isinstance(output.pydantic, ResearcherAnswer):
        return output.pydantic, None
    raw = (output.raw or "").strip()
    candidate = raw if raw.startswith("{") else raw[raw.find("{"): raw.rfind("}") + 1]
    try:
        return ResearcherAnswer.model_validate_json(candidate), None
    except ValidationError as e:
        details = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:5])
        return None, f"The output is not valid JSON of the required shape ({details}). Return JSON matching the schema."


def make_findings_guardrail(record: CheckRecorder | None = None):
    """The task guardrail: can the answer be read? Everything else is decided per
    finding by src/guardrails/findings_review.py. `record` is told every outcome."""

    def guardrail(output: TaskOutput) -> tuple[bool, Any]:
        answer, error = parse_answer(output)
        if record is not None:
            record(answer, output.raw or "", error)
        # Returning the model (not the raw output) makes CrewAI set output.pydantic.
        return (True, answer) if error is None else (False, error)

    return guardrail


def origin_of(plan: ResearchPlan, result: StatuteRetrievalResult) -> ProvisionOrigin:
    """Where a section that was read came from. The one place this is decided for the
    findings and the diagnostics, so they cannot disagree."""
    if result.selected_by:
        return result.selected_by
    return "user_explicit" if lookup_key(result.requested_act, result.requested_section) in user_explicit_keys(plan) else "other"


def attach_provenance(
    findings: ResearchFindingsDraft,
    plan: ResearchPlan,
    notes: dict[LookupKey, str] | None = None,
    evidence: Iterable[RecordedLookup] = (),
    not_read: dict[LookupKey, ProvisionOrigin] | None = None,
) -> ResearchFindings:
    """Add provenance to every reported provision, code's `notes` on what happened to
    it, and, from `evidence` (what Task 2 was shown), how much of it was shown.
    `not_read` gives the origin of the sections that were chosen or named but not
    read. Nothing here comes from the model."""
    plan_keys = plan_section_leads(plan)
    recorded = {name: lookup for lookup in evidence for name in lookup.names}
    provisions = []
    for p in findings.provisions:
        key = lookup_key(p.act_name, p.section)
        shown = recorded.get(key)
        if shown is not None:
            origin = origin_of(plan, shown.result)
        elif not re.search(r"\d", p.section):
            origin = "plan_lead"
        else:
            origin = (not_read or {}).get(key, "other")
        if p.retrieval_status == "not_attempted" or shown is None:
            coverage, included, omitted = ("not_attempted" if p.retrieval_status == "not_attempted" else None), [], []
        elif shown.result.retrieval_status != "retrieved" or not shown.shown_text:
            coverage, included, omitted = "not_retrieved", [], []
        else:
            coverage = "complete" if shown.text_complete else "partial"
            included = list(shown.shown_units)
            omitted = list(shown.omitted)
        provisions.append(ProvisionResult(
            **p.model_dump(include=set(ProvisionReport.model_fields)),
            from_plan=key in plan_keys or origin == "plan_lead", origin=origin, note=(notes or {}).get(key, ""),
            coverage=coverage, shown_units=included, omitted_units=omitted,
            footnotes=list(shown.result.footnotes) if shown is not None else [],
        ))
    return ResearchFindings(
        original_query=findings.original_query,
        question_results=findings.question_results,
        provisions=provisions,
        limitations=findings.limitations,
    )
