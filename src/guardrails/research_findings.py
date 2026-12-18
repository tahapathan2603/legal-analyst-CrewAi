"""Evidence check for ResearchFindings, used as a CrewAI task guardrail.

The researcher's output is written by an LLM, so anything it reports about a
retrieval (status, source URL, quoted text) could be mistaken or invented.
This guardrail re-checks those claims against ground truth: it looks each
reported provision up through the same retrieve_statute() the tool uses and
compares. This checks the agent's *reporting*; it is not legal verification.

Lookups are cached per guardrail, so a retry costs no extra requests.
"""

import re
from collections.abc import Callable
from typing import Any

from crewai.tasks.task_output import TaskOutput
from pydantic import ValidationError

from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tools.india_code import retrieve_statute

Fetch = Callable[[str, str], StatuteRetrievalResult]
LookupKey = tuple[str, str]
MIN_EXCERPT_CHARS = 20


def lookup_key(act: str, section: str | None) -> LookupKey:
    """Match Act names loosely: case, punctuation and a leading 'The' are ignored,
    so the plan's "Real Estate (...) Act, 2016" matches India Code's
    "The Real Estate (...) Act, 2016."."""
    act = re.sub(r"[^a-z0-9 ]", " ", act.lower())
    act = re.sub(r"\s+", " ", act).strip()
    act = re.sub(r"^the ", "", act)
    return act, (section or "").strip().lower()


def eligible_leads(plan: ResearchPlan) -> set[LookupKey]:
    """Plan leads that may be looked up: those with an explicit Act AND section."""
    return {lookup_key(lead.act, lead.section) for lead in plan.provision_leads if lead.section}


def _normalise(text: str) -> str:
    """Compare text ignoring whitespace, footnote markers (^1) and quote styles."""
    text = re.sub(r"\^\d+\s*", "", text)
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def find_evidence_problems(
    findings: ResearchFindings,
    plan: ResearchPlan,
    fetch: Fetch,
    shown_complete: dict[LookupKey, bool] | None = None,
) -> list[str]:
    """`shown_complete` maps each lookup shown to the researcher to whether its
    whole text was shown; when given, text_complete is checked against it."""
    problems: list[str] = []
    allowed = eligible_leads(plan)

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

    # 2. Reported retrievals must match what India Code actually returns.
    truth: dict[tuple[str, str], StatuteRetrievalResult] = {}
    for p in findings.provisions:
        label = f"{p.act_name}, s. {p.section}"
        if p.retrieval_status == "not_attempted":
            if p.text_complete:
                problems.append(f"{label}: text_complete must be false for a provision that was not retrieved.")
            continue
        if lookup_key(p.act_name, p.section) not in allowed:
            problems.append(
                f"{label}: only plan leads that give both an Act and a section may be looked up. "
                "Never choose a section number yourself; record an Act-only lead as not_attempted."
            )
            continue
        actual = fetch(p.act_name, p.section)
        truth[(p.act_name, p.section)] = actual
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
        elif shown_complete is not None:
            complete = shown_complete.get(lookup_key(p.act_name, p.section), False)
            if p.text_complete != complete:
                problems.append(
                    f"{label}: text_complete must be {str(complete).lower()}: "
                    + ("the whole section text was shown." if complete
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

        for f in q.findings:
            label = f"{q.question_id} finding citing {f.act_name}, s. {f.section}"
            actual = truth.get((f.act_name, f.section))
            if actual is None:
                problems.append(f"{label}: that section is not in provisions as looked up. Cite only sections you retrieved.")
                continue
            if actual.retrieval_status != "retrieved":
                problems.append(f"{label}: that section was not retrieved ({actual.retrieval_status}), so it cannot support a finding.")
                continue
            excerpt = _normalise(f.supporting_excerpt)
            if len(excerpt) < MIN_EXCERPT_CHARS:
                problems.append(f"{label}: supporting_excerpt is too short to be meaningful evidence.")
            elif excerpt not in _normalise(actual.text or ""):
                problems.append(
                    f"{label}: supporting_excerpt does not appear in the retrieved text. "
                    "Quote the statute verbatim; put your own wording in statement."
                )

    return problems


def parse_findings(output: TaskOutput) -> tuple[ResearchFindings | None, str | None]:
    """Get ResearchFindings from a task output.

    With tools, the agent's final answer is usually JSON *text*, and CrewAI
    only fills output.pydantic after the guardrail passes, so parse .raw here.
    """
    if isinstance(output.pydantic, ResearchFindings):
        return output.pydantic, None
    raw = (output.raw or "").strip()
    candidate = raw if raw.startswith("{") else raw[raw.find("{"): raw.rfind("}") + 1]
    try:
        return ResearchFindings.model_validate_json(candidate), None
    except ValidationError as e:
        details = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:5])
        return None, f"The output is not valid ResearchFindings JSON ({details}). Return JSON matching the schema."


def make_findings_guardrail(
    plan: ResearchPlan,
    fetch: Fetch | None = None,
    shown_complete: dict[LookupKey, bool] | None = None,
):
    """Build a guardrail bound to this plan. `fetch` is injectable for tests."""
    cache: dict[tuple[str, str], StatuteRetrievalResult] = {}
    lookup = fetch or retrieve_statute

    def cached_fetch(act: str, section: str) -> StatuteRetrievalResult:
        if (act, section) not in cache:
            cache[(act, section)] = lookup(act, section)
        return cache[(act, section)]

    def guardrail(output: TaskOutput) -> tuple[bool, Any]:
        findings, error = parse_findings(output)
        if findings is None:
            return False, error
        problems = find_evidence_problems(findings, plan, cached_fetch, shown_complete)
        if problems:
            return False, "Fix these problems in your findings:\n- " + "\n- ".join(problems)
        # Returning the model (not the raw output) makes CrewAI set output.pydantic.
        return True, findings

    return guardrail
