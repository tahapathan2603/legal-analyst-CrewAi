"""Legal research in two tasks, both run by the same Legal Researcher agent.

Task 1, retrieval: WITH the statute_retrieval tool and WITHOUT a schema.
    The researcher looks up plan leads that give an Act AND a section, and
    writes brief notes. The tool records every result it returns.
Task 2, findings: with NO tools and WITH the ResearchFindings schema.
    Its input is built by code from the tool's recorded results (not from the
    agent's retelling): only the query, issues, questions and the retrieved
    material. The evidence guardrail checks the findings against India Code.

Why two tasks: in CrewAI 1.15.52 a task with output_pydantic adds the schema
to the prompt, but while the agent has tools the executor does not send it as
response_format. gpt-oss on Groq then called a nonexistent "JSON" tool.

Token budget (Groq free tier: 8,000 tokens per request): Task 2 uses
response_model, so CrewAI sends the schema once (as response_format) instead
of also pasting it into the prompt; statutory text shares a fixed budget;
and the material sits in the task description, so a guardrail retry (which
replaces the context with the previous answer) still sees the statutes.
"""

from contextlib import contextmanager
from typing import Iterator, NamedTuple

from crewai import Agent, Task
from crewai.tasks.task_output import TaskOutput

from src.agents.legal_researcher import AGENT_TEXT_LIMIT, MAX_RETRIEVALS
from src.guardrails.research_findings import (
    Fetch,
    LookupKey,
    eligible_leads,
    lookup_key,
    make_findings_guardrail,
)
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.statute import StatuteRetrievalResult
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# Characters of statutory text shown to Task 2, shared by all retrieved sections.
# Measured on the Phase 6 failure (5 sections, ICA s.73 alone 9,541 chars):
# Groq counts roughly 1 token per 3 characters of this material.
TEXT_BUDGET_CHARS = 6000
NOTES_LIMIT_CHARS = 600  # Task 1's notes passed to Task 2 (reasons for skipping leads)


def research_inputs_from_plan(plan: ResearchPlan) -> dict[str, str]:
    issues = "\n".join(f"- {i.issue_id}: {i.issue}" for i in plan.legal_issues)
    questions = "\n".join(
        f"- {q.question_id} [{q.priority}] (issues {', '.join(q.related_issue_ids)}): {q.question}"
        for q in sorted(plan.research_questions, key=lambda q: _PRIORITY_ORDER[q.priority])
    )
    leads = "\n".join(
        f"- act_name: {lead.act} | section: {lead.section or 'none given'} | "
        f"UNVERIFIED, {lead.origin}, confidence {lead.confidence} | {lead.reason}"
        for lead in plan.provision_leads
    ) or "- (none)"
    return {
        "original_query": plan.original_query,
        "jurisdiction": f"{plan.jurisdiction} ({plan.jurisdiction_basis})",
        "legal_issues": issues,
        "research_questions": questions,
        "provision_leads": leads,
    }


# --- Task 1: retrieval -------------------------------------------------------------

def create_retrieval_task(agent: Agent, plan: ResearchPlan) -> Task:
    """Task 1: retrieve statutory text. Tools yes, structured output no."""
    task = Task(
        name="legal_retrieval",
        description=(
            "Retrieve the statutory text needed for this research plan using the "
            "statute_retrieval tool. Do NOT answer the research questions yet.\n\n"
            "ORIGINAL QUERY:\n{original_query}\n\n"
            "JURISDICTION: {jurisdiction}\n\n"
            "LEGAL ISSUES:\n{legal_issues}\n\n"
            "RESEARCH QUESTIONS (highest priority first):\n{research_questions}\n\n"
            "UNVERIFIED PROVISION LEADS from the query analyst (recalled from "
            "memory; they may be wrong):\n{provision_leads}\n\n"
            "How to work:\n"
            "1. Look up ONLY leads that give both an act_name and a section, using "
            "them exactly as given. A lead with 'section: none given' must NOT be "
            "looked up: never choose or guess a section number yourself.\n"
            f"2. You may make at most {MAX_RETRIEVALS} calls, so pick the leads most "
            "likely to answer the high-priority questions. The tool covers central "
            "Acts only and needs the Act's exact title with its year.\n"
            "3. If a lookup fails, report the failure. Never supply the text yourself.\n"
            "4. Then write brief plain-text notes (not JSON, no statutory text): one "
            "line per lead saying whether you looked it up and, if not, why. Code "
            "passes the exact retrieved text to the next step, so do not copy it."
        ),
        expected_output=(
            "Brief plain-text notes, one line per lead: looked up (with its "
            "retrieval_status) or not looked up (with the reason). No statutory text, no JSON."
        ),
        agent=agent,
    )
    task.interpolate_inputs_and_add_conversation_history(research_inputs_from_plan(plan))
    return task


# --- Task 2 input: retrieved material, built by code -----------------------------

def allocate_text_budget(lengths: list[int], budget: int) -> list[int]:
    """Share `budget` characters fairly: short sections are shown in full, and
    what they leave over goes to the longer ones."""
    allocation = [0] * len(lengths)
    remaining = budget
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for position, i in enumerate(order):
        share = remaining // (len(lengths) - position)
        allocation[i] = min(lengths[i], share)
        remaining -= allocation[i]
    return allocation


def cut_text(text: str, limit: int) -> tuple[str, bool]:
    """Return (text to show, whether it is complete). Cuts at a line break where
    possible, so a clause or illustration is not chopped mid-sentence."""
    if len(text) <= limit:
        return text, True
    cut = text[:limit]
    line_break = cut.rfind("\n")
    if line_break > limit * 0.6:
        cut = cut[:line_break]
    return cut.rstrip(), False


def build_retrieved_material(
    plan: ResearchPlan,
    results: list[StatuteRetrievalResult],
    notes: str = "",
    text_budget: int = TEXT_BUDGET_CHARS,
) -> tuple[str, dict[LookupKey, bool]]:
    """Render the tool's real results for Task 2.

    Returns the material and, per lookup, whether its whole text was shown
    (the guardrail checks the findings' text_complete against this).
    """
    allowed = eligible_leads(plan)
    used: dict[LookupKey, StatuteRetrievalResult] = {}
    ignored: list[StatuteRetrievalResult] = []
    for r in results:
        key = lookup_key(r.requested_act, r.requested_section)
        if key not in allowed:
            ignored.append(r)
        else:
            used.setdefault(key, r)  # first result per lookup

    retrieved = [r for r in used.values() if r.retrieval_status == "retrieved" and r.text]
    limits = dict(zip(map(id, retrieved), allocate_text_budget([len(r.text) for r in retrieved], text_budget)))

    blocks: list[str] = []
    shown_complete: dict[LookupKey, bool] = {}
    for n, (key, r) in enumerate(used.items(), start=1):
        header = (
            f"[{n}] act_name: {r.requested_act} | section: {r.requested_section} | "
            f"retrieval_status: {r.retrieval_status}"
        )
        if id(r) not in limits:
            shown_complete[key] = False
            blocks.append(f"{header} | text_complete: false\nmessage: {r.message}\nNo text was retrieved.")
            continue
        shown, complete = cut_text(r.text, limits[id(r)])
        shown_complete[key] = complete
        lines = [
            f"{header} | text_complete: {str(complete).lower()}",
            f"India Code title: {r.act_name} | section_title: {r.section_title}",
            f"source_url: {r.source_url}",
            "footnotes (amendment notes): " + (" | ".join(r.footnotes) if r.footnotes else "none"),
            "text:",
            shown,
        ]
        if not complete:
            lines.append(
                f"[INCOMPLETE TEXT: only the first {len(shown)} of {len(r.text)} characters of "
                "this section are shown. The rest (not shown) may contain further provisos, "
                "explanations or illustrations. Do not treat this as the complete section or "
                f"say what the rest provides; the full text is at {r.source_url}]"
            )
        blocks.append("\n".join(lines))

    not_looked_up = []
    looked_up = set(used)
    for lead in plan.provision_leads:
        if not lead.section:
            not_looked_up.append(
                f"- act_name: {lead.act} | section: none given | the plan gives no section "
                "number and the tool needs one, so no search was done."
            )
        elif lookup_key(lead.act, lead.section) not in looked_up:
            not_looked_up.append(
                f"- act_name: {lead.act} | section: {lead.section} | not looked up during retrieval."
            )

    parts = ["RETRIEVED PROVISIONS (exact tool results):", "\n\n".join(blocks) or "(none)"]
    parts += ["", "PLAN LEADS NOT LOOKED UP (record each as not_attempted):", "\n".join(not_looked_up) or "(none)"]
    if ignored:
        parts += ["", "IGNORED LOOKUPS (not plan leads with a section; do not report or use them):"]
        parts += [f"- {r.requested_act}, s. {r.requested_section}" for r in ignored]
    if notes.strip():
        parts += ["", "RESEARCHER'S RETRIEVAL NOTES (context only, not evidence):", notes.strip()[:NOTES_LIMIT_CHARS]]
    return "\n".join(parts), shown_complete


# --- Task 2: findings --------------------------------------------------------------

def create_findings_task(
    agent: Agent,
    plan: ResearchPlan,
    results: list[StatuteRetrievalResult],
    notes: str = "",
    fetch: Fetch | None = None,
    text_budget: int = TEXT_BUDGET_CHARS,
) -> Task:
    """Task 2: structured findings from the retrieved material. No tools.

    `fetch` is injectable for offline tests (the guardrail's ground truth).
    """
    material, shown_complete = build_retrieved_material(plan, results, notes, text_budget)
    task = Task(
        name="legal_findings",
        description=(
            "Write research findings using ONLY the retrieved material below. You have "
            "no tools in this step and cannot retrieve anything else.\n\n"
            "ORIGINAL QUERY:\n{original_query}\n\n"
            "LEGAL ISSUES:\n{legal_issues}\n\n"
            "RESEARCH QUESTIONS:\n{research_questions}\n\n"
            "{retrieved_material}\n\n"
            "How to work:\n"
            "1. provisions: record every entry under RETRIEVED PROVISIONS, copying "
            "act_name, section, retrieval_status, source_url, section_title and "
            "text_complete exactly; and every entry under PLAN LEADS NOT LOOKED UP as "
            "not_attempted (text_complete false, source_url and section_title null), "
            "with the reason in note. Report nothing else as looked up.\n"
            "2. findings: use ONLY retrieved text. Each finding pairs your "
            "interpretation (statement) with the shortest unbroken verbatim quote "
            "(supporting_excerpt) that supports it, copied exactly, never shortened "
            "with '...'.\n"
            "3. status rules for each research question:\n"
            "   - answered: the retrieved text answers it fully; unanswered_reason null.\n"
            "   - partially_answered: findings AND unanswered_reason are both required; "
            "the reason says which part is not answered and why.\n"
            "   - unanswered: no findings; unanswered_reason required.\n"
            "4. If a section is marked INCOMPLETE, never describe what its unseen part "
            "says, and note in limitations that only part of it was reviewed.\n"
            "5. limitations: the text is not legally verified, and its current validity "
            "or applicability to the user is not established."
        ),
        expected_output=(
            "Research findings: one result per research question, each finding backed "
            "by a verbatim quote from retrieved statutory text; every provision with its "
            "retrieval status, source URL and text_complete; and limitations."
        ),
        agent=agent,
        output_pydantic=ResearchFindings,
        # Sent to Groq as response_format. Setting it also stops CrewAI pasting the
        # same schema into the prompt text (~1,600 tokens) for output_pydantic.
        response_model=ResearchFindings,
        guardrail=make_findings_guardrail(plan, fetch, shown_complete),
        guardrail_max_retries=2,
    )
    task.tools = []  # Task.check_tools copied the agent's tools in; take them out
    inputs = research_inputs_from_plan(plan) | {"retrieved_material": material}
    task.interpolate_inputs_and_add_conversation_history(inputs)
    return task


# --- Running both ------------------------------------------------------------------

@contextmanager
def _without_tools(agent: Agent) -> Iterator[None]:
    """Hide the agent's tools for the duration of one task.

    CrewAI treats an empty tool list as "unset" and falls back to agent.tools
    (Task._execute_core and agent.utils.prepare_tools both use `tools or
    agent.tools`), so the agent itself must have no tools while Task 2 runs.
    """
    saved = agent.tools
    agent.tools = []
    try:
        yield
    finally:
        agent.tools = saved


def is_request_too_large(error: BaseException) -> bool:
    """Groq's HTTP 413: one request is bigger than the tokens-per-minute limit.
    Sending the same request again can never succeed."""
    current: BaseException | None = error
    while current is not None:
        if getattr(current, "status_code", None) == 413 or "request too large" in str(current).lower():
            return True
        current = current.__cause__ or current.__context__
    return False


class ResearchRun(NamedTuple):
    retrieval_task: Task
    retrieval: TaskOutput
    findings_task: Task
    findings: ResearchFindings
    text_budget: int  # statutory text characters Task 2 was given


def run_legal_research(agent: Agent, plan: ResearchPlan, fetch: Fetch | None = None) -> ResearchRun:
    """Run Task 1 (retrieve) then Task 2 (structure) with the same agent.

    If Task 2 is rejected as too large, it is rebuilt once with half the
    statutory text (clearly marked INCOMPLETE) instead of being re-sent unchanged.
    """
    tool = next(t for t in agent.tools if isinstance(t, StatuteRetrievalTool))
    tool.start_run()  # a reused tool must not carry results or lookups between runs
    retrieval_task = create_retrieval_task(agent, plan)
    retrieval = retrieval_task.execute_sync()

    budget = TEXT_BUDGET_CHARS
    with _without_tools(agent):
        findings_task = create_findings_task(agent, plan, tool.results, retrieval.raw, fetch, budget)
        try:
            output = findings_task.execute_sync()
        except Exception as error:
            if not is_request_too_large(error):
                raise
            budget //= 2
            findings_task = create_findings_task(agent, plan, tool.results, retrieval.raw, fetch, budget)
            output = findings_task.execute_sync()  # a second 413 propagates
    return ResearchRun(retrieval_task, retrieval, findings_task, output.pydantic, budget)
