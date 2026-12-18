"""Legal research in two tasks, both run by the same Legal Researcher agent.

Task 1, retrieval: WITH the statute_retrieval tool and WITHOUT output_pydantic.
    The researcher looks up the plan's leads and writes a plain-text retrieval
    report (status, source metadata and text of every lookup).
Task 2, findings: with NO tools and WITH output_pydantic=ResearchFindings.
    The researcher turns the report into structured findings; the evidence
    guardrail checks them against India Code.

Why two tasks: in CrewAI 1.15.52 a task with output_pydantic adds "Format your
final answer according to the following OpenAPI schema" to the prompt, but
while the agent has tools the executor does not send that schema to the LLM as
response_format. gpt-oss on Groq then tried to deliver its JSON as a call to a
nonexistent "JSON" tool, which Groq rejects. Splitting the work means no
request ever carries both tools and a schema.

The plan is passed explicitly and as typed data: research_inputs_from_plan()
selects the fields the researcher needs and renders them as text. Task 1's
report reaches Task 2 through CrewAI's own context mechanism
(execute_sync(context=...)), which a Crew would do with context=[task1].
"""

from contextlib import contextmanager
from typing import Iterator, NamedTuple

from crewai import Agent, Task
from crewai.tasks.task_output import TaskOutput

from src.agents.legal_researcher import AGENT_TEXT_LIMIT, MAX_RETRIEVALS
from src.guardrails.research_findings import Fetch, make_findings_guardrail
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan

_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

_PLAN_SECTION = (
    "ORIGINAL QUERY:\n{original_query}\n\n"
    "JURISDICTION: {jurisdiction}\n\n"
    "LEGAL ISSUES:\n{legal_issues}\n\n"
    "RESEARCH QUESTIONS (highest priority first):\n{research_questions}\n\n"
    "UNVERIFIED PROVISION LEADS from the query analyst (recalled from "
    "memory; they may be wrong):\n{provision_leads}\n\n"
)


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


def create_retrieval_task(agent: Agent, plan: ResearchPlan) -> Task:
    """Task 1: retrieve statutory text. Tools yes, structured output no."""
    task = Task(
        name="legal_retrieval",
        description=(
            "Retrieve the statutory text needed for this research plan using the "
            "statute_retrieval tool. Do NOT answer the research questions yet.\n\n"
            + _PLAN_SECTION
            + "How to work:\n"
            "1. Choose the leads that matter for the research questions and call "
            "statute_retrieval for each, using the act_name and section as given. "
            "The tool covers central Acts only, needs the Act's exact title with "
            "its year, and needs a section number. You may make at most "
            f"{MAX_RETRIEVALS} calls, so pick the leads most likely to answer the "
            "high-priority questions.\n"
            "2. If a lookup fails, report the failure. Never supply the text yourself.\n"
            "3. Then write a plain-text RETRIEVAL REPORT (not JSON). For every "
            "lookup give: act_name, section, retrieval_status, source_url, "
            "section_title, and the text exactly as the tool returned it "
            f"(long sections are cut after {AGENT_TEXT_LIMIT} characters; keep the "
            "TRUNCATED marker). Then list each lead you did not look up, with the reason."
        ),
        expected_output=(
            "A plain-text retrieval report: every lookup with its retrieval_status, "
            "source_url, section_title and the retrieved text copied exactly; then "
            "the leads not looked up, with reasons. No analysis, no JSON."
        ),
        agent=agent,
    )
    task.interpolate_inputs_and_add_conversation_history(research_inputs_from_plan(plan))
    return task


def create_findings_task(agent: Agent, plan: ResearchPlan, fetch: Fetch | None = None) -> Task:
    """Task 2: structured findings from the retrieval report. No tools.

    `fetch` is injectable for offline tests (the guardrail's ground truth).
    """
    task = Task(
        name="legal_findings",
        description=(
            "Write research findings for this plan using ONLY the retrieval report "
            "given in the context below. You have no tools in this step and cannot "
            "retrieve anything else.\n\n"
            + _PLAN_SECTION
            + "How to work:\n"
            "1. Record every lookup from the report in provisions, copying "
            "retrieval_status, source_url and section_title exactly. Record leads "
            "that were not looked up (or have no section) as not_attempted with a reason.\n"
            "2. For each research question, use ONLY retrieved text as evidence. "
            "Each finding pairs your interpretation (statement) with an exact "
            "verbatim quote (supporting_excerpt) from the retrieved section: one "
            "unbroken passage, copied exactly, never shortened with '...'.\n"
            "3. Mark a question unanswered (with a reason) when retrieved statutes "
            "cannot answer it, e.g. it needs case law, rules or facts you do not have. "
            "Mark it partially_answered when the statute covers only part of it.\n"
            "4. Retrieved text is not legally verified, and its current validity or "
            "applicability to the user is not established: say so in limitations."
        ),
        expected_output=(
            "Research findings: one result per research question (answered, "
            "partially answered or unanswered), each finding backed by a verbatim "
            "quote from retrieved statutory text; every provision looked up with its "
            "retrieval status and source URL; and limitations. No case law, no "
            "statutory text from memory, nothing described as verified."
        ),
        agent=agent,
        output_pydantic=ResearchFindings,
        guardrail=make_findings_guardrail(plan, fetch),
        guardrail_max_retries=2,
    )
    task.tools = []  # Task.check_tools copied the agent's tools in; take them out
    task.interpolate_inputs_and_add_conversation_history(research_inputs_from_plan(plan))
    return task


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


class ResearchRun(NamedTuple):
    retrieval_task: Task
    retrieval: TaskOutput
    findings_task: Task
    findings: ResearchFindings


def run_legal_research(agent: Agent, plan: ResearchPlan, fetch: Fetch | None = None) -> ResearchRun:
    """Run Task 1 (retrieve) then Task 2 (structure) with the same agent."""
    retrieval_task = create_retrieval_task(agent, plan)
    retrieval = retrieval_task.execute_sync()

    findings_task = create_findings_task(agent, plan, fetch)
    with _without_tools(agent):
        output = findings_task.execute_sync(context=retrieval.raw)
    return ResearchRun(retrieval_task, retrieval, findings_task, output.pydantic)
