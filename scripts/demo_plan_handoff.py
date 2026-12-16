"""Phase 3 demo: how a ResearchPlan becomes input to a future Legal Researcher.

No LLM calls and no agents are created. We build the exact prompt text a
researcher task would receive, using a saved plan, in two ways:

  A. Crew-style  Task(context=[analysis_task])
     CrewAI pastes the previous task's *raw JSON* into the next prompt.
  B. Flow-style  explicit inputs
     Code keeps the typed ResearchPlan and passes only selected fields.

Run from the project root:  .venv/bin/python -m scripts.demo_plan_handoff
"""

from pathlib import Path

from crewai import Task
from crewai.agent.utils import format_task_with_context
from crewai.tasks.task_output import TaskOutput
from crewai.utilities.formatter import aggregate_raw_outputs_from_tasks

from src.schemas.research_plan import ResearchPlan

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/research_plan_flat_delay.json"


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main() -> None:
    # 0. A plan as the analyst would return it (saved earlier as JSON).
    plan = ResearchPlan.model_validate_json(FIXTURE.read_text())
    print(f"Loaded ResearchPlan: {len(plan.legal_issues)} issues, "
          f"{len(plan.research_questions)} questions, {len(plan.provision_leads)} leads")

    # Stand-in for the analysis task after it has run: CrewAI stores the
    # result on task.output, with .raw (JSON text) and .pydantic (object).
    analysis_task = Task(
        description="(legal query analysis)", expected_output="ResearchPlan",
        output_pydantic=ResearchPlan,
    )
    analysis_task.output = TaskOutput(
        description=analysis_task.description, raw=plan.model_dump_json(indent=2),
        pydantic=plan, agent="Legal Query Analyst",
    )

    # ---- A. Crew-style: context=[analysis_task] ---------------------------
    researcher_task_a = Task(
        description="Find authoritative sources that answer the research questions in the plan.",
        expected_output="A list of sources with URLs and relevant passages.",
        context=[analysis_task],
    )
    context_text = aggregate_raw_outputs_from_tasks(researcher_task_a.context)
    prompt_a = format_task_with_context(researcher_task_a.prompt(), context_text)

    banner("A. Crew-style: the researcher's prompt (context = analyst's raw JSON)")
    print(prompt_a[:1200] + ("\n... [truncated]" if len(prompt_a) > 1200 else ""))
    print(f"\n[prompt length: {len(prompt_a)} chars]")

    # ---- B. Flow-style: typed object -> selected fields -> inputs ---------
    inputs = {
        "jurisdiction": f"{plan.jurisdiction} ({plan.jurisdiction_basis})",
        "research_questions": "\n".join(
            f"- {q.question_id} [{q.priority}] {q.question} (sources: {', '.join(q.source_types)})"
            for q in sorted(plan.research_questions, key=lambda q: ("high", "medium", "low").index(q.priority))
        ),
        "provision_leads": "\n".join(
            f"- {lead.reference} [UNVERIFIED, confidence {lead.confidence}]: {lead.reason}"
            for lead in plan.provision_leads
        ),
    }
    researcher_task_b = Task(
        description=(
            "Jurisdiction: {jurisdiction}\n\n"
            "Answer these research questions with authoritative sources:\n{research_questions}\n\n"
            "Unverified statutory leads to check first (they may be wrong):\n{provision_leads}"
        ),
        expected_output="A list of sources with URLs and relevant passages.",
    )
    researcher_task_b.interpolate_inputs_and_add_conversation_history(inputs)

    banner("B. Flow-style: the researcher's prompt (only the fields it needs)")
    print(researcher_task_b.prompt())
    print(f"\n[prompt length: {len(researcher_task_b.prompt())} chars]")

    banner("Typed access survives only in code, not inside the prompt")
    high = [q.question_id for q in plan.research_questions if q.priority == "high"]
    print(f"plan.research_questions -> high priority: {high}")
    print(f"plan.provision_leads[0].verification_status -> {plan.provision_leads[0].verification_status!r}")


if __name__ == "__main__":
    main()
