"""Query analysis task: what the Legal Query Analyst must produce."""

from crewai import Agent, Task

from src.schemas.research_plan import ResearchPlan


def create_query_analysis_task(agent: Agent) -> Task:
    """Build the task. `{query}` is filled in at run time via inputs."""
    return Task(
        name="legal_query_analysis",
        description=(
            "Analyse the following legal query and plan the research needed to "
            "answer it. Do NOT answer the query itself.\n\n"
            "QUERY:\n{query}\n\n"
            "Steps:\n"
            "1. Determine the jurisdiction. Default to India only if the query "
            "gives reason to; say whether it was stated or inferred.\n"
            "2. List facts the user explicitly stated, separately from any "
            "assumptions you make.\n"
            "3. Identify the distinct legal issues, each phrased as a question.\n"
            "4. List key legal concepts and candidate statutory provisions to "
            "verify. Mark each provision as mentioned_by_user or "
            "analyst_suggestion. Include a provision only if you are confident "
            "it exists; otherwise describe the research need in a question.\n"
            "5. Break the issues into specific research questions, link each to "
            "its issue ids, prioritise them, and name the source types needed.\n"
            "6. List information gaps that could change the answer."
        ),
        expected_output=(
            "A research plan: jurisdiction, facts, assumptions, information gaps, "
            "legal issues, key concepts, candidate provisions and prioritised "
            "research questions. No case names, citations or legal conclusions."
        ),
        agent=agent,
        output_pydantic=ResearchPlan,
    )
