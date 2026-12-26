"""Query analysis task: what the Legal Query Analyst must produce."""

from crewai import Agent, Task

from src.guardrails.research_plan import research_plan_guardrail
from src.schemas.research_plan import ResearchPlan


def create_query_analysis_task(agent: Agent) -> Task:
    """Build the task. `{query}` is filled in at run time via inputs.

    description      -> the instructions the agent reads (becomes the user prompt)
    expected_output  -> a plain-language "definition of done", also in the prompt
    output_pydantic  -> the enforced JSON shape (strict response_format + Pydantic)
    guardrail        -> semantic checks; on failure the task re-runs with feedback
    """
    return Task(
        name="legal_query_analysis",
        description=(
            "Analyse the following legal query and plan the research needed to "
            "answer it. Do NOT answer the query itself.\n\n"
            "QUERY:\n{query}\n\n"
            "Steps:\n"
            "1. Jurisdiction. If the query states it, use stated_by_user. If "
            "places, currency or named statutes clearly imply it, use "
            "inferred_from_query. Otherwise set jurisdiction to 'Unknown' with "
            "basis unknown; if you still plan for a particular jurisdiction's "
            "law, record that as an explicit assumption.\n"
            "2. Facts vs assumptions. facts_provided holds only what the user "
            "actually stated, in their tense (a planned resignation is not a "
            "completed one). Everything else you take for granted goes in "
            "assumptions.\n"
            "3. Identify the distinct legal issues, each phrased as a question.\n"
            "4. List key legal concepts.\n"
            "5. Provision leads. You may suggest Acts and section numbers that "
            "could be relevant. Every suggestion is an UNVERIFIED research lead "
            "recalled from memory: set verification_status to 'unverified', "
            "rate your confidence honestly, and use section null when you know "
            "the Act but not the section. Mark origin mentioned_by_user only "
            "for Acts/sections the query itself names.\n"
            "6. Break the issues into specific research questions, link each to "
            "its issue ids, prioritise them, and name the source types needed.\n"
            "7. List information gaps that could change the answer.\n"
            "8. fact_sufficiency. Almost every query leaves something out; that alone "
            "is partially_sufficient, and research goes ahead. Use insufficient only "
            "when you cannot tell which area of law or which Acts to research, for "
            "example when neither the relationship between the parties nor what "
            "happened is stated. Ask only about facts, never about the law."
        ),
        expected_output=(
            "A research plan with jurisdiction and its basis, user-stated facts "
            "kept separate from assumptions, information gaps, legal issues, key "
            "concepts, unverified provision leads, and prioritised research "
            "questions linked to issues. No case names, citations, quotations or "
            "legal conclusions."
        ),
        agent=agent,
        output_pydantic=ResearchPlan,
        # Sent to Groq as response_format. Setting it also stops CrewAI pasting the
        # same schema into the prompt text.
        response_model=ResearchPlan,
        guardrail=research_plan_guardrail,
        guardrail_max_retries=1,
    )
