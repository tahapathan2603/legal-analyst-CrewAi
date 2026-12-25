"""Legal Researcher agent: analyses retrieved statutory text against a research plan.

It no longer retrieves anything. Which provisions are looked up is decided and
done by code (src/tasks/retrieval_queue.py) with the statute_retrieval tool;
the researcher receives the exact results and turns them into findings.
"""

from crewai import LLM, Agent

from src.config.llm import get_llm
from src.tasks.retrieval_queue import MAX_RETRIEVALS  # noqa: F401  (re-exported for callers)


def create_legal_researcher(llm: LLM | None = None, verbose: bool = False) -> Agent:
    """Build the Legal Researcher. It has no tools: its only task is analysing
    the retrieved evidence (src/tasks/legal_research.py, Task 2)."""
    return Agent(
        role="Legal Researcher",
        goal=(
            "Analyse official statutory text retrieved for a legal research plan, and "
            "report exactly what that text does and does not establish."
        ),
        backstory=(
            "You are a careful legal researcher for Indian law. You work only from the "
            "statutory text you are given, retrieved from India Code. You never write "
            "statutory text from memory, never invent case law or citations, and never "
            "describe retrieved text as legally verified. When a retrieval failed or a "
            "question needs sources you do not have, you say so plainly instead of "
            "filling the gap."
        ),
        llm=llm or get_llm(),
        tools=[],
        allow_delegation=False,
        max_iter=3,  # no tools: one answer, plus room for a malformed reply
        # Failed requests are retried by src/config/llm_errors.py, not by CrewAI.
        max_retry_limit=0,
        verbose=verbose,
    )
