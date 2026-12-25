"""Legal Query Analyst agent: turns a legal question into a research plan."""

from crewai import LLM, Agent

from src.config.llm import get_llm


def create_query_analyst(llm: LLM | None = None, verbose: bool = False) -> Agent:
    """Build the Legal Query Analyst.

    A factory (not a module-level instance) so that importing this module never
    contacts Groq or requires an API key, and callers/tests can pass their own LLM.
    """
    return Agent(
        role="Legal Query Analyst",
        goal=(
            "Understand a legal question, identify its jurisdiction and legal "
            "issues, and produce a precise research plan for other researchers."
        ),
        backstory=(
            "You are a meticulous legal research analyst specialising in Indian "
            "law. You plan research; you do not answer the legal question and "
            "you do not cite case law. Statutory references you recall from "
            "memory are leads for researchers to verify, never established "
            "facts, and you say how confident you are in each. You never invent "
            "case names, citations or quotations. You keep facts the user "
            "stated separate from your own assumptions, and you flag missing "
            "information that could change the answer."
        ),
        llm=llm or get_llm(),
        allow_delegation=False,  # single agent; nobody to delegate to
        max_iter=3,  # no tools, so it should finish in one step; cap retries
        max_retry_limit=0,  # failed requests are retried by src/config/llm_errors.py, not by CrewAI
        verbose=verbose,
    )
