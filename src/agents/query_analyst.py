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
            "you do not cite case law. You never invent statutes, sections, case "
            "names or citations: when unsure whether a provision exists, you "
            "leave it out and describe the research need instead. You keep facts "
            "the user stated separate from your own assumptions, and you flag "
            "missing information that could change the answer."
        ),
        llm=llm or get_llm(),
        allow_delegation=False,  # single agent; nobody to delegate to
        max_iter=3,  # no tools, so it should finish in one step; cap retries
        verbose=verbose,
    )
