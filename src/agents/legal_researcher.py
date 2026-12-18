"""Legal Researcher agent: investigates a research plan using statute retrieval."""

from crewai import LLM, Agent
from pydantic import BaseModel, field_validator

from src.config.llm import get_llm
from src.schemas.statute import RetrievalStatus
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

# Groq's free tier rejects any single request over 8,000 tokens, and every tool
# result stays in the conversation. These limits keep a full research run under
# that ceiling (measured: ICA s.73 alone is ~2,650 tokens untrimmed).
MAX_RETRIEVALS = 5
AGENT_TEXT_LIMIT = 2000  # characters of statutory text shown to the model per call


class StatuteView(BaseModel):
    """What the researcher sees from each statute_retrieval call.

    Set as the tool's result_schema: CrewAI validates the full
    StatuteRetrievalResult into this model (extra fields are dropped) before
    showing it to the agent. Code callers still get the full result.
    """

    retrieval_status: RetrievalStatus
    verification_status: str
    message: str
    act_name: str | None = None
    section_number: str | None = None
    section_title: str | None = None
    source_url: str | None = None
    text: str | None = None
    footnotes: list[str] = []

    @field_validator("text")
    @classmethod
    def truncate_long_text(cls, text: str | None) -> str | None:
        if text is None or len(text) <= AGENT_TEXT_LIMIT:
            return text
        hidden = len(text) - AGENT_TEXT_LIMIT
        return (
            text[:AGENT_TEXT_LIMIT]
            + f"\n[TRUNCATED: {hidden} more characters not shown. Quote only the text "
            "above; the full section is at source_url.]"
        )


def create_legal_researcher(
    llm: LLM | None = None, tool: StatuteRetrievalTool | None = None, verbose: bool = False
) -> Agent:
    """Build the Legal Researcher.

    tools=[...] is how an agent gets a tool: CrewAI shows the model each tool's
    name, description and argument schema, and runs the tool when the model
    asks for it. `tool` is injectable so tests can pass one with mocked HTTP;
    either way it is configured with the researcher's view and call limit.
    """
    tool = tool or StatuteRetrievalTool()
    tool.result_schema = StatuteView
    tool.max_usage_count = MAX_RETRIEVALS

    return Agent(
        role="Legal Researcher",
        goal=(
            "Investigate a legal research plan by retrieving official statutory "
            "text, and report exactly what that text does and does not establish."
        ),
        backstory=(
            "You are a careful legal researcher for Indian law. You treat every "
            "statutory reference in a research plan as an unverified lead until "
            "you have retrieved its text with the statute_retrieval tool. You "
            "never write statutory text from memory, never invent case law or "
            "citations, and never describe retrieved text as legally verified. "
            "When a retrieval fails or a question needs sources you cannot "
            "access, you say so plainly instead of filling the gap."
        ),
        llm=llm or get_llm(),
        tools=[tool],
        allow_delegation=False,
        max_iter=10,  # up to MAX_RETRIEVALS tool rounds + final answer; bounded
        # CrewAI's agent-level retry re-sends the identical request after any error
        # (default 2 retries). For Groq 413 "Request too large" that can never work,
        # and CrewAI's LLM layer already retries real 429 rate limits itself.
        # Oversized Task 2 requests are retried with less text in run_legal_research.
        max_retry_limit=0,
        verbose=verbose,
    )
