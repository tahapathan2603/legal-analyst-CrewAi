"""CrewAI tool: retrieve one section of a central Indian Act from India Code.

This file is only the CrewAI-facing wrapper. All retrieval logic lives in
src/tools/india_code.py, which has no CrewAI dependency.

What an agent sees: `name`, `description` and the JSON schema of `args_schema`.
What happens on a call: BaseTool.run() validates the arguments against
args_schema, then calls _run(). Because result_schema is set, CrewAI serialises
the returned StatuteRetrievalResult to JSON before handing it to the agent.
"""

from typing import Any

import httpx
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from src.schemas.statute import StatuteRetrievalInput, StatuteRetrievalResult
from src.tools.india_code import retrieve_statute


def _cache_only_retrieved(_args: Any = None, result: Any = None) -> bool:
    """Cache successful retrievals only, so a temporary outage isn't remembered."""
    if isinstance(result, StatuteRetrievalResult):
        return result.retrieval_status == "retrieved"
    return '"retrieval_status":"retrieved"' in str(result).replace(" ", "")


class StatuteRetrievalTool(BaseTool):
    name: str = "statute_retrieval"
    description: str = (
        "Retrieve the official text of ONE section of a central Indian Act from "
        "India Code (indiacode.gov.in). Give the Act's full name with its year and "
        "a section number. Returns JSON with retrieval_status, the section text, "
        "footnotes, source_url and limitations. The text is retrieved from an "
        "official source but NOT legally verified. If retrieval_status is not "
        "'retrieved', no text was obtained: report the failure and never guess "
        "or reconstruct the statutory text."
    )
    args_schema: type[BaseModel] = StatuteRetrievalInput
    result_schema: type[BaseModel] | None = StatuteRetrievalResult
    cache_function: Any = _cache_only_retrieved

    # Optional injected HTTP client (tests use a mocked one). Excluded from
    # serialisation and never shown to the agent.
    http_client: httpx.Client | None = Field(default=None, exclude=True)

    # Every result returned during the current research run, in call order, so
    # code can use the exact retrieved text and metadata instead of the agent's
    # retelling. Per-run state: call start_run() before each run.
    results: list[StatuteRetrievalResult] = Field(default_factory=list, exclude=True)

    def start_run(self) -> None:
        """Begin a new research run: forget recorded results and spent lookups.

        The instance may be reused (e.g. one tool injected into the Flow), so
        without this a run could see the previous run's results. CrewAI also
        zeroes current_usage_count when it prepares tools for a task; resetting
        it here keeps the run boundary explicit rather than relying on that.
        max_usage_count (the limit itself) is unchanged.
        """
        self.results = []
        self.reset_usage_count()

    def _run(self, act_name: str, section: str) -> StatuteRetrievalResult:
        result = retrieve_statute(act_name, section, client=self.http_client)
        self.results.append(result)
        return result
