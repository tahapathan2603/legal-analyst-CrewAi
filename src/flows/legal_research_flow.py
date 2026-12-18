"""Legal Research Flow: query -> Query Analyst -> ResearchPlan -> Legal Researcher -> findings.

A CrewAI Flow is a class whose methods are the steps of a workflow:
  @start()               marks the first step; it runs when kickoff() is called.
  @listen(other_method)  runs after `other_method` finishes and receives its
                         return value as an argument.
  self.state             one typed object (LegalResearchState) shared by every
                         step; kickoff(inputs=...) fills it in and validates it.
kickoff() returns the return value of the last step that ran.

This flow only orchestrates. The agents, tasks, schemas, guardrails and tool
are the existing ones from Phases 2-5.

Errors: a step that fails records failed_step and error in the state, sets
status to "failed" and raises LegalResearchFlowError. CrewAI stops the flow
(later listeners do not run) and kickoff() re-raises the error. The state stays
readable on the flow object, so the caller can see what was done before the failure.
"""

from typing import Literal, NoReturn

from crewai.flow.flow import Flow, FlowState, listen, start
from crewai.llms.base_llm import BaseLLM
from pydantic import Field

from src.agents.legal_researcher import create_legal_researcher
from src.agents.query_analyst import create_query_analyst
from src.guardrails.research_findings import Fetch
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.tasks.legal_research import run_legal_research
from src.tasks.query_analysis import create_query_analysis_task
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

FlowStatus = Literal["pending", "analysing", "researching", "completed", "failed"]


class LegalResearchState(FlowState):
    """Everything the flow knows. FlowState adds a unique `id`."""

    query: str = ""
    plan: ResearchPlan | None = None
    findings: ResearchFindings | None = None
    status: FlowStatus = "pending"
    failed_step: str | None = None
    error: str | None = None
    statute_lookups: int = 0


class LegalResearchFlowError(RuntimeError):
    """A flow step failed. Details are in flow.state.failed_step / flow.state.error."""


class LegalResearchFlow(Flow[LegalResearchState]):
    # Optional injections, for offline tests. None means the real thing:
    # Groq via get_llm(), a fresh StatuteRetrievalTool, India Code for the guardrail.
    llm: BaseLLM | None = Field(default=None, exclude=True)
    statute_tool: StatuteRetrievalTool | None = Field(default=None, exclude=True)
    fetch: Fetch | None = Field(default=None, exclude=True)
    verbose_agents: bool = Field(default=False, exclude=True)

    def _fail(self, step: str, message: str, cause: Exception | None = None) -> NoReturn:
        self.state.status = "failed"
        self.state.failed_step = step
        self.state.error = message
        raise LegalResearchFlowError(f"{step}: {message}") from cause

    @start()
    def analyse_query(self) -> ResearchPlan:
        """Step 1: the Query Analyst turns the query into a validated ResearchPlan."""
        query = self.state.query.strip()
        if not query:
            self._fail("analyse_query", "No legal query was given.")

        self.state.status = "analysing"
        try:
            analyst = create_query_analyst(llm=self.llm, verbose=self.verbose_agents)
            task = create_query_analysis_task(analyst)
            task.interpolate_inputs_and_add_conversation_history({"query": query})
            plan = task.execute_sync().pydantic
        except Exception as error:  # LLM/API errors, guardrail retries exhausted
            self._fail("analyse_query", f"Query Analyst failed: {error}", error)

        if not isinstance(plan, ResearchPlan):
            self._fail("analyse_query", "Query Analyst did not return a valid ResearchPlan.")
        self.state.plan = plan
        return plan

    @listen(analyse_query)
    def research_plan(self, plan: ResearchPlan | None) -> ResearchFindings:
        """Step 2: the Legal Researcher investigates the plan with statute_retrieval."""
        if not isinstance(plan, ResearchPlan):
            self._fail("research_plan", "No valid research plan to research.")

        self.state.status = "researching"
        try:
            researcher = create_legal_researcher(
                llm=self.llm, tool=self.statute_tool, verbose=self.verbose_agents
            )
            tool = researcher.tools[0]
            try:
                run = run_legal_research(researcher, plan, fetch=self.fetch)
            finally:
                self.state.statute_lookups = tool.current_usage_count
        except Exception as error:  # LLM/API errors, guardrail retries exhausted
            self._fail("research_plan", f"Legal Researcher failed: {error}", error)

        if not isinstance(run.findings, ResearchFindings):
            self._fail("research_plan", "Legal Researcher did not return valid ResearchFindings.")
        self.state.findings = run.findings
        self.state.status = "completed"
        return run.findings
