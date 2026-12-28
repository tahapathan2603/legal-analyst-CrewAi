"""Legal Research Flow: query -> plan -> choice of sections -> findings.

Steps:
  analyse_query        Query Analyst (LLM) turns the query into a ResearchPlan.
  check_facts          Router, code only: "research", or "clarify" when there is too
                       little to tell which law to research (src/tasks/fact_check.py).
  ask_for_facts        The "clarify" branch: returns the questions to ask the user and
                       ends the run. Nothing is searched, retrieved or analysed. Run
                       again with inputs clarifications="..." (added facts) or
                       proceed_without_clarification=True.
  choose_sections      Loads the plan's Acts whole; the model chooses sections from their
                       contents lists and code reads them (src/tasks/section_picker.py).
                       If the model cannot choose, code does, by shared words, and the
                       report says so.
  research_plan        Legal Researcher (LLM): analyses the text that was read and
                       cites passages of it by id (no tools); code inserts the quotes
                       and reviews every finding (src/guardrails/findings_review.py).

A CrewAI Flow is a class whose methods are the steps of a workflow:
  @start()               marks the first step; it runs when kickoff() is called.
  @listen(other_method)  runs after `other_method` finishes and receives its
                         return value as an argument.
  @router(other_method)  like @listen, but its return value is a label: the steps
                         that listen to that label run next.
  self.state             one typed object (LegalResearchState) shared by every
                         step; kickoff(inputs=...) fills it in and validates it.
kickoff() returns the return value of the last step that ran.

This flow only orchestrates: the work is in src/tasks/, src/legislation/ and src/guardrails/.

Errors: a step that fails records failed_step, error and a FailureReport (what kind of
failure, whether trying later can help, every request made, what was already done) in
the state, sets status to "failed" and raises LegalResearchFlowError. CrewAI stops the flow
(later listeners do not run) and kickoff() re-raises the error. The state stays
readable on the flow object, so the caller can see what was done before the failure.
"""

from typing import Literal, NoReturn

from crewai.flow.flow import Flow, FlowState, listen, router, start
from crewai.llms.base_llm import BaseLLM
from pydantic import Field

from src.agents.legal_researcher import create_legal_researcher
from src.agents.query_analyst import create_query_analyst
from src.config.llm_errors import RETRYABLE, LLMCallBudget, LLMFailure, LLMStopped, explain, redact
from src.schemas.diagnostics import FindingsAttempt
from src.schemas.failure import FailureReport
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.tasks import section_picker
from src.tasks.fact_check import ClarificationRequest, FactDecision, clarification, decide_facts, fact_limitations, with_added_facts
from src.tasks.legal_research import FindingsRejectedError, run_legal_research
from src.tasks.query_analysis import create_query_analysis_task
from src.legislation.registry import saved_registry
from src.legislation.resolver import ResolvedAct, resolve_plan_acts
from src.legislation.store import ActStore
from src.schemas.statute import cite
from src.tools.india_code_index import IndiaCodeIndex

FlowStatus = Literal["pending", "analysing", "needs_clarification", "choosing", "researching", "completed", "failed"]


class LegalResearchState(FlowState):
    """Everything the flow knows. FlowState adds a unique `id`."""

    query: str = ""
    clarifications: str = ""  # facts the user added after being asked
    proceed_without_clarification: bool = False
    facts: FactDecision | None = None  # is there enough to research? decided by code
    clarification: ClarificationRequest | None = None  # set when the run stopped to ask
    plan: ResearchPlan | None = None
    resolved_acts: list[ResolvedAct] = []  # what each Act name of the plan was matched to
    retrieval: RetrievalRun | None = None  # what was offered, chosen, read and left out
    # Development diagnostics for Task 2 (one record per request), kept apart from
    # the findings and preserved when the step fails.
    findings_diagnostics: list[FindingsAttempt] = []
    findings: ResearchFindings | None = None
    status: FlowStatus = "pending"
    failed_step: str | None = None
    error: str | None = None
    failure: FailureReport | None = None
    statute_lookups: int = 0


class LegalResearchFlowError(RuntimeError):
    """A flow step failed. Details are in flow.state.failed_step / flow.state.error."""


class LegalResearchFlow(Flow[LegalResearchState]):
    # Optional injections, for offline tests. None means the real thing:
    # Groq via get_llm(), the Acts from India Code (or their saved copies).
    llm: BaseLLM | None = Field(default=None, exclude=True)
    store: ActStore | None = Field(default=None, exclude=True)
    index: IndiaCodeIndex | None = Field(default=None, exclude=True)  # which Act replaced a repealed one
    verbose_agents: bool = Field(default=False, exclude=True)
    calls: LLMCallBudget = Field(default_factory=LLMCallBudget, exclude=True)  # one budget for the whole run

    def _fail(self, step: str, message: str, cause: Exception | None = None) -> NoReturn:
        self.state.status = "failed"
        self.state.failed_step = step
        self.state.error = redact(message)
        self.state.failure = self._failure_report(step, message, cause)
        raise LegalResearchFlowError(f"{step}: {message}") from cause

    def _failure_report(self, step: str, message: str, cause: Exception | None) -> FailureReport:
        state = self.state
        if isinstance(cause, LLMStopped):
            failure = cause.failure
        elif isinstance(cause, FindingsRejectedError):
            failure = LLMFailure(cause.kind, None, None, redact(str(cause)))
        else:  # not a model request: a missing input or a defect in this program
            failure = LLMFailure("other", None, None, redact(str(cause or message))[:600])
        explanation = (explain(failure) if failure.kind != "other" or isinstance(cause, LLMStopped)
                       else "The step stopped because of an error in the program or its input.")
        return FailureReport(
            kind=failure.kind, step=step, explanation=explanation, original_error=failure.message,
            can_retry_later=failure.kind in RETRYABLE | {"quota_exhausted"}, retry_after_seconds=failure.retry_after,
            calls=list(self.calls.calls),
            completed_steps=[name for name, done in (("analyse_query", state.plan), ("choose_sections", state.retrieval)) if done is not None],
            evidence_retrieved=[cite(r.act_name or r.requested_act, r.requested_section)
                                for r in (state.retrieval.results if state.retrieval else [])
                                if r.retrieval_status == "retrieved"],
        )

    @start()
    def analyse_query(self) -> ResearchPlan:
        """Step 1: the Query Analyst turns the query into a validated ResearchPlan."""
        query = self.state.query.strip()
        if not query:
            self._fail("analyse_query", "No legal query was given.")

        self.state.status = "analysing"
        self.calls = LLMCallBudget()
        query = with_added_facts(query, self.state.clarifications)
        try:
            analyst = create_query_analyst(llm=self.llm, verbose=self.verbose_agents)
            task = create_query_analysis_task(analyst)
            task.interpolate_inputs_and_add_conversation_history({"query": query})
            plan = self.calls.run("analyse_query", task.execute_sync).pydantic
        except Exception as error:  # request failures (LLMStopped), an unusable plan
            self._fail("analyse_query", f"Query Analyst failed: {error}", error)

        if not isinstance(plan, ResearchPlan):
            self._fail("analyse_query", "Query Analyst did not return a valid ResearchPlan.")
        # The model's copy of the query decides nothing: which sections the user named
        # is checked against what the user actually wrote.
        plan = plan.model_copy(update={"original_query": query})
        plan, self.state.resolved_acts = resolve_plan_acts(plan, saved_registry())
        self.state.plan = plan
        return plan

    @router(analyse_query)
    def check_facts(self) -> Literal["research", "clarify"]:
        """Stop before spending anything on research that could only be a guess."""
        self.state.facts = decide_facts(self.state.plan)
        stop = not self.state.facts.enough and not self.state.proceed_without_clarification
        return "clarify" if stop else "research"

    @listen("clarify")
    def ask_for_facts(self) -> ClarificationRequest:
        self.state.clarification = clarification(self.state.plan, self.state.facts, self.state.query)
        self.state.status = "needs_clarification"
        return self.state.clarification

    @listen("research")
    def choose_sections(self) -> RetrievalRun:
        """Step 2: sections are chosen from the Acts' own contents lists and read. An Act that
        cannot be read, or a model that cannot choose, is recorded and does not stop the run."""
        self.state.status = "choosing"
        try:
            run = section_picker.choose_sections(
                self.state.plan, self.state.resolved_acts, self.store or ActStore(), self.calls,
                llm=self.llm, replacements=(self.index or IndiaCodeIndex()).replacements)
        except Exception as error:
            self._fail("choose_sections", f"Choosing sections failed: {error}", error)
        self.state.retrieval, self.state.statute_lookups = run, run.lookups_made
        return run

    @listen(choose_sections)
    def research_plan(self, retrieval: RetrievalRun) -> ResearchFindings:
        """Step 3: the Legal Researcher analyses the statutory text that was read."""
        plan = self.state.plan
        self.state.status = "researching"
        self.state.findings_diagnostics = []
        diagnostics = self.state.findings_diagnostics  # filled in place, even if the step fails
        try:
            researcher = create_legal_researcher(llm=self.llm, verbose=self.verbose_agents)
            run = run_legal_research(researcher, plan, retrieval, diagnostics=diagnostics, calls=self.calls,
                                     limitations=fact_limitations(plan, self.state.facts))
        except Exception as error:  # request failures (LLMStopped), no usable findings
            self._fail("research_plan", f"Legal Researcher failed: {error}", error)

        self.state.findings = run.findings
        self.state.status = "completed"
        return run.findings
