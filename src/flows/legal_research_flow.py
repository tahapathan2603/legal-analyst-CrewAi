"""Legal Research Flow: query -> plan -> choice of sections -> findings.

Steps:
  analyse_query        Query Analyst (LLM) turns the query into a ResearchPlan.
  check_facts          Router, code only: "research", or "clarify" when there is too
                       little to tell which law to research (src/tasks/fact_check.py).
  ask_for_facts        The "clarify" branch: returns the questions to ask the user and
                       ends the run. Nothing is searched, retrieved or analysed. Run
                       again with inputs clarifications="..." (added facts) or
                       proceed_without_clarification=True.
  choose_sections      Router. Loads the plan's Acts whole; the model chooses sections from
                       their contents lists (src/tasks/section_picker.py) and code reads
                       them: "picked". If that is not possible: "search", the two steps
                       below, and the report says so.
  discover_provisions  The "search" branch. Code only: India Code search finds sections of the Acts
                       in the plan (src/tasks/provision_discovery.py). Never stops
                       the flow: failures are recorded and research carries on.
  retrieve_provisions  Code only: builds the lookup queue (sections the user named,
                       then discovered and analyst-suggested candidates;
                       deduplicated; max five) and runs
                       it through the statute_retrieval tool
                       (src/tasks/retrieval_queue.py). Failed lookups are recorded.
  research_plan        Legal Researcher (LLM): analyses the retrieved text and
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

This flow only orchestrates. The agents, tasks, schemas, guardrails and tool
are the existing ones from Phases 2-5; discovery and retrieval are Phase 7 code steps.

Errors: a step that fails records failed_step, error and a FailureReport (what kind of
failure, whether trying later can help, every request made, what was already done) in
the state, sets status to "failed" and raises LegalResearchFlowError. CrewAI stops the flow
(later listeners do not run) and kickoff() re-raises the error. The state stays
readable on the flow object, so the caller can see what was done before the failure.
"""

from typing import Literal, NoReturn

from crewai.flow.flow import Flow, FlowState, listen, or_, router, start
from crewai.llms.base_llm import BaseLLM
from pydantic import Field

from src.agents.legal_researcher import create_legal_researcher
from src.agents.query_analyst import create_query_analyst
from src.config.llm_errors import EXPLANATIONS, RETRYABLE, LLMCallBudget, LLMFailure, LLMStopped, redact
from src.schemas.diagnostics import FindingsAttempt, SectionCheck
from src.schemas.discovery import PlanDiscovery
from src.schemas.failure import FailureReport
from src.schemas.research_findings import ResearchFindings
from src.schemas.research_plan import ResearchPlan
from src.schemas.retrieval import RetrievalRun
from src.tasks.fact_check import ClarificationRequest, FactDecision, clarification, decide_facts, fact_limitations, with_added_facts
from src.tasks.legal_research import FindingsRejectedError, run_legal_research
from src.tasks.provision_discovery import Discover, discover_for_plan
from src.tasks.retrieval_queue import retrieve_for_plan
from src.tasks.section_check import check_suggested_sections
from src.tasks.section_picker import create_picker_llm, load_contents, pick_sections, picked_retrieval
from src.tasks.query_analysis import create_query_analysis_task
from src.legislation.registry import saved_registry
from src.legislation.resolver import ResolvedAct, resolve_plan_acts
from src.legislation.store import ActStore
from src.schemas.statute import cite
from src.tools.india_code_index import IndiaCodeIndex
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

FlowStatus = Literal["pending", "analysing", "needs_clarification", "choosing", "discovering", "retrieving", "researching",
                     "completed", "failed"]


class LegalResearchState(FlowState):
    """Everything the flow knows. FlowState adds a unique `id`."""

    query: str = ""
    clarifications: str = ""  # facts the user added after being asked
    proceed_without_clarification: bool = False
    facts: FactDecision | None = None  # is there enough to research? decided by code
    clarification: ClarificationRequest | None = None  # set when the run stopped to ask
    plan: ResearchPlan | None = None
    resolved_acts: list[ResolvedAct] = []  # what each Act name of the plan was matched to
    picker_problem: str | None = None  # why sections could not be chosen from the contents lists
    discovery: PlanDiscovery | None = None
    discovery_error: str | None = None
    retrieval: RetrievalRun | None = None  # the lookup queue and every result
    section_checks: list[SectionCheck] = []  # warnings about analyst-suggested sections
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
    # Groq via get_llm(), a fresh StatuteRetrievalTool, live India Code discovery.
    llm: BaseLLM | None = Field(default=None, exclude=True)
    statute_tool: StatuteRetrievalTool | None = Field(default=None, exclude=True)
    discover: Discover | None = Field(default=None, exclude=True)  # None: live India Code search
    index: IndiaCodeIndex | None = Field(default=None, exclude=True)  # None: live, unless the two above are injected
    store: ActStore | None = Field(default=None, exclude=True)  # None: as for index
    use_picker: bool | None = Field(default=None, exclude=True)  # None: as for index
    verbose_agents: bool = Field(default=False, exclude=True)
    calls: LLMCallBudget = Field(default_factory=LLMCallBudget, exclude=True)  # one budget for the whole run

    def _fail(self, step: str, message: str, cause: Exception | None = None) -> NoReturn:
        self.state.status = "failed"
        self.state.failed_step = step
        self.state.error = redact(message)
        self.state.failure = self._failure_report(step, message, cause)
        raise LegalResearchFlowError(f"{step}: {message}") from cause

    def _index(self) -> IndiaCodeIndex | None:
        """Title and replacement checks. A test that injects its own India
        Code gets none unless it injects this too."""
        live = self.discover is None and self.statute_tool is None
        return self.index or (IndiaCodeIndex() if live else None)

    def _store(self) -> ActStore | None:
        live = self.discover is None and self.statute_tool is None
        return self.store or (ActStore() if live else None)

    def _picker_limitations(self) -> list[str]:
        if self.state.picker_problem is None:
            return []
        return ["Sections were found by keyword search, because they could not be chosen from the Acts' own lists of "
                f"sections ({self.state.picker_problem.rstrip('.')}). Relevant sections are more likely to be missing."]

    def _failure_report(self, step: str, message: str, cause: Exception | None) -> FailureReport:
        state = self.state
        if isinstance(cause, LLMStopped):
            failure = cause.failure
        elif isinstance(cause, FindingsRejectedError):
            failure = LLMFailure(cause.kind, None, None, redact(str(cause)))
        else:  # not a model request: a missing input or a defect in this program
            failure = LLMFailure("other", None, None, redact(str(cause or message))[:600])
        explanation = (EXPLANATIONS[failure.kind] if failure.kind != "other" or isinstance(cause, LLMStopped)
                       else "The step stopped because of an error in the program or its input.")
        return FailureReport(
            kind=failure.kind, step=step, explanation=explanation, original_error=failure.message,
            can_retry_later=failure.kind in RETRYABLE | {"quota_exhausted"}, retry_after_seconds=failure.retry_after,
            calls=list(self.calls.calls),
            completed_steps=[name for name, done in (("analyse_query", state.plan), ("discover_provisions", state.discovery),
                                                     ("retrieve_provisions", state.retrieval)) if done is not None],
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

    @router("research")
    def choose_sections(self) -> Literal["picked", "search"]:
        """Step 2: the model chooses sections from the Acts' own contents lists and code reads
        them. Any problem here leads to the older keyword search, never to a failed run."""
        live = self.discover is None and self.statute_tool is None
        store, plan = self._store(), self.state.plan
        if store is None or not (live if self.use_picker is None else self.use_picker):
            return "search"
        self.state.status = "choosing"
        problem = "none of the Acts named in the plan could be read"
        try:
            index = self._index()
            contents, record = load_contents(plan, self.state.resolved_acts, store, index.replacements if index else None)
            if contents:
                record = pick_sections(self.llm or create_picker_llm(), plan, contents, record, self.calls)
                run = picked_retrieval(plan, contents, record)
                if run.results:
                    self.state.retrieval, self.state.statute_lookups = run, run.lookups_made
                    return "picked"
                problem = "the model found no fitting section in the lists"
        except LLMStopped as stopped:
            problem = EXPLANATIONS[stopped.failure.kind]
        except Exception as error:
            problem = redact(f"{type(error).__name__}: {error}")[:300]
        self.state.picker_problem = problem
        return "search"

    @listen("search")
    def discover_provisions(self, plan: ResearchPlan | None = None) -> ResearchPlan:
        """Step 2b (code, no LLM): find sections of the plan's Acts on India Code.

        Discovery only adds leads, so a failure here must not stop the research:
        per-lead failures are statuses inside state.discovery, and anything
        unexpected is kept in state.discovery_error.
        """
        plan = plan if isinstance(plan, ResearchPlan) else self.state.plan  # after a router, the plan is in the state
        if plan is None:
            self._fail("discover_provisions", "No valid research plan to discover provisions for.")
        self.state.status = "discovering"
        try:
            self.state.discovery = discover_for_plan(plan, discover=self.discover, index=self._index())
        except Exception as error:
            self.state.discovery = None
            self.state.discovery_error = f"Discovery failed; researching the plan's own sections only: {error}"
        return plan

    @listen(discover_provisions)
    def retrieve_provisions(self, plan: ResearchPlan | None) -> ResearchPlan:
        """Step 2c (code, no LLM): look up the plan's provisions in a fixed order.

        Individual failed lookups are results (retrieval_status), not errors;
        only an unexpected failure of the step itself stops the flow.
        """
        if not isinstance(plan, ResearchPlan):
            self._fail("retrieve_provisions", "No valid research plan to retrieve provisions for.")
        self.state.status = "retrieving"
        try:
            run = retrieve_for_plan(plan, self.statute_tool or StatuteRetrievalTool(), self.state.discovery,
                                    store=self._store(), resolved=self.state.resolved_acts)
        except Exception as error:
            self._fail("retrieve_provisions", f"Statute retrieval failed: {error}", error)
        self.state.retrieval = run
        self.state.statute_lookups = run.lookups_made
        self.state.section_checks = check_suggested_sections(plan, run)
        return plan

    @listen(or_("picked", retrieve_provisions))
    def research_plan(self, plan: ResearchPlan | None = None) -> ResearchFindings:
        """Step 3: the Legal Researcher analyses the retrieved statutory text."""
        plan = plan if isinstance(plan, ResearchPlan) else self.state.plan  # after a router, the plan is in the state
        if plan is None:
            self._fail("research_plan", "No valid research plan to research.")

        self.state.status = "researching"
        self.state.findings_diagnostics = []
        diagnostics = self.state.findings_diagnostics  # filled in place, even if the step fails
        try:
            researcher = create_legal_researcher(llm=self.llm, verbose=self.verbose_agents)
            run = run_legal_research(
                researcher, plan, discovery=self.state.discovery,
                diagnostics=diagnostics, retrieval=self.state.retrieval,
                tool=self.statute_tool or StatuteRetrievalTool(),
                calls=self.calls, limitations=fact_limitations(plan, self.state.facts) + self._picker_limitations(),
            )
            if self.state.retrieval is None:  # step called on its own: it retrieved itself
                self.state.retrieval = run.retrieval
                self.state.statute_lookups = run.retrieval.lookups_made
        except Exception as error:  # request failures (LLMStopped), no usable findings
            self._fail("research_plan", f"Legal Researcher failed: {error}", error)

        if not isinstance(run.findings, ResearchFindings):
            self._fail("research_plan", "Legal Researcher did not return valid ResearchFindings.")
        self.state.findings = run.findings
        self.state.status = "completed"
        return run.findings
