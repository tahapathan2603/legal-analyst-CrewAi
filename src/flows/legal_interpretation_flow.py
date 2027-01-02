"""Legal Interpretation Flow: ContractAnalysis (Phase 4) -> LegalInterpretationReport.

  find_issues      Legal Interpreter: which clauses raise a question of Indian law?
  anything_to_ask  Router, code only. "examine", or "nothing" when no clause raises one.
  research_and_interpret  For each issue, one after the other:
                     1. the Legal Research Flow, as it is, finds and quotes the law
                     2. Legal Interpreter: what does that law mean for this clause?
                   One issue is finished before the next begins, so a daily limit costs only the rest.
  second_reading   Does each statement of the law mean what its passage says? (src/tasks/meaning_check.py)
  report           Code only: what was examined, what was not, and why.

A Flow inside a Flow: `research_and_interpret` starts LegalResearchFlow with kickoff(), the way any program does.
It has its own state and its own request budget, and nothing in it was changed for this phase.

What a failure costs: an issue whose research failed has no legal position and says so. The model is
never asked to answer from memory instead.
"""

from collections.abc import Callable
from typing import Literal

from crewai.flow.flow import Flow, FlowState, listen, or_, router, start
from crewai.llms.base_llm import BaseLLM
from pydantic import Field

from src.agents.legal_interpreter import create_legal_interpreter
from src.config.llm_errors import LLMCallBudget, LLMStopped, explain
from src.flows.document_understanding_flow import ENDS_THE_RUN, MAX_WAIT_PER_REQUEST
from src.flows.legal_research_flow import LegalResearchFlow, LegalResearchFlowError
from src.interpretation.interpret import NO_COURTS, NO_LAW, accept, build_material, clause_of, law_claims, problems_in, research_limits, settle_meaning
from src.interpretation.issues import accept_issues, clause_line, contract_facts, issue_batches, issue_problems, research_query, with_id
from src.legislation.store import ActStore
from src.schemas.contract_analysis import ContractAnalysis
from src.schemas.failure import FailureReport
from src.schemas.legal_interpretation import ContractIssue, IssueAnswer, LegalFinding, LegalInterpretationReport
from src.schemas.research_findings import ResearchFindings
from src.schemas.understanding import DocumentUnderstanding
from src.tasks.document_understanding import ask
from src.tasks.legal_interpretation import find_issues_task, interpret_task
from src.tasks.meaning_check import compare
from src.tools.india_code_index import IndiaCodeIndex

MAX_ISSUES = 5  # researched in one run. Each costs about four requests and 20,000 tokens of the 200,000 a day
MAX_REQUESTS = 40  # of this flow; the research has its own budget for each issue
ALWAYS = [
    NO_COURTS,
    "Only central Acts on India Code were searched. State Acts (for example on rent or stamp duty), rules and notifications were not.",
    "Whether the law shown is in force today, or was when the contract was made, was not checked.",
    "Automatic checks confirm where every passage comes from. They cannot confirm that the law is read or applied correctly. Show this to a lawyer before you act on it.",
]


class LegalInterpretationState(FlowState):
    analysis: ContractAnalysis | None = None
    understanding: DocumentUnderstanding | None = None
    requested: list[str] = []  # provision ids the user asked about; empty: look through all
    given: list[ContractIssue] = []  # the user's own questions (Phase 6): researched as they are, nothing else is looked for
    max_issues: int = Field(default=MAX_ISSUES, ge=1)
    issues: list[ContractIssue] = []
    findings: list[LegalFinding] = []
    not_examined: dict[str, str] = {}
    problems: list[str] = []
    report: LegalInterpretationReport | None = None


class LegalInterpretationFlow(Flow[LegalInterpretationState]):
    # Optional injections, for offline tests. None means the real thing.
    llm: BaseLLM | None = Field(default=None, exclude=True)
    store: ActStore | None = Field(default=None, exclude=True)
    index: IndiaCodeIndex | None = Field(default=None, exclude=True)
    progress: Callable[[str], None] = Field(default=lambda line: None, exclude=True)
    calls: LLMCallBudget = Field(default_factory=lambda: LLMCallBudget(MAX_REQUESTS, MAX_REQUESTS * MAX_WAIT_PER_REQUEST, count_refused=False), exclude=True)

    @start()
    def find_issues(self) -> None:
        s = self.state
        provisions = s.analysis.provisions
        if s.given:
            s.issues = [i.model_copy(update={"issue_id": f"I{n}", "requested": True}) for n, i in enumerate(s.given, 1)]
            return
        if s.requested:
            provisions = list({p.provision_ids[0]: p for i in s.requested if (p := with_id(provisions, i))}.values())
            s.problems += [f"Clause {i} has no result in Phase 4, so it could not be examined." for i in s.requested if not with_id(provisions, i)]
        answers: list[list[IssueAnswer]] = []
        todo = issue_batches(provisions)
        roles = ", ".join(list(s.analysis.parties)[:6])
        agent = create_legal_interpreter(llm=self.llm)
        for n, batch in enumerate(todo, 1):
            self.progress(f"looking for questions of law, request {n} of {len(todo)}: {len(batch)} clauses ...")
            text = "\n".join(map(clause_line, batch))
            try:
                answer = ask(self.calls, "find_issues", lambda fix: find_issues_task(agent, text, s.analysis.document_type, roles, bool(s.requested), fix),
                             lambda a: [p for i in a.issues for p in issue_problems(i, batch)])
                answers.append(answer.issues)
            except LLMStopped as stopped:
                left = [p for b in (todo[n - 1:] if stopped.failure.kind in ENDS_THE_RUN else [batch]) for p in b]
                s.problems.append(f"{len(left)} clauses were not looked through for questions of law: {explain(stopped.failure)}")
                if stopped.failure.kind in ENDS_THE_RUN:
                    break
        s.issues, dropped = accept_issues(answers, s.analysis, s.requested)
        if dropped:
            s.problems.append(f"{dropped} questions were left out because they named no clause of the contract.")

    @router(find_issues)
    def anything_to_ask(self) -> Literal["examine", "nothing"]:
        return "examine" if self.state.issues else "nothing"

    @listen("examine")
    def research_and_interpret(self) -> None:
        s = self.state
        agent = create_legal_interpreter(llm=self.llm)
        s.not_examined = {i.issue_id: f"Only the {s.max_issues} most important questions are researched in one run." for i in s.issues[s.max_issues:]}
        todo = s.issues[:s.max_issues]
        for n, issue in enumerate(todo):
            self.progress(f"researching {n + 1} of {len(todo)}: {issue.issue} ...")
            if stopped := self._examine(issue, agent):
                s.not_examined |= {i.issue_id: stopped for i in todo[n + 1:]}
                return

    def _examine(self, issue: ContractIssue, agent) -> str | None:
        """Adds the finding. Returns why the run has to end, if it does."""
        s = self.state
        clause, explanation, doubts = clause_of(s.analysis, issue)
        query = research_query(issue, s.analysis, s.understanding)
        finding = LegalFinding(finding_id=f"LF{len(s.findings) + 1}", issue=issue, clause_text=clause, explanation=explanation, status="no_law_found", limitations=doubts, research_query=query)
        s.findings.append(finding)
        finding.research, failure = self._research(query)
        if failure:
            finding.status = "research_failed"
            finding.limitations.append(f"The law was not researched: {failure.explanation}")
            return failure.explanation if failure.kind == "quota_exhausted" else None
        finding.limitations += research_limits(finding.research)
        material = build_material(issue, clause, explanation, contract_facts(s.analysis, s.understanding), finding.research)
        finding.limitations += material.limitations
        if not material.sources:
            finding.limitations.append(NO_LAW)
            return None
        try:
            answer = ask(self.calls, "interpret_clause", lambda fix: interpret_task(agent, material.text, s.analysis.document_type, fix), lambda a: problems_in(a, material))
        except LLMStopped as stopped:
            finding.status, finding.sources = "not_interpreted", material.sources
            finding.limitations.append(f"The law was found but not related to the clause: {explain(stopped.failure)}")
            return explain(stopped.failure) if stopped.failure.kind in ENDS_THE_RUN else None
        accept(finding, answer, material)
        return None

    def _research(self, query: str) -> tuple[ResearchFindings | None, FailureReport | None]:
        """The Legal Research Engine, as it is. Nobody is there to answer questions, so it goes ahead and reports what is missing."""
        flow = LegalResearchFlow(llm=self.llm, store=self.store, index=self.index, suppress_flow_events=True)
        try:
            return flow.kickoff(inputs={"query": query, "proceed_without_clarification": True}), None
        except LegalResearchFlowError:
            return None, flow.state.failure

    @listen(research_and_interpret)
    def second_reading(self) -> None:
        s = self.state
        claims = [law_claims(f) for f in s.findings]
        if not any(claims):
            return
        verdicts = iter(compare(create_legal_interpreter(llm=self.llm), self.calls, [c for group in claims for c in group], "statute", progress=self.progress))
        for finding, group in zip(s.findings, claims, strict=True):
            if group:
                settle_meaning(finding, [next(verdicts) for _ in group])

    @listen(or_(second_reading, "nothing"))
    def write_report(self) -> LegalInterpretationReport:
        s, a = self.state, self.state.analysis
        limits = list(s.problems)
        if unread := [i for i, why in a.not_analysed.items() if not why.startswith("It belongs to another")]:
            limits.append(f"{len(unread)} clauses have no result from Phase 4, so nobody looked for questions of law in them.")
        if left := sum(p.meaning == "not_compared" for f in s.findings for p in f.legal_position):
            limits.append(f"{left} statements of the law were not compared with their passage a second time.")
        incomplete = s.problems or s.not_examined or left or unread or any(f.status != "interpreted" for f in s.findings)
        status = ("not_possible" if not s.issues and s.problems else "nothing_to_examine" if not s.issues else "partial" if incomplete else "complete")
        s.report = LegalInterpretationReport.model_validate(dict(
            document_id=a.document_id, file_name=a.file_name, document_type=a.document_type, status=status, issues=[i.model_dump() for i in s.issues],
            findings=[f.model_dump() for f in s.findings], not_examined=s.not_examined, limitations=limits + ALWAYS))
        return s.report


def interpret_contract(analysis: ContractAnalysis, understanding: DocumentUnderstanding | None = None, requested: list[str] | None = None, max_issues: int = MAX_ISSUES,
                       llm: BaseLLM | None = None, store: ActStore | None = None, index: IndiaCodeIndex | None = None,
                       progress: Callable[[str], None] = lambda line: None, questions: list[ContractIssue] | None = None) -> LegalInterpretationReport:
    """Everything of Phase 5. `requested`: provision ids to examine, whether or not they look remarkable.
    `questions`: research these and look for no others."""
    flow = LegalInterpretationFlow(llm=llm, store=store, index=index, progress=progress, suppress_flow_events=True)
    return flow.kickoff(inputs={"analysis": analysis, "understanding": understanding, "requested": requested or [], "max_issues": max_issues, "given": questions or []})
