"""Document Understanding Flow: ExtractedDocument (Phase 1) -> DocumentUnderstanding.

  check_document   Router, code only. Nothing could be read: "unreadable". Else "read".
  report_unreadable  The "unreadable" branch: says so and ends. No model request is made.
  classify         Document Analyst: what kind of document is it?
  read_parts       Document Analyst, once per part of the document: parties, facts, topics.
  compare_facts    Document Analyst, second reading: do the reworded facts mean what their source says?
  write_overview   Document Analyst: purpose and summary from the accepted items; then code
                   puts everything together (src/understanding/assemble.py). Events and summary
                   are compared in the same way before they are accepted.

What a failure costs: without a classification there is nothing to build on, so the run fails.
A part that fails is named as not read and the others go on; so does a missing overview. A daily
allowance that is used up ends the reading at once, and what was read is kept and reported.

The document's text is sent to the configured model provider. Phase 1 alone sends nothing.
"""

from typing import Literal, NoReturn

from crewai.flow.flow import Flow, FlowState, listen, router, start
from crewai.llms.base_llm import BaseLLM
from pydantic import Field

from src.agents.document_analyst import create_document_analyst
from src.config.llm_errors import RETRYABLE, LLMCallBudget, LLMFailure, LLMStopped, explain, redact
from src.schemas.document import ExtractedDocument
from src.schemas.failure import FailureReport
from src.schemas.understanding import DocumentClassification, DocumentUnderstanding, UnderstandingWarning
from src.tasks.document_understanding import OVERVIEW_TOKENS, ask, classification_task, overview_task, part_task
from src.tasks.meaning_check import Claim, Verdict, batches, compare
from src.understanding.assemble import Notes, accept_classification, accept_overview, assemble, document_at, not_analysed, possible_documents, profile_at
from src.understanding.meaning import fact_claims, not_compared, reworded_facts, sentence_claims, sentences, settle_facts, settle_sentences
from src.understanding.profiles import PROFILES
from src.understanding.reading import Part, choose_parts, classification_sample, halves, split_parts
from src.understanding.sources import Sources
from src.understanding.wording import category_of

MAX_PARTS = 16  # about 50 pages. More costs about 6,000 tokens and a minute each on the free tier
MAX_WAIT_PER_REQUEST = 75.0  # seconds; the free tier has room for about one request a minute
SUMMARY_CALLS = 3
ENDS_THE_RUN = frozenset({"quota_exhausted", "limit_reached"})  # the next request would fail too

Status = Literal["pending", "classifying", "reading", "comparing", "summarising", "completed", "failed"]


class DocumentUnderstandingState(FlowState):
    document: ExtractedDocument | None = None
    max_parts: int = Field(default=MAX_PARTS, ge=1)
    classification: DocumentClassification | None = None
    parts_total: int = 0
    parts_read: list[int] = []
    problems: list[str] = []  # requests that failed but did not end the run
    understanding: DocumentUnderstanding | None = None
    status: Status = "pending"
    failed_step: str | None = None
    failure: FailureReport | None = None


class DocumentUnderstandingError(RuntimeError):
    """A step failed. Details are in flow.state.failure."""


class DocumentUnderstandingFlow(Flow[DocumentUnderstandingState]):
    llm: BaseLLM | None = Field(default=None, exclude=True)  # for offline tests; None: the configured provider
    verbose_agents: bool = Field(default=False, exclude=True)
    calls: LLMCallBudget = Field(default_factory=LLMCallBudget, exclude=True)
    notes: Notes | None = Field(default=None, exclude=True)
    sources: Sources | None = Field(default=None, exclude=True)
    analyst: object = Field(default=None, exclude=True)

    def _fail(self, step: str, cause: Exception) -> NoReturn:
        failure = cause.failure if isinstance(cause, LLMStopped) else LLMFailure("other", None, None, redact(str(cause))[:600])
        self.state.status, self.state.failed_step = "failed", step
        self.state.failure = FailureReport(
            kind=failure.kind, step=step, explanation=self._explain(failure) if isinstance(cause, LLMStopped)
            else "The step stopped because of an error in the program or its input.",
            original_error=failure.message, can_retry_later=failure.kind in RETRYABLE | {"quota_exhausted"},
            retry_after_seconds=failure.retry_after, calls=list(self.calls.calls),
            completed_steps=["classify"] if self.state.classification else [])
        raise DocumentUnderstandingError(f"{step}: {self.state.failure.explanation}") from cause

    @staticmethod
    def _explain(failure: LLMFailure) -> str:
        if failure.kind == "request_too_large":  # the shared text speaks of statutes
            return "The model provider refused the request as too large."
        return explain(failure)

    @start()
    def check_document(self) -> None:
        if self.state.document is None:
            self._fail("check_document", ValueError("No document was given."))
        self.sources = Sources(self.state.document)

    @router(check_document)
    def readable(self) -> Literal["read", "unreadable"]:
        return "unreadable" if self.state.document.status == "unreadable" or not split_parts(self.state.document) else "read"

    @listen("unreadable")
    def report_unreadable(self) -> DocumentUnderstanding:
        self.state.understanding, self.state.status = not_analysed(self.state.document), "completed"
        return self.state.understanding

    @listen("read")
    def classify(self) -> DocumentClassification:
        self.state.status = "classifying"
        most = 3 * self.state.max_parts + 4  # a part may be asked again, in halves
        self.calls = LLMCallBudget(max_calls=most, max_wait=most * MAX_WAIT_PER_REQUEST, count_refused=False)
        warnings: list[UnderstandingWarning] = []

        def unusable(answer) -> list[str]:
            accepted, problems = accept_classification(answer, self.sources, [])
            return problems if accepted.category == "unknown" != category_of(answer.category) or (accepted.category == "mixed" and len(accepted.parts) < 2) else []

        try:
            self.analyst = create_document_analyst(llm=self.llm, verbose=self.verbose_agents)
            sample, headings = classification_sample(self.state.document), possible_documents(self.state.document)
            answer = ask(self.calls, "classify", lambda fix: classification_task(self.analyst, sample, fix, headings), unusable)
            self.state.classification, _ = accept_classification(answer, self.sources, warnings)
        except Exception as error:
            self._fail("classify", error)
        self.notes = Notes(self.sources, self.state.classification)
        self.notes.warnings += warnings
        return self.state.classification

    @listen(classify)
    def read_parts(self) -> None:
        self.state.status = "reading"
        classification = self.state.classification
        parts = split_parts(self.state.document, breaks=[p.sources[0].block_id for p in classification.parts])
        words = [w for k in {classification.profile, *(p.profile for p in classification.parts)} for f, what in PROFILES[k].fields.items()
                 for w in f"{f} {what}".replace("_", " ").split()]
        chosen, failed, last = choose_parts(parts, self.state.max_parts, words), 0, None
        self.state.parts_total = len(parts)
        if len(chosen) < len(parts):
            left = {p.number for p in parts} - {p.number for p in chosen}
            self.state.problems.append(f"The document is long: {len(chosen)} of its {len(parts)} parts were read (the beginning, the end, and those "
                                       f"with most of what is looked for). Not read: {self._sections([p for p in parts if p.number in left])}. "
                                       "Allow more parts to read more of it.")
        for part in chosen:
            try:
                self._read(part, len(parts))
                self.state.parts_read.append(part.number)
                failed = 0
            except LLMStopped as stopped:
                last, failed = stopped, failed + (stopped.failure.kind != "invalid_output")
                self.state.problems.append(f"Part {part.number} of {len(parts)} ({part.block_ids[0]} to {part.block_ids[-1]}) was not read completely: "
                                           f"{self._explain(stopped.failure)}")
                if stopped.failure.kind in ENDS_THE_RUN or failed >= 2:
                    break
            except Exception as error:
                self._fail("read_parts", error)
        if last and not self.notes.read:
            self._fail("read_parts", last)

    def _sections(self, parts: list[Part]) -> str:
        """What the parts that are left out are about, by their headings."""
        blocks = [self.sources.blocks[i] for p in parts for i in p.block_ids]
        headings = list(dict.fromkeys(b.clean_text[:60] for b in blocks if b.content_type == "heading"))
        return "; ".join(f"\"{h}\"" for h in headings[:10]) + (" and others" if len(headings) > 10 else "") if headings else f"{blocks[0].block_id} to {blocks[-1].block_id}"

    def _read(self, part: Part, total: int, may_split: bool = True) -> None:
        profile = profile_at(self.state.classification, part.block_ids[0], self.sources)
        attached = document_at(self.state.classification, part.block_ids[0], self.sources)

        def make(fix: str):
            return part_task(self.analyst, part, total, self.state.classification, profile, self.notes.known_parties(), fix,
                             attached.document_type if attached else None)

        def mostly_wrong(answer) -> list[str]:
            """Worth a second request only if most of the answer would be withheld."""
            trial = Notes(self.sources, self.state.classification)
            trial.add_part(part, answer)
            kept = len(trial.parties) + len(trial.facts) + len(trial.names)
            wrong = [w for w in trial.withheld if w.kind != "uncertainty"]
            return [f"{w.kind} \"{w.text[:80]}\": {w.reason}" for w in wrong] if len(wrong) > kept else []

        splittable = may_split and len(part.block_ids) > 1
        try:
            answer = ask(self.calls, "read_parts", make, mostly_wrong, again_if_unreadable=not splittable)
        except LLMStopped as stopped:
            if not splittable or stopped.failure.kind != "invalid_output":
                raise
            for half in halves(part):  # an answer that was cut off is asked for in two shorter ones
                if half.block_ids:
                    self._read(half, total, may_split=False)
            return
        self.notes.add_part(part, answer)

    def _compare(self, claims: list[Claim]) -> list[Verdict]:
        """Has its own room in the limits. A failure here costs no statement: it is kept and marked."""
        most = 2 * len(batches(claims))  # each may be asked again
        self.calls.max_calls += most
        self.calls.max_wait += most * MAX_WAIT_PER_REQUEST
        verdicts = compare(self.analyst, self.calls, claims, self.state.classification.document_type or "legal document of unknown type")
        if problem := not_compared(verdicts):
            self.state.problems.append(problem)
        return verdicts

    @listen(read_parts)
    def compare_facts(self) -> None:
        """Before the summary, so that it does not rest on a misread fact."""
        self.state.status = "comparing"
        facts = reworded_facts(self.notes)
        try:
            settle_facts(self.notes, facts, self._compare(fact_claims(self.notes, facts)))
        except Exception as error:
            self._fail("compare_facts", error)

    @listen(compare_facts)
    def write_overview(self) -> DocumentUnderstanding:
        self.state.status = "summarising"
        overview, limits = None, " ".join(self.state.problems)
        self.calls.max_calls += SUMMARY_CALLS  # whatever the parts have used up
        self.calls.max_wait += SUMMARY_CALLS * MAX_WAIT_PER_REQUEST
        material, left_out = self.notes.overview_material(OVERVIEW_TOKENS)
        if left_out:
            self.notes.warnings.append(UnderstandingWarning(code="overview_limited", level="notice", message=(
                f"{left_out} facts did not fit into the request for the summary. They are in the list of facts.")))

        def unusable(answer) -> list[str]:
            trial = Notes(self.sources, self.state.classification)
            trial.read = self.notes.read
            result = accept_overview(answer, trial)
            return ([f"{w.kind} \"{w.text[:80]}\": {w.reason}" for w in trial.withheld]
                    if result["purpose"] is None or len(result["summary"].sentences) < len(answer.summary) / 2 else [])

        try:
            answer = ask(self.calls, "write_overview",
                         lambda fix: overview_task(self.analyst, self.state.classification, material, limits, fix), unusable)
            overview = accept_overview(answer, self.notes)
            items = sentences(overview)
            overview = settle_sentences(self.notes, overview, items, self._compare(sentence_claims(self.notes, items)))
        except LLMStopped as stopped:
            self.state.problems.append(f"No summary could be written: {self._explain(stopped.failure)}")
        except Exception as error:
            self._fail("write_overview", error)
        self.state.understanding = assemble(self.notes, overview, self.state.problems)
        self.state.status = "completed"
        return self.state.understanding


def understand(document: ExtractedDocument, llm: BaseLLM | None = None, max_parts: int = MAX_PARTS) -> DocumentUnderstanding:
    """The whole of Phase 2 in one call. Raises DocumentUnderstandingError if it failed."""
    return DocumentUnderstandingFlow(llm=llm).kickoff(inputs={"document": document, "max_parts": max_parts})
