"""Conversation Flow: one question about one contract -> one Answer. The conversation itself is kept outside (assistant.py).

  understand        Contract Assistant: the complete question, its kind, what "it" means. Code finds clause numbers
  choose_way        Router, code only:
                      "contract"        the contract can answer it
                      "law"             a question about Indian law in general
                      "contract_and_law"  what the law means for this contract
                      "whole_list"      "all my duties": Phase 4 has that list, checked, so no model is asked again
                      "ask_back"        nothing shows what "it" means
  find_clauses      code: by number, by meaning (Qdrant) and by words
  find_law          law researched before, otherwise Phase 5 (for a clause) or the Legal Research Flow (in general)
  write_answer      Contract Assistant, from those clauses and statements of law only
  check_answer      code, then a second reading (src/tasks/meaning_check.py): does each sentence mean what its source says?
  reply             code: the Answer, with its evidence and what stayed open

What a failure costs: if the model cannot be reached or nothing of its answer stands, the clauses that fit
best are shown in their own words. A question of law without law that was found gets no answer.
"""

from collections.abc import Callable
from typing import Literal

from crewai.flow.flow import Flow, FlowState, listen, or_, router, start
from crewai.llms.base_llm import BaseLLM
from pydantic import Field

from src.agents.contract_assistant import create_contract_assistant
from src.config.llm_errors import LLMCallBudget, LLMStopped, explain
from src.conversation.answers import (
    LAW_LIMIT,
    absence,
    answer_problems,
    claims_of,
    clause_evidence,
    clause_list,
    fitting,
    history_text,
    judged,
    law_from_finding,
    law_from_research,
    law_list,
    listed,
    missing_note,
    reading_problems,
    refused,
    settled,
)
from src.conversation.clauses import Clause, by_words, combine, named_in, words_of
from src.conversation.library import SavedDocument
from src.conversation.vectors import SearchUnavailable
from src.flows.document_understanding_flow import MAX_WAIT_PER_REQUEST
from src.flows.legal_interpretation_flow import interpret_contract
from src.flows.legal_research_flow import LegalResearchFlow, LegalResearchFlowError
from src.legislation.store import ActStore
from src.schemas.conversation import Answer, Evidence, GroundedAnswer, QuestionReading, SavedLaw, Sentence, Turn
from src.schemas.legal_interpretation import ContractIssue
from src.tasks.conversation import answer_task, understand_task
from src.tasks.document_understanding import ask
from src.tasks.meaning_check import compare
from src.tools.india_code_index import IndiaCodeIndex

MAX_REQUESTS = 10  # of this flow: usually 3. Research has its own budget
MOST_CLAUSES = 10  # as evidence for one answer, if they fit
LISTS = ("duties", "rights", "money", "deadlines", "summary")


class ConversationState(FlowState):
    question: str = ""
    speaker: str | None = None
    turns: list[Turn] = []
    saved_law: list[SavedLaw] = []
    reading: QuestionReading | None = None
    unknown_numbers: list[str] = []
    failure: str | None = None  # the model could not be reached: nothing more is asked of it
    law: list[SavedLaw] = []
    new_law: SavedLaw | None = None  # the caller keeps it, so that it is not researched again
    shown: list[Evidence] = []
    by_meaning: bool = True
    written: GroundedAnswer | None = None
    notes: list[str] = []
    answer: Answer | None = None


class ConversationFlow(Flow[ConversationState]):
    document: SavedDocument = Field(exclude=True)
    clauses: list[Clause] = Field(exclude=True)
    search: Callable[[str], list[str]] = Field(exclude=True)  # question -> provision ids, the nearest first; only of this document
    # Optional injections, for offline tests. None means the real thing.
    llm: BaseLLM | None = Field(default=None, exclude=True)
    store: ActStore | None = Field(default=None, exclude=True)
    index: IndiaCodeIndex | None = Field(default=None, exclude=True)
    progress: Callable[[str], None] = Field(default=lambda line: None, exclude=True)
    calls: LLMCallBudget = Field(default_factory=lambda: LLMCallBudget(MAX_REQUESTS, MAX_REQUESTS * MAX_WAIT_PER_REQUEST, count_refused=False), exclude=True)

    @start()
    def understand(self) -> None:
        s = self.state
        history = history_text(s.turns)
        said = f"{s.question}\n{history}"
        agent = create_contract_assistant(llm=self.llm)
        self.progress("understanding the question ...")
        try:
            reading = ask(self.calls, "understand_question", lambda fix: understand_task(
                agent, s.question, history, clause_list(self.clauses), law_list(s.saved_law), self.document.analysis.document_type, s.speaker, fix),
                lambda r: reading_problems(r, said, self.clauses, s.saved_law))
        except LLMStopped as stopped:
            s.failure = explain(stopped.failure)
            reading = QuestionReading(question=s.question, about="contract", clauses=[], law=[], search_words=[], whole_list="none", party=None, ask_back=None)
        reading = settled(reading, s.question, said, self.clauses, s.saved_law)
        named, s.unknown_numbers = named_in(s.question, self.clauses)  # the user's own numbers need no model
        reading.clauses = list(dict.fromkeys([*(c.clause_id for c in named), *reading.clauses]))
        if s.unknown_numbers:
            s.notes.append(f"I found no clause {' or '.join(s.unknown_numbers)} in this contract. Its numbers are: {', '.join([c.number for c in self.clauses if c.number][:40])}.")
        s.reading = reading

    @router(understand)
    def choose_way(self) -> Literal["contract", "law", "contract_and_law", "whole_list", "ask_back"]:
        r, s = self.state.reading, self.state
        whole = r.whole_list in LISTS and not r.clauses
        if r.about == "mixed" and whole and not r.law:
            examples = ", ".join(c.heading for c in self.clauses if c.heading and c.plain)[:160]
            r.ask_back = f"I can look up the law for one subject at a time. Which one matters to you, for example {examples}?"
            return "ask_back"
        if (r.ask_back and not r.clauses and not r.law) or self._only_an_unknown_number():
            return "ask_back"
        if whole and r.about == "document" and listed(r.whole_list, None, self.document, self.clauses):
            return "whole_list"
        return {"document": "contract", "legal": "law", "mixed": "contract_and_law"}[r.about] if not s.failure else "contract"

    def _only_an_unknown_number(self) -> bool:
        """"What does clause 99 say?": the nearest other clause would be no answer."""
        s = self.state
        return bool(s.unknown_numbers) and not s.reading.clauses and not words_of(s.question)

    @listen("whole_list")
    def list_findings(self) -> None:
        s, r = self.state, self.state.reading
        sentences, evidence, notes = listed(r.whole_list, r.party or s.speaker, self.document, self.clauses)
        s.answer = self._answer("answered", sentences, evidence, notes)

    @listen(or_("contract", "contract_and_law"))
    def find_clauses(self) -> None:
        s, r = self.state, self.state.reading
        by_id = {c.clause_id: c for c in self.clauses}
        try:
            near = [by_id[i] for i in self.search(r.question) if i in by_id]
        except SearchUnavailable as error:
            near, s.by_meaning = [], False
            s.notes.append(f"Search by meaning did not work, so I only searched by number and by words. {error}")
        found = combine([by_id[i] for i in r.clauses], near, by_words(" ".join([r.question, *r.search_words]), self.clauses))
        s.shown = [clause_evidence(c) for c in found[:MOST_CLAUSES]]

    @listen(or_(find_clauses, "law"))
    def find_law(self) -> None:
        s, r = self.state, self.state.reading
        if r.about == "document" or s.failure:
            return
        s.law = [x for x in s.saved_law if x.law_id in r.law]
        if not s.law and (found := self._clause_question() if r.about == "mixed" and s.shown else self._general_question()):
            s.law, s.new_law = [found], found
        if s.law:
            s.notes += [note for x in s.law for note in x.limitations[:5]]
            s.notes.append(LAW_LIMIT)

    def _clause_question(self) -> SavedLaw | None:
        """Phase 5, with the user's question and the clauses it is about."""
        s, r = self.state, self.state.reading
        explained = [e.evidence_id for e in s.shown if e.plain]
        about = [i for i in r.clauses if i in explained][:3] or explained[:1]
        if not about:
            return self._general_question()
        self.progress("researching the law for this clause, this can take several minutes ...")
        issue = ContractIssue(issue_id="I1", provision_ids=about, issue="Your question", question=r.question, reason="You asked about this.")
        report = interpret_contract(self.document.analysis, self.document.understanding, llm=self.llm, store=self.store, index=self.index, progress=self.progress, questions=[issue])
        finding, = report.findings
        found = law_from_finding(finding)
        if not found:
            s.notes.append("I found no law to answer this with. " + " ".join(finding.limitations[-1:]))
        return found.model_copy(update={"evidence": self._numbered(found)}) if found else None

    def _general_question(self) -> SavedLaw | None:
        s, r = self.state, self.state.reading
        self.progress("researching the law, this can take several minutes ...")
        flow = LegalResearchFlow(llm=self.llm, store=self.store, index=self.index, suppress_flow_events=True)
        try:
            research = flow.kickoff(inputs={"query": f"{r.question}\n\nJurisdiction: India.", "proceed_without_clarification": True})
        except LegalResearchFlowError:
            s.notes.append(f"The law could not be researched: {flow.state.failure.explanation}")
            return None
        found = law_from_research(r.question, research)
        if not found:
            s.notes.append("The research found no passage of a central Act that answers this. That does not mean there is no such law.")
        return found.model_copy(update={"evidence": self._numbered(found)}) if found else None

    def _numbered(self, law: SavedLaw) -> list[Evidence]:
        """The ids it will have once it is saved (library.save_law): a new number, after those that exist."""
        number = len(self.state.saved_law) + 1
        return [e.model_copy(update={"evidence_id": f"K{number}.{n}"}) for n, e in enumerate(law.evidence, 1)]

    @listen(find_law)
    def write_answer(self) -> None:
        s, r = self.state, self.state.reading
        law = [e for x in s.law for e in x.evidence]
        if s.failure or not (s.shown or law):  # a question about the law alone has no clauses, so without law there is nothing
            return
        text, shown, left = fitting(law, s.shown)
        if left := [e for e in left if e.evidence_id in r.clauses or e.kind != "clause"]:
            s.notes.append(f"Too long to read together with the rest: {', '.join(e.label for e in left)}.")
        s.shown = shown
        agent = create_contract_assistant(llm=self.llm)
        self.progress(f"answering from {len(shown)} pieces of evidence ...")
        try:
            s.written = ask(self.calls, "write_answer", lambda fix: answer_task(agent, r.question, text, self.document.analysis.document_type, s.speaker, bool(law), fix),
                            lambda a: answer_problems(a, shown, r.question))
        except LLMStopped as stopped:
            s.failure = explain(stopped.failure)

    @listen(write_answer)
    def check_answer(self) -> None:
        s, r = self.state, self.state.reading
        if s.written is None:
            s.answer = self._without_a_model()
            return
        found = s.written.found.strip().lower()
        if found == "no":
            s.answer = self._not_there()
            return
        results = judged(s.written, s.shown, r.question)
        kept = [x for x, _, _ in results if x]
        gone = [(text, why) for x, text, why in results if not x]
        self.progress("comparing the answer with its sources ...")
        standing: list[Sentence] = []
        for sentence, verdict in zip(kept, compare(create_contract_assistant(llm=self.llm), self.calls, claims_of(kept, s.shown), "contract") if kept else [], strict=True):
            if verdict.result in ("different", "not_there"):
                gone.append((sentence.text, f"compared with its source, it does not mean the same: {verdict.reason}"))
            else:
                standing.append(sentence.model_copy(update={"compared": verdict.result == "same"}))
        if not standing:
            s.answer = self._without_a_model("No sentence of the answer passed the checks, so here are the clauses themselves.", gone)
            return
        used = {i for x in standing for i in x.evidence_ids}
        evidence = [e for e in s.shown if e.evidence_id in used]
        notes = []
        if found == "partly":
            notes.append(missing_note(s.written.missing, r.question, s.shown))
        if r.about == "mixed" and not any(e.kind != "clause" for e in evidence):
            notes.append("This says only what the contract says. Your question about the law is not answered.")
        if gone:
            notes.append(f"{len(gone)} sentence(s) of the answer did not pass the checks and were left out, so something may be missing.")
        s.answer = self._answer("partly" if notes else "answered", standing, evidence, notes, gone)

    def _not_there(self) -> Answer:
        s, r = self.state, self.state.reading
        if r.about == "document":
            return self._answer("not_in_contract", [], [], absence(r.question, r.search_words, self.clauses, self.document, s.by_meaning))
        return self._answer("no_answer", [], [], [missing_note(s.written.missing, r.question, s.shown)])

    def _without_a_model(self, why: str = "", gone: list[tuple[str, str]] | None = None) -> Answer:
        """The clauses in their own words. For a question of law that is not an answer, and it says so."""
        s, r = self.state, self.state.reading
        why = why or (f"The question could not be answered now: {s.failure}" if s.failure else "")
        clauses = [e for e in s.shown if e.kind == "clause" and (e.evidence_id in r.clauses or not r.clauses)]
        clauses = clauses if r.clauses else clauses[:3]
        notes = [n for n in (why, "These are the nearest clauses I found. They may not answer your question." if clauses and not r.clauses else "", "Your question about the law is not answered." if r.about != "document" else "") if n]
        return self._answer("clauses_only" if clauses else "no_answer", [], clauses, notes, gone)

    @listen("ask_back")
    def question_back(self) -> None:
        s = self.state
        s.answer = self._answer("not_in_contract", [], [], []) if self._only_an_unknown_number() else self._answer("ask_back", [], [], [s.reading.ask_back])

    def _answer(self, status: str, sentences: list[Sentence], evidence: list[Evidence], notes: list[str], gone: list[tuple[str, str]] | None = None) -> Answer:
        s, r = self.state, self.state.reading
        return Answer(question=s.question, understood_as=r.question, kind=r.about, status=status, sentences=sentences, evidence=evidence,
                      notes=list(dict.fromkeys(notes + s.notes)), withheld=refused(gone or []))

    @listen(or_(check_answer, list_findings, question_back))
    def reply(self) -> Answer:
        return self.state.answer
