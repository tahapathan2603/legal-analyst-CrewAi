"""The assistant as a program uses it: add a contract, start a conversation, ask.

    assistant = Assistant()
    document_id = assistant.add(collection, analysis)      # results of Phases 3 and 4; vectors are made here, once
    conversation = assistant.start(document_id, speaker="Employee")
    answer = assistant.ask(conversation.conversation_id, "Can I work for a competitor after I leave?")

It keeps three places in step: the saved results and conversations (library.py), the vectors (vectors.py), and the
law that was researched. An `owner` sees only their own documents, in all three.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from crewai.llms.base_llm import BaseLLM

from src.conversation.answers import law_from_finding
from src.conversation.clauses import Clause, clauses_of
from src.conversation.library import DATA_DIR, Library, SavedDocument
from src.conversation.vectors import ClauseIndex, open_index, texts_of
from src.flows.conversation_flow import ConversationFlow
from src.legislation.store import ActStore
from src.schemas.contract_analysis import ContractAnalysis
from src.schemas.conversation import Answer, Conversation
from src.schemas.legal_interpretation import LegalInterpretationReport
from src.schemas.provisions import ProvisionCollection
from src.schemas.understanding import DocumentUnderstanding
from src.tools.india_code_index import IndiaCodeIndex


class Assistant:
    def __init__(self, owner: str = "local", folder: Path = DATA_DIR, index: ClauseIndex | None = None, llm: BaseLLM | None = None,
                 store: ActStore | None = None, act_index: IndiaCodeIndex | None = None, progress: Callable[[str], None] = lambda line: None):
        self.owner, self.library = owner, Library(folder)
        self._folder, self._index = folder, index
        self._llm, self._store, self._act_index, self._progress = llm, store, act_index, progress
        self._ready: set[str] = set()  # documents whose vectors were looked at in this run

    @property
    def index(self) -> ClauseIndex:
        """Opened when it is first needed, so that a broken index does not stop search by number and by words."""
        if self._index is None:
            self._index = open_index(self._folder)
        return self._index

    # --- Documents ---

    def add(self, collection: ProvisionCollection, analysis: ContractAnalysis, understanding: DocumentUnderstanding | None = None,
            report: LegalInterpretationReport | None = None, replaces: str | None = None) -> str:
        """`report`: findings of Phase 5, so that their law need not be researched again. `replaces`: an older version of this
        contract; it goes, with its vectors and conversations, because what was said about it may no longer be true."""
        document = SavedDocument(self.owner, collection, analysis, understanding)
        document.check()
        clauses = clauses_of(collection, analysis)
        if report and report.document_id != document.document_id:
            raise ValueError("The legal report belongs to another document")
        if replaces and replaces != document.document_id:
            self.library.document(self.owner, replaces)  # before anything is changed: does it exist, and is it theirs?
        self.index.save(self.owner, document.document_id, clauses)  # first: new results with old vectors would go unnoticed
        self.library.save_document(document)
        self._ready.add(document.document_id)
        for finding in report.findings if report else []:
            if law := law_from_finding(finding):
                self.library.save_law(self.owner, document.document_id, law)
        if replaces and replaces != document.document_id:
            self.remove(replaces)
        return document.document_id

    def remove(self, document_id: str) -> None:
        """The vectors first: if that fails, the document is still there and it can be tried again."""
        self.library.document(self.owner, document_id)
        self.index.delete(self.owner, document_id)
        self.library.delete_document(self.owner, document_id)
        self._ready.discard(document_id)

    # --- Questions ---

    def start(self, document_id: str, speaker: str | None = None) -> Conversation:
        return self.library.start(self.owner, document_id, speaker)

    def ask(self, conversation_id: str, question: str) -> Answer:
        """The document is the one the conversation was started with. There is no way to ask about another one in it."""
        if not question.strip():
            raise ValueError("The question is empty")
        conversation = self.library.conversation(self.owner, conversation_id)
        document = self.library.document(self.owner, conversation.document_id)
        clauses = clauses_of(document.collection, document.analysis)
        flow = ConversationFlow(document=document, clauses=clauses, search=lambda text: self._nearest(document.document_id, clauses, text), llm=self._llm, store=self._store,
                                index=self._act_index, progress=self._progress, suppress_flow_events=True)
        answer = flow.kickoff(inputs={"question": question.strip(), "speaker": conversation.speaker, "turns": conversation.turns,
                                      "saved_law": self.library.law(self.owner, document.document_id)})
        if flow.state.new_law:
            self.library.save_law(self.owner, document.document_id, flow.state.new_law)
        if not flow.state.failure:  # a question that only met the daily limit is asked again, and is no part of the conversation
            self.library.add_turn(self.owner, conversation_id, answer)
        return answer

    def _nearest(self, document_id: str, clauses: Sequence[Clause], question: str) -> list[str]:
        if document_id not in self._ready:  # the folder was deleted, or the way vectors are made has changed
            if self.index.count(self.owner, document_id) != sum(len(texts_of(c)) for c in clauses):
                self.index.save(self.owner, document_id, clauses)
            self._ready.add(document_id)
        return [hit.provision_id for hit in self.index.search(self.owner, document_id, question)]
