"""What is kept between questions: documents, the law researched for them, and conversations. One SQLite file.

SQLite is part of Python and needs no server. The folder holds contract text and questions, so it is
git-ignored. Rows belong to an owner: every read and write names one, and nobody gets another's rows.
Deleting a document deletes its law and its conversations with it (ON DELETE CASCADE).

The results of Phases 3 and 4 are saved here unchanged. They are the source of every clause that is
shown; the vector index (src/conversation/vectors.py) only says where to look.
"""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
from uuid import uuid4

from src.config.settings import PROJECT_ROOT
from src.schemas.contract_analysis import ContractAnalysis
from src.schemas.conversation import Answer, Conversation, SavedLaw, Turn
from src.schemas.provisions import ProvisionCollection
from src.schemas.understanding import DocumentUnderstanding

DATA_DIR = PROJECT_ROOT / "data" / "assistant"
_TABLES = """
create table if not exists documents (owner text, document_id text, file_name text, collection text, analysis text, understanding text,
    primary key (owner, document_id));
create table if not exists law (owner text, document_id text, number integer, content text,
    primary key (owner, document_id, number), foreign key (owner, document_id) references documents on delete cascade);
create table if not exists conversations (conversation_id text primary key, owner text, document_id text, speaker text,
    foreign key (owner, document_id) references documents on delete cascade);
create table if not exists turns (conversation_id text references conversations on delete cascade, number integer, answer text,
    primary key (conversation_id, number));
"""


class NotFound(LookupError):
    """There is no such document or conversation for this owner. It does not say whether somebody else has it."""


class SavedDocument(NamedTuple):
    owner: str
    collection: ProvisionCollection
    analysis: ContractAnalysis
    understanding: DocumentUnderstanding | None = None

    @property
    def document_id(self) -> str:
        return self.collection.document_id

    def check(self) -> None:
        if self.analysis.document_id != self.document_id or (self.understanding and self.understanding.document_id != self.document_id):
            raise ValueError("These results belong to different documents")


class Library:
    def __init__(self, folder: Path = DATA_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        self._file = folder / "assistant.db"
        with closing(self._open()) as db:
            db.executescript(_TABLES)

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._file)
        db.execute("pragma foreign_keys = on")
        return db

    def _write(self, *steps: tuple[str, tuple]) -> int:
        """All or nothing. Returns how many rows the last step changed."""
        with closing(self._open()) as db, db:
            return [db.execute(sql, values).rowcount for sql, values in steps][-1]

    def _read(self, sql: str, *values) -> list[tuple]:
        with closing(self._open()) as db:
            return db.execute(sql, values).fetchall()

    # --- Documents ---

    def save_document(self, d: SavedDocument) -> None:
        """A document that is already there gets the new results. Its conversations and its law stay: the file is the same,
        because a document id is made from the file's content."""
        d.check()
        self._write(("insert into documents values (?, ?, ?, ?, ?, ?) on conflict do update set file_name = excluded.file_name, collection = excluded.collection, "
                     "analysis = excluded.analysis, understanding = excluded.understanding",
                     (d.owner, d.document_id, d.collection.file_name, d.collection.model_dump_json(), d.analysis.model_dump_json(),
                      d.understanding.model_dump_json() if d.understanding else None)))

    def document(self, owner: str, document_id: str) -> SavedDocument:
        rows = self._read("select collection, analysis, understanding from documents where owner = ? and document_id = ?", owner, document_id)
        if not rows:
            raise NotFound(f"No document {document_id}")
        collection, analysis, understanding = rows[0]
        return SavedDocument(owner, ProvisionCollection.model_validate_json(collection), ContractAnalysis.model_validate_json(analysis),
                             DocumentUnderstanding.model_validate_json(understanding) if understanding else None)

    def documents(self, owner: str) -> list[tuple[str, str]]:
        return self._read("select document_id, file_name from documents where owner = ? order by rowid", owner)

    def delete_document(self, owner: str, document_id: str) -> None:
        if not self._write(("delete from documents where owner = ? and document_id = ?", (owner, document_id))):
            raise NotFound(f"No document {document_id}")

    # --- Law that was researched for a document ---

    def save_law(self, owner: str, document_id: str, law: SavedLaw) -> SavedLaw:
        """With an id of its own: K1, K2 ... The same question is kept once, in its newest form."""
        saved = self.law(owner, document_id)
        number = next((n for n, s in enumerate(saved, 1) if (s.question, s.provision_ids) == (law.question, law.provision_ids)), len(saved) + 1)
        evidence = [e.model_copy(update={"evidence_id": f"K{number}.{n}"}) for n, e in enumerate(law.evidence, 1)]
        law = law.model_copy(update={"law_id": f"K{number}", "evidence": evidence})
        self._write(("insert or replace into law values (?, ?, ?, ?)", (owner, document_id, number, law.model_dump_json())))
        return law

    def law(self, owner: str, document_id: str) -> list[SavedLaw]:
        return [SavedLaw.model_validate_json(row[0]) for row in self._read("select content from law where owner = ? and document_id = ? order by number", owner, document_id)]

    # --- Conversations ---

    def start(self, owner: str, document_id: str, speaker: str | None = None) -> Conversation:
        self.document(owner, document_id)
        c = Conversation(conversation_id=uuid4().hex[:12], document_id=document_id, speaker=speaker)
        self._write(("insert into conversations values (?, ?, ?, ?)", (c.conversation_id, owner, document_id, speaker)))
        return c

    def conversation(self, owner: str, conversation_id: str) -> Conversation:
        rows = self._read("select document_id, speaker from conversations where owner = ? and conversation_id = ?", owner, conversation_id)
        if not rows:
            raise NotFound(f"No conversation {conversation_id}")
        turns = self._read("select number, answer from turns where conversation_id = ? order by number", conversation_id)
        return Conversation(conversation_id=conversation_id, document_id=rows[0][0], speaker=rows[0][1],
                            turns=[Turn(number=n, answer=Answer.model_validate_json(a)) for n, a in turns])

    def conversations(self, owner: str, document_id: str) -> list[tuple[str, int]]:
        """(id, number of questions), the newest last."""
        return self._read("select c.conversation_id, count(t.number) from conversations c left join turns t using (conversation_id) "
                          "where owner = ? and document_id = ? group by c.conversation_id order by c.rowid", owner, document_id)

    def add_turn(self, owner: str, conversation_id: str, answer: Answer) -> Turn:
        turn = Turn(number=len(self.conversation(owner, conversation_id).turns) + 1, answer=answer)
        self._write(("insert into turns values (?, ?, ?)", (conversation_id, turn.number, answer.model_dump_json())))
        return turn
