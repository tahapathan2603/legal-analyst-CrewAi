"""Search by meaning: provisions as vectors in Qdrant.

  Embedder      text -> vector. BAAI/bge-small-en-v1.5 on this computer: 64 MB, downloaded once, free, and no
                contract text leaves the machine for it. English only. (GPT-OSS writes text and makes no vectors.)
  ClauseIndex   one or more vectors for each provision, and the nearest provisions to a question

Made when a document is added, not for each question. A point holds owner, document, provision id, number,
pages and categories, and no text: what is shown comes from the saved results, never from here. Every
search is filtered by owner and document.

A provision is never cut into pieces that stand for themselves. But the model reads at most 512 tokens, so a
long clause gets several vectors, all with the same provision id; so does the plain explanation of Phase 4,
because people ask in plain words. The best one counts.
"""

import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, Protocol
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from src.config.settings import PROJECT_ROOT
from src.conversation.clauses import Clause
from src.conversation.library import DATA_DIR

MODEL = "BAAI/bge-small-en-v1.5"
MODEL_DIR = PROJECT_ROOT / ".cache" / "embedding_model"
PIECE_CHARS = 1400  # about 370 tokens of English legal text, so nothing is cut off silently
_ENDS = re.compile(r"(?<=[.;:\n])\s+")


class SearchUnavailable(RuntimeError):
    """Search by meaning does not work now. Nothing may be concluded from the missing result."""


class Embedder(Protocol):
    name: str
    size: int

    def embed(self, texts: Sequence[str], question: bool = False) -> list[list[float]]: ...


class LocalEmbedder:
    name, size = MODEL, 384

    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from fastembed import TextEmbedding  # takes a second, so only when it is needed
            try:
                self._model = TextEmbedding(MODEL, cache_dir=str(MODEL_DIR), local_files_only=True)
            except Exception:  # not downloaded yet
                try:
                    self._model = TextEmbedding(MODEL, cache_dir=str(MODEL_DIR))
                except Exception as error:
                    raise SearchUnavailable(f"The embedding model could not be loaded ({type(error).__name__}).") from error
        return self._model

    def embed(self, texts: Sequence[str], question: bool = False) -> list[list[float]]:
        model = self._load()
        return [v.tolist() for v in (model.query_embed(list(texts)) if question else model.embed(list(texts)))]


class Hit(NamedTuple):
    provision_id: str
    score: float


def pieces(text: str) -> list[str]:
    """The whole text, in parts that the model can read, cut at the ends of sentences."""
    out: list[str] = []
    for sentence in _ENDS.split(text):
        for part in (sentence[i:i + PIECE_CHARS] for i in range(0, len(sentence), PIECE_CHARS)):
            if out and len(out[-1]) + len(part) < PIECE_CHARS:
                out[-1] += " " + part
            else:
                out.append(part)
    return [p for p in out if p.strip()]


def texts_of(clause: Clause) -> list[str]:
    title = f"{clause.heading}: " if clause.heading else ""
    return [title + p for text in (clause.text, clause.plain) for p in pieces(text)]


class ClauseIndex:
    def __init__(self, client: QdrantClient, embedder: Embedder):
        self._db, self._embedder = client, embedder
        self._name = "clauses-" + re.sub(r"\W+", "-", embedder.name)  # another model makes other vectors: its own collection
        self._guard(self._create)

    def _create(self) -> None:
        if not self._db.collection_exists(self._name):
            self._db.create_collection(self._name, vectors_config=models.VectorParams(size=self._embedder.size, distance=models.Distance.COSINE))
            if os.environ.get("QDRANT_URL"):  # a local folder needs no payload index
                for key in ("owner", "document_id"):
                    self._db.create_payload_index(self._name, key, models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _guard(step):
        try:
            return step()
        except SearchUnavailable:
            raise
        except Exception as error:  # the client raises its own, httpx's and plain ValueErrors
            raise SearchUnavailable(f"The vector index did not answer ({type(error).__name__}).") from error

    @staticmethod
    def _of(owner: str, document_id: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in (("owner", owner), ("document_id", document_id))])

    def save(self, owner: str, document_id: str, clauses: Sequence[Clause]) -> None:
        """Replaces everything of this document. The new vectors are made first, so a failure there leaves the old ones."""
        rows = [(c, n, text) for c in clauses for n, text in enumerate(texts_of(c))]

        def step():
            vectors = self._embedder.embed([text for _, _, text in rows]) if rows else []
            self.delete(owner, document_id)
            points = [models.PointStruct(id=str(uuid5(NAMESPACE_URL, f"{owner}/{document_id}/{c.clause_id}/{n}")), vector=v, payload={
                "owner": owner, "document_id": document_id, "provision_id": c.clause_id, "provision_ids": list(c.provision_ids), "number": c.number,
                "page_numbers": list(c.page_numbers), "categories": list(c.categories)}) for (c, n, _), v in zip(rows, vectors, strict=True)]
            if points:
                self._db.upsert(self._name, points, wait=True)
        self._guard(step)

    def delete(self, owner: str, document_id: str) -> None:
        self._guard(lambda: self._db.delete(self._name, models.FilterSelector(filter=self._of(owner, document_id)), wait=True))

    def count(self, owner: str, document_id: str) -> int:
        return self._guard(lambda: self._db.count(self._name, count_filter=self._of(owner, document_id), exact=True).count)

    def search(self, owner: str, document_id: str, question: str, limit: int = 8) -> list[Hit]:
        """The nearest provisions of this document, the best first, each once."""
        def step():
            vector = self._embedder.embed([question], question=True)[0]
            found = self._db.query_points_groups(self._name, group_by="provision_id", query=vector, query_filter=self._of(owner, document_id), limit=limit, group_size=1)
            return [Hit(g.hits[0].payload["provision_id"], g.hits[0].score) for g in found.groups]
        return self._guard(step)


def open_index(folder: Path = DATA_DIR, embedder: Embedder | None = None) -> ClauseIndex:
    """A local folder. With QDRANT_URL (and QDRANT_API_KEY) set, that server instead."""
    url = os.environ.get("QDRANT_URL")
    try:
        client = QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY")) if url else QdrantClient(path=str(folder / "vectors"))
    except Exception as error:
        raise SearchUnavailable("The vector index could not be opened. Is another chat still running? Only one program at a time can use the folder.") from error
    return ClauseIndex(client, embedder or LocalEmbedder())
