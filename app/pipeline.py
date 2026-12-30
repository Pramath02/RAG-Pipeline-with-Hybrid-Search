"""The only module that knows the order of the stages."""

import hashlib
import threading
import time
from pathlib import PureWindowsPath

from app.config import Settings
from app.generation.generator import Generator, create_generator
from app.generation.verifier import verify
from app.ingestion.chunker import chunk_sections, document_id
from app.ingestion.parser import parse
from app.models import Answer, AnswerStatus, DocumentInfo, IngestResult, RetrievedChunk
from app.retrieval.encoders import Encoders
from app.retrieval.retriever import HybridRetriever
from app.retrieval.store import VectorStore

MESSAGES = {
    AnswerStatus.NO_RELEVANT_SOURCES: "I could not find anything about this in the documents.",
    AnswerStatus.NOT_IN_SOURCES: "I found related documents, but they do not answer this question.",
    AnswerStatus.VERIFICATION_FAILED: (
        "I drafted an answer but could not verify it against the documents, so it is not shown."
    ),
}


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        encoders: Encoders | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.settings = settings
        self.encoders = encoders or Encoders(settings)
        self.store = VectorStore(settings, self.encoders.dimension)
        self.retriever = HybridRetriever(self.encoders, self.store, settings)
        self.generator = generator or create_generator(settings, self.encoders)
        self._ingest_lock = threading.Lock()  # two uploads of one file must not interleave

    def ingest(self, filename: str, data: bytes) -> IngestResult:
        source = PureWindowsPath(filename).name  # drops any folder part, for / and \ alike
        doc_id = document_id(source)
        doc_hash = self._fingerprint(data)
        with self._ingest_lock:
            if self.store.is_current(doc_id, doc_hash):
                known = next(d for d in self.list_documents() if d.doc_id == doc_id)
                return IngestResult(**known.model_dump(), status="unchanged")
            chunks = chunk_sections(
                parse(source, data), source, self.settings.chunk_tokens, self.encoders.count_tokens
            )
            texts = [chunk.searchable for chunk in chunks]
            self.store.replace_document(
                chunks, doc_hash, self.encoders.dense(texts), self.encoders.sparse(texts)
            )
        return IngestResult(doc_id=doc_id, source=source, chunks=len(chunks), status="indexed")

    def _fingerprint(self, data: bytes) -> str:
        """Changes when the file or anything that affects its chunks and vectors changes."""
        recipe = f"{self.settings.chunk_tokens}:{self.settings.embedding_model}:"
        return hashlib.sha256(recipe.encode() + data).hexdigest()

    def search(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.retriever.rank(question)[: top_k or self.settings.top_k]

    def ask(self, question: str) -> Answer:
        timings: dict[str, int] = {}

        started = time.perf_counter()
        ranked = self.retriever.rank(question)
        results = ranked[: self.settings.top_k]
        timings["retrieve"] = _ms_since(started)

        def reply(status: AnswerStatus, **fields) -> Answer:
            return Answer(
                status=status,
                message=MESSAGES.get(status, self.generator.notice),
                sources=results,
                mode=self.generator.mode,
                timings_ms=timings,
                **fields,
            )

        # Gate 1: nothing relevant, so do not pay for a language model call.
        if not self.retriever.is_relevant(question, ranked):
            return reply(AnswerStatus.NO_RELEVANT_SOURCES)

        chunks = [r.chunk for r in results]
        started = time.perf_counter()
        draft = self.generator.generate(question, chunks)
        timings["generate"] = _ms_since(started)

        # Gate 2: the model says the sources do not contain the answer.
        if not draft.answerable or not draft.claims:
            return reply(AnswerStatus.NOT_IN_SOURCES)

        started = time.perf_counter()
        claims, rejected = verify(
            draft,
            chunks,
            self.encoders.similarity,
            self.settings.min_quote_words,
            self.settings.min_support,
        )
        timings["verify"] = _ms_since(started)

        # Gate 3: no claim survived verification.
        if not claims:
            return reply(AnswerStatus.VERIFICATION_FAILED, rejected=rejected)
        return reply(AnswerStatus.ANSWERED, claims=claims, rejected=rejected)

    def list_documents(self) -> list[DocumentInfo]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        return self.store.delete_document(doc_id)

    def close(self) -> None:
        self.store.close()


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
