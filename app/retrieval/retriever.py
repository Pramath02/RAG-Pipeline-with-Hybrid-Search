"""Hybrid retrieval: two searches, rank fusion, then a precise rerank of the shortlist."""

import re

from app.config import Settings
from app.models import RetrievedChunk
from app.retrieval.encoders import Encoders
from app.retrieval.store import Hit, VectorStore

# Codes such as ERR-4012 or LR-GF-221. Three digits or more, so "GPT-4" is not treated as a code.
CODE = re.compile(r"\b[a-z]+-(?:[a-z0-9]+-)*\d{3,}\b", re.IGNORECASE)


def fuse(dense: list[Hit], bm25: list[Hit], k: int) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists a chunk is in."""
    merged: dict[str, RetrievedChunk] = {}
    for rank, (chunk, score) in enumerate(dense, start=1):
        merged[chunk.id] = RetrievedChunk(
            chunk=chunk, dense_rank=rank, dense_score=score, fusion_score=1 / (k + rank)
        )
    for rank, (chunk, _) in enumerate(bm25, start=1):
        entry = merged.setdefault(chunk.id, RetrievedChunk(chunk=chunk))
        entry.bm25_rank = rank
        entry.fusion_score += 1 / (k + rank)
    return sorted(merged.values(), key=lambda r: r.fusion_score, reverse=True)


class HybridRetriever:
    def __init__(self, encoders: Encoders, store: VectorStore, settings: Settings) -> None:
        self._encoders = encoders
        self._store = store
        self._settings = settings

    def shortlist(self, question: str) -> list[RetrievedChunk]:
        limit = self._settings.candidates
        dense = self._store.search_dense(self._encoders.dense_query(question), limit)
        bm25 = self._store.search_bm25(self._encoders.sparse_query(question), limit)
        return fuse(dense, bm25, self._settings.rrf_k)

    def rank(self, question: str) -> list[RetrievedChunk]:
        """The whole shortlist, best first according to the reranker."""
        results = self.shortlist(question)
        if not results:
            return []
        scores = self._encoders.rerank(question, [r.chunk.searchable for r in results])
        for result, score in zip(results, scores, strict=True):
            result.rerank_score = score
        return sorted(results, key=lambda r: r.rerank_score, reverse=True)

    def is_relevant(self, question: str, ranked: list[RetrievedChunk]) -> bool:
        """False when a code is unknown, or when both scores agree that nothing matches.

        Neither score separates good questions from bad ones by itself, so this check catches
        clear misses and leaves close calls to the language model.
        """
        # To a model ERR-9999 looks much like ERR-4012, but a wrong code is a harmful answer.
        codes = {code.lower() for code in CODE.findall(question)}
        if codes:
            text = "\n".join(r.chunk.searchable for r in ranked).lower()
            if not any(code in text for code in codes):
                return False
        return any(
            r.rerank_score >= self._settings.min_rerank_score
            or (r.dense_score or 0.0) >= self._settings.min_dense_score
            for r in ranked
        )
