"""The local models: dense embeddings, BM25 sparse vectors and the cross-encoder reranker."""

from collections.abc import Sequence

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client.models import SparseVector

from app.config import Settings

# Typical chunk length after stop words are removed; BM25 uses it to normalise for length.
BM25_AVERAGE_LENGTH = 100.0


class Encoders:
    def __init__(self, settings: Settings) -> None:
        cache = str(settings.model_cache)
        self._dense = TextEmbedding(settings.embedding_model, cache_dir=cache)
        self._bm25 = SparseTextEmbedding(
            "Qdrant/bm25", cache_dir=cache, avg_len=BM25_AVERAGE_LENGTH
        )
        self._reranker = TextCrossEncoder(settings.reranker_model, cache_dir=cache)
        self.dimension = len(self.dense_query("dimension probe"))

    def count_tokens(self, text: str) -> int:
        return self._dense.token_count(text) if text else 0

    def dense(self, texts: Sequence[str]) -> list[list[float]]:
        # Small batches: padding to the longest text makes large ones slow and memory hungry.
        return [v.tolist() for v in self._dense.embed(texts, batch_size=16)]

    def dense_query(self, text: str) -> list[float]:
        return next(iter(self._dense.query_embed(text))).tolist()

    def sparse(self, texts: Sequence[str]) -> list[SparseVector]:
        return [_to_sparse(v) for v in self._bm25.embed(texts)]

    def sparse_query(self, text: str) -> SparseVector:
        return _to_sparse(next(iter(self._bm25.query_embed(text))))

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        # Texts of similar length share a batch, so little time is wasted on padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        ranked = self._reranker.rerank(query, [texts[i] for i in order], batch_size=8)
        scores = dict(zip(order, ranked, strict=True))
        return [float(scores[i]) for i in range(len(texts))]

    def similarity(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Cosine similarity of each pair."""
        if not pairs:
            return []
        vectors = np.array(self.dense([text for pair in pairs for text in pair]))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors[::2] * vectors[1::2]).sum(axis=1).tolist()


def _to_sparse(embedding) -> SparseVector:
    return SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())
