"""Qdrant storage. Each point holds both search representations, so they cannot drift apart."""

import threading
from contextlib import nullcontext

from qdrant_client import QdrantClient, models

from app.config import Settings
from app.models import Chunk, DocumentInfo

DENSE, BM25 = "dense", "bm25"
WRITE_BATCH = 128

Hit = tuple[Chunk, float]  # a chunk and its raw search score


class VectorStore:
    def __init__(self, settings: Settings, dimension: int) -> None:
        self._collection = settings.collection
        if settings.qdrant_url:
            self._client = QdrantClient(url=settings.qdrant_url)
            self._lock = nullcontext()
        else:
            settings.storage_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(
                path=str(settings.storage_path), force_disable_check_same_thread=True
            )
            self._lock = threading.RLock()  # the embedded database is not thread-safe
        self._ensure_collection(dimension, server=bool(settings.qdrant_url))

    def _ensure_collection(self, dimension: int, server: bool) -> None:
        if self._client.collection_exists(self._collection):
            stored = self._client.get_collection(self._collection).config.params.vectors[DENSE].size
            if stored != dimension:
                raise RuntimeError(
                    f"Collection '{self._collection}' holds {stored}-dimension vectors but the "
                    f"embedding model produces {dimension}. Set COLLECTION to a new name."
                )
            return
        self._client.create_collection(
            self._collection,
            vectors_config={
                DENSE: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
            },
            # Qdrant keeps the IDF (word rarity) half of BM25 up to date as documents change.
            sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if server:
            self._client.create_payload_index(
                self._collection, "doc_id", models.PayloadSchemaType.KEYWORD
            )

    def is_current(self, doc_id: str, doc_hash: str) -> bool:
        """True only if this exact version is fully stored, so an interrupted write is retried."""
        with self._lock:
            points, _ = self._client.scroll(self._collection, _match(doc_id=doc_id), limit=1)
            if not points:
                return False
            expected = points[0].payload["chunk_count"]
            total = self._client.count(self._collection, _match(doc_id=doc_id)).count
            current = self._client.count(
                self._collection, _match(doc_id=doc_id, doc_hash=doc_hash)
            ).count
        return total == current == expected

    def replace_document(
        self,
        chunks: list[Chunk],
        doc_hash: str,
        dense: list[list[float]],
        sparse: list[models.SparseVector],
    ) -> None:
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={DENSE: d, BM25: s},
                payload=chunk.model_dump() | {"doc_hash": doc_hash, "chunk_count": len(chunks)},
            )
            for chunk, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        with self._lock:
            for start in range(0, len(points), WRITE_BATCH):
                self._client.upsert(self._collection, points[start : start + WRITE_BATCH])
            # Old chunks go last, so the document stays searchable throughout the update.
            stale = _match(doc_id=chunks[0].doc_id)
            stale.must_not = [models.HasIdCondition(has_id=[p.id for p in points])]
            self._client.delete(self._collection, models.FilterSelector(filter=stale))

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if not self._client.count(self._collection, _match(doc_id=doc_id)).count:
                return False
            self._client.delete(
                self._collection, models.FilterSelector(filter=_match(doc_id=doc_id))
            )
        return True

    def search_dense(self, vector: list[float], limit: int) -> list[Hit]:
        return self._search(vector, DENSE, limit)

    def search_bm25(self, vector: models.SparseVector, limit: int) -> list[Hit]:
        # A query made only of stop words has nothing to look up.
        return self._search(vector, BM25, limit) if vector.indices else []

    def _search(self, query, using: str, limit: int) -> list[Hit]:
        with self._lock:
            found = self._client.query_points(
                self._collection, query=query, using=using, limit=limit
            )
        return [(Chunk.model_validate(p.payload), p.score) for p in found.points]

    def list_documents(self) -> list[DocumentInfo]:
        # Every document has exactly one chunk with index 0.
        documents, offset = [], None
        while True:
            with self._lock:
                points, offset = self._client.scroll(
                    self._collection, _match(index=0), limit=256, offset=offset
                )
            documents += [
                DocumentInfo(
                    doc_id=p.payload["doc_id"],
                    source=p.payload["source"],
                    chunks=p.payload["chunk_count"],
                )
                for p in points
            ]
            if offset is None:
                return sorted(documents, key=lambda d: d.source)

    def close(self) -> None:
        self._client.close()


def _match(**fields) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in fields.items()
        ]
    )
