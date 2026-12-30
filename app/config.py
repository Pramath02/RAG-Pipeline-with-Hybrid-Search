"""All tunable values in one place. Each can be overridden by an environment variable or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    # Storage: a Qdrant server when a URL is given, otherwise an embedded database on disk.
    qdrant_url: str | None = None
    storage_path: Path = Path("storage/qdrant")
    collection: str = "documents"

    # Local models (downloaded once, then run on CPU).
    model_cache: Path = Path(".cache/models")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"

    # Chunking, measured in embedding-model tokens.
    chunk_tokens: int = 300

    # Retrieval.
    candidates: int = 20  # taken from each of the two searches
    rrf_k: int = 60
    top_k: int = 5  # passages kept after reranking
    # A question is refused early only if BOTH relevance signals are weak. See SPEC section 4.6.
    min_rerank_score: float = 0.0
    min_dense_score: float = 0.59

    # Citation verification.
    min_quote_words: int = 3
    min_support: float = 0.6

    # Answer generation. Without a key the app answers with extracted sentences.
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    llm_model: str = "gpt-4o"
    llm_timeout: float = 30.0

    # API.
    api_key: str | None = None
    max_upload_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
