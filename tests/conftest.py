"""Small deterministic stand-ins, so tests need no downloads and run in seconds."""

import re
import zlib

import pytest
from qdrant_client.models import SparseVector

from app.config import Settings
from app.models import Draft
from app.pipeline import RagPipeline

HANDBOOK = b"""# Handbook
## Leave
Employees receive 25 days of paid leave each year.
## Remote work
Staff may work from home three days per week.
"""


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class FakeEncoders:
    """Word overlap instead of neural models."""

    dimension = 64

    def count_tokens(self, text):
        return len(tokens(text))

    def dense_query(self, text):
        vector = [0.01] * self.dimension
        for token in tokens(text):
            vector[zlib.crc32(token.encode()) % self.dimension] += 1.0
        return vector

    def dense(self, texts):
        return [self.dense_query(t) for t in texts]

    def sparse_query(self, text):
        indices = sorted({zlib.crc32(t.encode()) for t in tokens(text)})
        return SparseVector(indices=indices, values=[1.0] * len(indices))

    def sparse(self, texts):
        return [self.sparse_query(t) for t in texts]

    def rerank(self, query, texts):
        wanted = set(tokens(query))
        return [len(wanted & set(tokens(t))) - 0.5 for t in texts]

    def similarity(self, pairs):
        return [1.0 if set(tokens(a)) & set(tokens(b)) else 0.0 for a, b in pairs]


class ScriptedGenerator:
    """Returns a prepared draft, playing the part of a good or a misbehaving LLM."""

    mode = "scripted"
    notice = ""

    def __init__(self):
        self.draft = Draft(answerable=False, claims=[])
        self.calls = 0

    def generate(self, question, chunks):
        self.calls += 1
        return self.draft


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        qdrant_url=None,
        openai_api_key=None,
        api_key=None,
        storage_path=tmp_path / "db",
        min_rerank_score=0.0,
        min_dense_score=0.99,
        min_support=0.5,
    )


@pytest.fixture
def generator():
    return ScriptedGenerator()


@pytest.fixture
def pipeline(settings, generator):
    instance = RagPipeline(settings, encoders=FakeEncoders(), generator=generator)
    yield instance
    instance.close()
