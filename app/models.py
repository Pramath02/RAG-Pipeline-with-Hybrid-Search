"""Data shapes shared between pipeline stages."""

from enum import StrEnum

from pydantic import BaseModel, Field


class Section(BaseModel):
    """A stretch of a document under one heading (or on one PDF page)."""

    text: str
    heading: str = ""
    page: int | None = None


class Chunk(BaseModel):
    """The unit that is indexed, retrieved and cited."""

    id: str
    doc_id: str
    source: str
    index: int
    text: str
    heading: str = ""
    page: int | None = None

    @property
    def searchable(self) -> str:
        """Heading plus body: a body often makes no sense without its heading."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    chunks: int


class IngestResult(DocumentInfo):
    status: str  # "indexed" or "unchanged"


class RetrievedChunk(BaseModel):
    """A chunk plus the position each stage gave it, so a result can be explained."""

    chunk: Chunk
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    fusion_score: float = 0.0
    rerank_score: float | None = None


class Citation(BaseModel):
    source_id: int = Field(description="Number of the source the quote is copied from")
    quote: str = Field(description="Words copied exactly from that source")


class Claim(BaseModel):
    text: str = Field(description="One factual statement that helps answer the question")
    citations: list[Citation]


class Draft(BaseModel):
    """What a generator returns. Nothing in it is trusted until it has been verified."""

    answerable: bool = Field(description="False if the sources do not answer the question")
    claims: list[Claim]


class RejectedClaim(BaseModel):
    text: str
    reason: str


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NO_RELEVANT_SOURCES = "no_relevant_sources"
    NOT_IN_SOURCES = "not_in_sources"
    VERIFICATION_FAILED = "verification_failed"


class Answer(BaseModel):
    status: AnswerStatus
    message: str
    claims: list[Claim] = []
    rejected: list[RejectedClaim] = []
    sources: list[RetrievedChunk] = []  # source_id 1 is sources[0]
    mode: str
    timings_ms: dict[str, int] = {}
