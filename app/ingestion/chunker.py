"""Pack sections into chunks that fit the embedding model, cutting only at natural boundaries."""

import re
import uuid
from collections.abc import Callable

from app.models import Chunk, Section

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
NAMESPACE = uuid.UUID("6f0c1c52-6d3e-4f0e-9d7b-0b8f3f1f7a11")

CountTokens = Callable[[str], int]
Piece = tuple[str, str]  # (separator placed before the text, text)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for line in text.split("\n") for s in SENTENCE_END.split(line) if s.strip()]


def document_id(source: str) -> str:
    return str(uuid.uuid5(NAMESPACE, source))


def chunk_sections(
    sections: list[Section], source: str, max_tokens: int, count_tokens: CountTokens
) -> list[Chunk]:
    doc_id = document_id(source)
    chunks: list[Chunk] = []
    for section in sections:
        # The heading is embedded with the body, so it uses part of the budget (at most half).
        budget = max(max_tokens - count_tokens(section.heading), max_tokens // 2)
        for text in _pack(_pieces(section.text, budget, count_tokens), budget, count_tokens):
            index = len(chunks)
            chunks.append(
                Chunk(
                    # Same content gives the same id, so ingesting twice cannot duplicate.
                    id=str(uuid.uuid5(NAMESPACE, f"{doc_id}:{index}:{section.heading}:{text}")),
                    doc_id=doc_id,
                    source=source,
                    index=index,
                    text=text,
                    heading=section.heading,
                    page=section.page,
                )
            )
    return chunks


def _pieces(text: str, budget: int, count: CountTokens) -> list[Piece]:
    """Break text into paragraphs; break only oversized paragraphs further."""
    pieces: list[Piece] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if count(paragraph) <= budget:
            pieces.append(("\n\n", paragraph))
            continue
        separator = "\n\n"
        for line in filter(str.strip, paragraph.split("\n")):  # keeps table rows and lists whole
            for sentence in SENTENCE_END.split(line):
                for part in _split_words(sentence, budget, count):
                    pieces.append((separator, part))
                    separator = " "
            separator = "\n"
    return pieces


def _split_words(text: str, budget: int, count: CountTokens) -> list[str]:
    """Last resort for a single 'sentence' above the budget, such as a data dump."""
    if count(text) <= budget:
        return [text]
    words = text.split()
    if len(words) > 1:
        middle = len(words) // 2
        halves = " ".join(words[:middle]), " ".join(words[middle:])
    else:
        middle = len(text) // 2
        halves = text[:middle], text[middle:]
    return [part for half in halves for part in _split_words(half, budget, count)]


def _pack(pieces: list[Piece], budget: int, count: CountTokens) -> list[str]:
    chunks: list[str] = []
    current = ""
    for separator, piece in pieces:
        candidate = f"{current}{separator}{piece}" if current else piece
        if count(candidate) <= budget:
            current = candidate
            continue
        chunks.append(current)
        # Repeat the last sentence so a fact that spans the boundary stays readable.
        overlap = split_sentences(current)[-1]
        with_overlap = f"{overlap}{separator}{piece}"
        fits = count(overlap) <= budget // 4 and count(with_overlap) <= budget
        current = with_overlap if fits else piece
    if current:
        chunks.append(current)
    return chunks
