"""Check every citation in code. A claim is shown only if its evidence really exists."""

import re
import unicodedata
from collections.abc import Callable, Sequence

from app.models import Chunk, Citation, Claim, Draft, RejectedClaim

Similarity = Callable[[Sequence[tuple[str, str]]], list[float]]

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_SMALL = (
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty"
).split()
# "one" is left out because it is usually a pronoun ("one of the managers").
NUMBER_WORDS = {word: str(value) for value, word in enumerate(_SMALL, start=2)} | {
    word: str(value)
    for value, word in zip(
        range(30, 100, 10), "thirty forty fifty sixty seventy eighty ninety".split(), strict=True
    )
}
TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize(text: str) -> str:
    """Ignore differences that do not change meaning: case, spacing, curly quotes, Markdown."""
    text = unicodedata.normalize("NFKC", text).translate(TYPOGRAPHY)
    return " ".join(re.sub(r"[*`]", "", text).lower().split())


def quote_exists(quote: str, source: str) -> bool:
    # Match on word boundaries, otherwise "5 days" would be "found" inside "25 days" or "2.5 days".
    needle = re.escape(normalize(quote).strip(" .,;:\"'"))
    pattern = rf"(?<!\w)(?<!\d[.,]){needle}(?!\w)(?![.,]\d)"
    return bool(needle) and re.search(pattern, normalize(source)) is not None


def numbers(text: str) -> set[str]:
    text = normalize(text)
    digits = {match.replace(",", "") for match in NUMBER.findall(text)}
    return digits | {NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text) if w in NUMBER_WORDS}


def verify(
    draft: Draft,
    chunks: list[Chunk],
    similarity: Similarity,
    min_quote_words: int,
    min_support: float,
) -> tuple[list[Claim], list[RejectedClaim]]:
    rejected: list[RejectedClaim] = []
    grounded: list[tuple[Claim, str]] = []

    for claim in draft.claims:
        problems, valid = [], []
        for citation in claim.citations:
            problem = _citation_problem(citation, chunks, min_quote_words)
            if problem:
                problems.append(problem)
            else:
                valid.append(citation)
        if not valid:
            reason = problems[0] if problems else "No citation was given"
            rejected.append(RejectedClaim(text=claim.text, reason=reason))
            continue

        # Headings count as evidence: "ERR-4012" may appear only in the section title.
        evidence = "\n".join(f"{chunks[c.source_id - 1].heading}\n{c.quote}" for c in valid)
        missing = numbers(claim.text) - numbers(evidence)
        if missing:
            reason = f"Number not in the quoted text: {', '.join(sorted(missing))}"
            rejected.append(RejectedClaim(text=claim.text, reason=reason))
            continue
        grounded.append((Claim(text=claim.text, citations=valid), evidence))

    verified: list[Claim] = []
    scores = similarity([(claim.text, evidence) for claim, evidence in grounded])
    for (claim, _), score in zip(grounded, scores, strict=True):
        if score >= min_support:
            verified.append(claim)
        else:
            reason = "The quote is real but is not about this claim"
            rejected.append(RejectedClaim(text=claim.text, reason=reason))
    return verified, rejected


def _citation_problem(citation: Citation, chunks: list[Chunk], min_words: int) -> str | None:
    if not 1 <= citation.source_id <= len(chunks):
        return f"Source {citation.source_id} does not exist"
    if len(re.findall(r"\w+", citation.quote)) < min_words:
        return "The quote is too short to be evidence"
    if not quote_exists(citation.quote, chunks[citation.source_id - 1].text):
        return "The quote does not appear in the cited source"
    return None
