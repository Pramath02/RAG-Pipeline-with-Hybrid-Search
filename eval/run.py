"""Measure retrieval, refusal and citation checking on the sample documents.

Usage: python -m eval.run [--split held_out|tuning] [--scores]

Models and thresholds were chosen by looking at "tuning". "held_out" was written afterwards and
not used for any choice, so it is the fairer number and the default.
"""

import argparse
import functools
import json
import tempfile
from pathlib import Path

from app.config import Settings
from app.generation.verifier import normalize, verify
from app.models import AnswerStatus, Chunk, Citation, Claim, Draft
from app.pipeline import RagPipeline

ROOT = Path(__file__).parent.parent
DOCS = ROOT / "data" / "sample_docs"
DEPTH = 10


def rank_of_answer(chunks: list[Chunk], case: dict) -> int | None:
    """Position of the first chunk that really contains the answer, not just the right file."""
    evidence = normalize(case["evidence"])
    for rank, chunk in enumerate(chunks[:DEPTH], start=1):
        if chunk.source == case["source"] and evidence in normalize(chunk.text):
            return rank
    return None


def retrieval(pipeline: RagPipeline, cases: list[dict]) -> dict[str, list[int | None]]:
    encoders, store, retriever = pipeline.encoders, pipeline.store, pipeline.retriever
    ranks: dict[str, list[int | None]] = {
        name: [] for name in ("BM25 only", "Dense only", "Hybrid (RRF)", "Hybrid + rerank")
    }
    for case in cases:
        question = case["question"]
        shortlist = retriever.shortlist(question)
        rankings = (
            [c for c, _ in store.search_bm25(encoders.sparse_query(question), DEPTH)],
            [c for c, _ in store.search_dense(encoders.dense_query(question), DEPTH)],
            [r.chunk for r in shortlist],
            [r.chunk for r in retriever.rank(question)],
        )
        for name, chunks in zip(ranks, rankings, strict=True):
            ranks[name].append(rank_of_answer(chunks, case))
    return ranks


def print_retrieval(ranks: dict[str, list[int | None]], cases: list[dict]) -> None:
    for kind in ("all", "exact", "paraphrase"):
        chosen = [i for i, c in enumerate(cases) if kind in ("all", c["type"])]
        print(f"\nRetrieval: {kind} ({len(chosen)} questions)")
        print(f"  {'strategy':<18}{'hit@1':>8}{'hit@5':>8}{'MRR@10':>8}")
        for name, values in ranks.items():
            picked = [values[i] for i in chosen]
            hit = [sum(r is not None and r <= k for r in picked) / len(picked) for k in (1, 5)]
            mrr = sum(1 / r for r in picked if r) / len(picked)
            print(f"  {name:<18}{hit[0]:>8.0%}{hit[1]:>8.0%}{mrr:>8.3f}")


def answers(pipeline: RagPipeline, data: dict) -> None:
    refused, correct = [], []
    for case in data["answerable"]:
        answer = pipeline.ask(case["question"])
        if answer.status is not AnswerStatus.ANSWERED:
            refused.append(case["question"])
        elif any(
            normalize(case["evidence"]) in normalize(citation.quote)
            for claim in answer.claims
            for citation in claim.citations
        ):
            correct.append(case["question"])
    answered = [q for q in data["unanswerable"] if pipeline.ask(q).status is AnswerStatus.ANSWERED]
    total, unknown = len(data["answerable"]), len(data["unanswerable"])
    print(f"\nAnswers (mode: {pipeline.generator.mode})")
    print(f"  expected evidence quoted    {len(correct)}/{total}")
    print(f"  wrongly refused             {len(refused)}/{total}  {refused or ''}")
    print(f"  unanswerable, refused       {unknown - len(answered)}/{unknown}")
    if answered:
        print(f"  unanswerable, but answered  {answered}")


def verification(pipeline: RagPipeline, chunks: list[Chunk], cases: list[dict]) -> None:
    results: dict[str, list[bool]] = {}
    for case in cases:
        # Cite the chunk that holds the quote; an invented quote has none, so any chunk will do.
        home = next((c for c in chunks if normalize(case["quote"]) in normalize(c.text)), chunks[0])
        claim = Claim(text=case["claim"], citations=[Citation(source_id=1, quote=case["quote"])])
        accepted, _ = verify(
            Draft(answerable=True, claims=[claim]),
            [home],
            pipeline.encoders.similarity,
            pipeline.settings.min_quote_words,
            pipeline.settings.min_support,
        )
        kind = "valid claims accepted" if case["valid"] else f"{case['kind']} caught"
        results.setdefault(kind, []).append(bool(accepted) == case["valid"])
    print("\nCitation verification")
    for kind, outcomes in results.items():
        print(f"  {kind:<28}{sum(outcomes)}/{len(outcomes)}")


def print_scores(pipeline: RagPipeline, data: dict, verification_cases: list[dict]) -> None:
    """Raw scores, for choosing MIN_RERANK_SCORE, MIN_DENSE_SCORE and MIN_SUPPORT."""
    print("\nBest rerank | best dense | answerable | question")
    questions = [("yes", c["question"]) for c in data["answerable"]]
    questions += [("no", q) for q in data["unanswerable"]]
    for answerable, question in questions:
        ranked = pipeline.retriever.rank(question)
        dense = max(r.dense_score or 0.0 for r in ranked)
        print(f"  {ranked[0].rerank_score:7.2f}  {dense:.3f}  {answerable:<4} {question}")
    print("\nClaim/quote similarity | type | claim")
    scores = pipeline.encoders.similarity([(c["claim"], c["quote"]) for c in verification_cases])
    for score, case in zip(scores, verification_cases, strict=True):
        print(f"  {score:.3f}  {case.get('kind', 'valid'):<17} {case['claim']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", action="store_true", help="also print raw scores")
    parser.add_argument("--split", choices=("held_out", "tuning"), default="held_out")
    options = parser.parse_args()
    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text())
    data, verification_cases = dataset[options.split], dataset["verification"]

    with tempfile.TemporaryDirectory() as folder:  # never touches your real index
        pipeline = RagPipeline(Settings(storage_path=Path(folder), qdrant_url=None))
        for path in sorted(DOCS.iterdir()):
            pipeline.ingest(path.name, path.read_bytes())
        # Reranking dominates the run time and several checks need it: do it once per question.
        pipeline.retriever.rank = functools.cache(pipeline.retriever.rank)
        hits = pipeline.store.search_dense(pipeline.encoders.dense_query("all"), 1000)
        chunks = [chunk for chunk, _ in hits]
        documents = len(pipeline.list_documents())
        print(f"Split: {options.split}. {documents} documents, {len(chunks)} chunks")

        print_retrieval(retrieval(pipeline, data["answerable"]), data["answerable"])
        answers(pipeline, data)
        verification(pipeline, chunks, verification_cases)
        if options.scores:
            print_scores(pipeline, data, verification_cases)
        pipeline.close()


if __name__ == "__main__":
    main()
