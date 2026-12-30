# Technical Specification

**System:** question answering over a company's internal documents, with hybrid retrieval and verified citations.

## 1. Problem

Employees ask questions whose answers are spread over handbooks, runbooks and policies. A language model alone has never seen those documents and will invent plausible answers. A basic "embed the PDF and ask" chatbot fails in three ways that matter:

| Failure | Example | Design response |
|---|---|---|
| Misses exact terms | Searching `ERR-4012` returns text about errors in general | Keyword search runs beside semantic search |
| Misses paraphrases | "time off" does not match "annual leave" | Semantic search runs beside keyword search |
| Sounds right, is wrong | Cites a page that does not say what is claimed | Every citation is checked in code before the user sees it |

## 2. Goals and non-goals

**Goals**

1. Find the right passage for both exact-term and paraphrased questions.
2. Show only claims backed by a quote that really exists in a source document.
3. Refuse when the documents do not contain the answer.
4. Prove quality with a repeatable evaluation.
5. Run with one command, and run without a paid API key.

**Non-goals for v1:** per-user document permissions, multi-turn chat memory, scanned-image OCR, languages other than English, and agentic multi-step retrieval.

## 3. Architecture

```mermaid
flowchart LR
  subgraph Ingest
    F[File] --> P[Parse] --> C[Chunk] --> E[Encode dense + BM25] --> Q[(Qdrant)]
  end
  subgraph Ask
    U[Question] --> D[Dense search]
    U --> B[BM25 search]
    D --> R[RRF fusion]
    B --> R
    R --> X[Cross-encoder rerank]
    X --> G{Relevant enough?}
    G -- no --> N[Refuse]
    G -- yes --> L[Generate claims + quotes]
    L --> V[Verify citations]
    V --> A[Answer]
  end
  Q -.-> D
  Q -.-> B
```

Each stage is a small module with one job. `pipeline.py` is the only place that knows the order.

## 4. Key decisions

### 4.1 Chunking: follow the document's structure
Split on headings first, then pack paragraphs up to a token budget. Split inside a paragraph only when it exceeds the budget, and then at sentence boundaries.

- **Budget: 300 tokens, counted with the embedding model's own tokenizer.** The embedding model silently ignores text past 512 tokens, and the reranker must fit question and passage into 512 together. 300 leaves headroom.
- **Overlap: one trailing sentence**, only between chunks of the same section, so a fact on a boundary is not orphaned.
- **Heading path is included in the searchable text** (`Leave Policy > Parental leave`). A chunk saying "16 weeks, fully paid" is not findable without it. It is stored separately from the body so quotes are checked against real document text.

*Rejected:* fixed-size character windows (cut facts in half); LLM-driven chunking (slow, costly, not reproducible).

### 4.2 One store for both indexes
Each Qdrant point holds a dense vector, a BM25 sparse vector and the text. A document is added or removed from both indexes in the same write.

*Rejected:* an in-memory BM25 index beside the vector database. It drifts out of sync, must be rebuilt on restart, and gives different results per server process.

### 4.3 Fusion: Reciprocal Rank Fusion
`score(d) = Σ 1 / (60 + rank(d))`. BM25 scores are unbounded and cosine scores sit between -1 and 1, so adding them requires normalisation that breaks from query to query. RRF uses only positions, so there is nothing to tune.

Fusion runs in the application, not the database, so a response can report the rank each retriever gave a passage. That makes bad results debuggable.

### 4.4 Reranking: precise, but only on a shortlist
The first stage encodes question and passage separately: fast, but approximate. A cross-encoder reads them together: accurate, but too slow for a whole corpus. So the first stage retrieves 20 from each index, and the cross-encoder orders the merged shortlist and keeps 5.

The model was chosen by measurement on the 30 tuning questions:

| Reranker | Right passage first | In top 5 | MRR |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 (first choice) | 87% | 93% | 0.901 |
| **ms-marco-MiniLM-L-12-v2** | **90%** | **97%** | **0.925** |
| jina-reranker-v1-turbo-en | 60% | 100% | 0.744 |
| bge-reranker-v2-m3 (int8) | 90% | 97% | 0.933 |

The last one is marginally better but took more than five times as long per question as L-12 on a laptop CPU.

### 4.5 Citations: verify quotes, not footnote numbers
The model returns structured data, not prose: a list of claims, each with a source id and a **verbatim quote**. Code then checks each citation:

1. **Source exists:** the id is one we supplied.
2. **Quote exists:** the quote appears in that source, ignoring case, whitespace and typographic punctuation. Very short quotes are rejected.
3. **Numbers match:** every number in the claim appears in its quotes.
4. **Quote is about the claim:** embedding similarity is above a threshold.

Claims that fail are removed and reported separately. If none survive, the system refuses.

*Known limit:* this proves a quote is real and on topic. It does not prove logical entailment; a claim that negates its own quote can pass. An entailment model is the natural next step.

### 4.6 Refusal: three gates
1. Before the LLM is called: the question names a code such as `ERR-9999` that no retrieved passage contains, **or** both the rerank score and the dense score are weak.
2. The model reports that the sources do not answer the question.
3. No claim survives verification.

The first design used the rerank score alone. Evaluation showed it wrongly refused 17 of 30 answerable questions, because the reranker scores everyday phrasing very low even when it ranks the right passage first. Requiring both signals to be weak reduced that to 0. Gate 1 is therefore deliberately permissive, and close calls are left to gate 2.

Offline mode has no gate 2, so it refuses less often. Its answers carry a notice saying so.

### 4.7 No token streaming
Text cannot be verified before it is complete. Showing unverified text and retracting it would defeat the purpose, so answers arrive whole.

### 4.8 LLM is optional
With an API key, an OpenAI model writes the answer. Without one, an extractive mode returns the best matching sentences verbatim. Both produce the same claim structure and pass through the same verifier. A configurable base URL supports any OpenAI-compatible server.

### 4.9 Small local models
Embedding (`bge-small-en-v1.5`) and reranking (`ms-marco-MiniLM-L-12-v2`) run on CPU through ONNX. No PyTorch, so the image is smaller, and document text leaves the machine only when an LLM is configured.

## 5. Data model

| Field | Purpose |
|---|---|
| `id` | UUID derived from document, position and text: re-ingesting is idempotent |
| `doc_id`, `source` | Identity and display name of the file |
| `doc_hash` | Hash of the file and chunk settings; unchanged files are skipped |
| `heading`, `page` | Shown in citations |
| `text`, `index` | Chunk body and position |

**Update order:** write new chunks, then delete stale ones. A document never disappears mid-update.

## 6. API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/ask` | Answer with verified citations |
| `POST` | `/api/search` | Retrieval only, with rank from each stage |
| `POST` | `/api/documents` | Upload `.md`, `.txt` or `.pdf` |
| `GET` | `/api/documents` | List documents |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document |
| `GET` | `/api/health` | Status and active answer mode |

Errors: `401` bad key, `404` unknown document, `413` too large, `415` unsupported type, `422` invalid input or no readable text, `502` LLM provider failure.

## 7. Security

- **Prompt injection:** documents are untrusted. They are delimited, the model is told to treat them as data, it has no tools, and its output is shown only if verification passes. This limits the damage; it does not make injection impossible.
- **Uploads:** size cap, type allow-list, and file names never used as disk paths.
- **UI:** document and model text is inserted as text, never as HTML.
- **Access:** optional shared API key. Secrets come only from environment variables.

## 8. Quality targets

Measured on the fictional sample corpus with `python -m eval.run`.

Results are for the held-out questions in offline mode.

| Metric | Target | Result |
|---|---|---|
| Right passage in top 5 (hybrid + rerank) | ≥ 95% | 100% (15/15) ✅ |
| Mean reciprocal rank vs. either retriever alone | Not lower | 0.856 vs. 0.802 and 0.780 ✅ |
| Unanswerable questions refused | ≥ 80% | 60% (6/10) ❌ |
| Fabricated quotes and wrong numbers caught | 100% | 7/7 ✅ |

The refusal target is missed offline. With an LLM, gate 2 applies as well, but that has not been measured.

The corpus is small and written for this project. Results show that the parts work together; they do not predict accuracy on other documents.

## 9. Scaling path

| Pressure | Change |
|---|---|
| Larger corpus | Qdrant server is already supported through `QDRANT_URL` |
| Slow uploads | Move ingestion to a background queue |
| More traffic | Add API replicas; with a Qdrant server the API holds no state |
| Per-user access | Store an access list on each chunk and filter inside the search |
| Stricter accuracy | Add an entailment model to verification |
