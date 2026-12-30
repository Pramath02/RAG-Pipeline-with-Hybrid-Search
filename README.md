<div align="center">

# RAG Pipeline with Hybrid Search

**Ask questions about your company's documents. Get answers with quotes that are checked against the source.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?logo=qdrant&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [API](#api) · [Specification](docs/SPEC.md)

<img src="docs/images/screenshot.png" alt="A question about error code ERR-4012, answered with highlighted quotes from the robot manual" width="820">

</div>

## Why this exists

Language models have never read your internal documents, and they guess when they do not know. Retrieval-augmented generation (RAG) fixes the first problem by finding relevant passages and giving them to the model. This project also works on the second.

| A basic document chatbot | This project |
|---|---|
| Searches by meaning only and misses exact terms such as `ERR-4012` | Searches by meaning **and** by keyword, then reranks the results |
| Cuts text every N characters, often mid-fact | Splits along headings, paragraphs and sentences |
| Shows whatever sources the model names | Checks in code that each quote exists and its numbers match |
| Always answers something | Can refuse at three separate points |
| "It seems to work" | Measured on labelled questions, with the misses published |

## Quick start

No API key is needed. Without one, the app replies with the best-matching sentences from your documents.

**With Docker**

```bash
git clone https://github.com/Pramath02/RAG-Pipeline-with-Hybrid-Search.git
cd RAG-Pipeline-with-Hybrid-Search
docker compose up --build -d --wait
docker compose exec api python -m app.ingest data/sample_docs
```

**With Python**, using [uv](https://docs.astral.sh/uv/)

```bash
uv sync
uv run python -m app.ingest data/sample_docs   # the first run downloads about 200 MB of models
uv run uvicorn app.main:app
```

Open **http://localhost:8000**. Interactive API docs are at `/docs`.

**To have a language model write the answers**, copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and restart. The passages found for each question are then sent to that provider.

## How it works

```mermaid
flowchart LR
  Q([Question]) --> D[Meaning search<br/>dense vectors]
  Q --> K[Keyword search<br/>BM25]
  D --> F[Merge rankings<br/>RRF]
  K --> F
  F --> R[Rerank<br/>cross-encoder]
  R --> G{Relevant?}
  G -- yes --> L[Write claims<br/>with quotes]
  G -- no --> X([Refuse])
  L --> V{Quotes<br/>verified?}
  V -- yes --> A([Answer])
  V -- no --> X
```

1. **Split.** Documents are cut into passages of up to 300 tokens along their own headings and paragraphs.
2. **Search twice.** Meaning search connects "vacation" to "annual leave". Keyword search finds `ERR-4012` exactly.
3. **Merge.** Reciprocal Rank Fusion combines the two lists by position, because their scores are not comparable.
4. **Rerank.** A slower, more accurate model reads each shortlisted passage together with the question.
5. **Answer.** The language model returns separate claims, each with a word-for-word quote.
6. **Verify.** Code checks every quote. Claims that fail are removed and listed separately.

The reasons behind each choice, and the alternatives rejected, are in the [specification](docs/SPEC.md).

### What verification catches

| Problem | Caught |
|---|:---:|
| Quote was invented or edited | ✅ |
| Number in the claim differs from the quote | ✅ |
| `5 days` "found" inside `25 days` | ✅ |
| Real quote, unrelated claim | ✅ |
| Claim says the opposite of its own quote | ❌ |

The last row is a known gap. Closing it needs a model trained to judge whether one text supports another.

## Results

Measured on 15 **held-out** questions, written after the models and thresholds had been chosen.

| Strategy | Right passage first | Right passage in top 5 | MRR |
|---|:---:|:---:|:---:|
| Keyword only | 73% | 87% | 0.780 |
| Meaning only | 73% | 93% | 0.802 |
| Hybrid | 67% | 100% | 0.789 |
| **Hybrid + rerank** | **80%** | **100%** | **0.856** |

*MRR (mean reciprocal rank) is 1.0 when the right passage always comes first.*

**What the numbers say**

- Merging alone does not put the best passage first more often. It makes sure the passage is on the shortlist, and reranking then moves it up.
- On questions phrased in everyday words, meaning search alone ranked better (0.950 against 0.783). The full pipeline wins overall because it also handles exact codes (1.000 against 0.507).
- No answerable question was refused. Offline mode refused 6 of 10 unanswerable ones, **below the 80% target**, because it cannot judge whether a related sentence really answers the question.
- Answer quality with a language model has **not** been measured yet.

The sample set is small and was written for this project, so expect different numbers on your documents. Reproduce these with:

```bash
uv run python -m eval.run                  # held-out questions
uv run python -m eval.run --split tuning   # questions used to choose the settings
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/ask` | Answer with verified citations |
| `POST` | `/api/search` | Passages only, with the rank from each stage |
| `POST` | `/api/documents` | Upload a `.md`, `.txt` or `.pdf` file |
| `GET` | `/api/documents` | List documents |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document |
| `GET` | `/api/health` | Status and answer mode |

```bash
curl localhost:8000/api/ask -H "Content-Type: application/json" \
  -d '{"question": "How much vacation do I get?"}'
```

<details>
<summary>Example response (shortened)</summary>

```json
{
  "status": "answered",
  "claims": [
    {
      "text": "Full-time employees receive 25 days of paid annual leave each year, in addition to public holidays.",
      "citations": [
        {
          "source_id": 1,
          "quote": "Full-time employees receive 25 days of paid annual leave each year, in addition to public holidays."
        }
      ]
    }
  ],
  "rejected": [],
  "mode": "extractive"
}
```

</details>

## Configuration

Set these as environment variables or in `.env`. The full list is in [app/config.py](app/config.py).

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | not set | Turns on language model answers |
| `OPENAI_BASE_URL` | not set | Use another OpenAI-compatible server |
| `LLM_MODEL` | `gpt-4o` | Model that writes the answers |
| `API_KEY` | not set | Required in the `X-API-Key` header when set |
| `QDRANT_URL` | not set | Qdrant server; without it, data is stored in `storage/` |
| `CHUNK_TOKENS` | `300` | Largest passage size |
| `TOP_K` | `5` | Passages used for an answer |

## Project structure

```
app/
├── ingestion/     parse files, split them into passages
├── retrieval/     local models, Qdrant storage, hybrid search
├── generation/    write claims, verify citations
├── static/        web page
├── pipeline.py    connects the stages
└── main.py        HTTP API
eval/              labelled questions and the measuring script
tests/             fast tests, no downloads needed
docs/              specification and plan
```

```bash
uv run pytest         # tests
uv run ruff check .   # code style
```

## Limitations

- English only. Scanned PDFs need text recognition first.
- Files are identified by name, so uploading the same name replaces the earlier version.
- Everyone who can reach the app can search every document. Set `API_KEY` before exposing it to a network.
- Each question is independent. There is no chat history.

The sample documents describe Lumora Robotics, a fictional company.
