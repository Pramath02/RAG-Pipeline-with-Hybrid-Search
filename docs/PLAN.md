# Implementation Plan

Built from the bottom up: each step can be tested before the next depends on it. Decisions and reasons are in [SPEC.md](SPEC.md).

| # | Step | Done when |
|---|---|---|
| 1 | Project skeleton, spec, plan | Dependencies install from the lock file |
| 2 | Configuration and data models | Every tunable value is an environment variable |
| 3 | Parsing and chunking | No chunk exceeds the budget; no text is lost |
| 4 | Encoders and vector store | One write updates both indexes; re-ingest creates no duplicates |
| 5 | Hybrid retrieval | Response shows dense, BM25, fused and rerank positions |
| 6 | Answer generation | LLM and offline modes return the same structure |
| 7 | Citation verification | Fake quotes, wrong numbers and unknown sources are rejected |
| 8 | Pipeline and API | Upload, ask, list and delete work over HTTP |
| 9 | Web interface | A question can be asked and its evidence inspected in a browser |
| 10 | Evaluation | One command compares retrieval strategies and prints real numbers |
| 11 | Docker | `docker compose up` gives a working system |
| 12 | README and CI | A newcomer can run it from the README alone |

## Main risks

| Risk | Mitigation |
|---|---|
| Refusal threshold too strict or too loose | Set it from measured score distributions, not by guess |
| Embedding model silently truncates | Count tokens with its own tokenizer; test the budget |
| LLM output varies or breaks format | Schema-constrained output, then verification in code |
| Evaluation flatters the system | Include paraphrases, exact codes and unanswerable questions; publish misses |
