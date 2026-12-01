# Build plan — implement this yourself

Goal: understand every layer by writing it. Stubs mark the seams; fill them in order.

**How to implement each step (snippets + gotchas):** [IMPLEMENTATION.md](IMPLEMENTATION.md)

## Prerequisites

- [ ] Qwen one-click running: `~/Projects/Qwen3.8-27B-16gb-NVIDIA-GPUs-one-click-install`
- [ ] `.env` filled from `.env.example` (base URL, model id, paths)
- [ ] Seed PDFs present under `data/raw/` (re-run `scripts/fetch_seed_docs.py` if needed)
- [ ] Read [ARCHITECTURE.md](ARCHITECTURE.md), [CORPUS.md](CORPUS.md), [IMPLEMENTATION.md](IMPLEMENTATION.md)

## Suggested order

### 1. Config
Implement `load_settings()` in `config.py`.
- Prove: print settings from a tiny script / `doctor` stub.

### 2. LLM smoke test
Implement `build_llm` / `chat()` in `llm.py`.
- Prove: one completion against `:8888/v1` (“Reply with exactly: pong”).

### 3. Embeddings
Implement local embedder in `embeddings.py`.
- Prove: embed two short strings; cosine similarity higher for related pair than unrelated.

### 4. Ingest (load → chunk → store)
Implement `ingest.py`.
- Start with **one** PDF, then all of `data/raw/`.
- Prove: vector store directory exists; chunk count > 0.

### 5. Retrieve only
Implement retrieve path in `query.py` (no LLM yet).
- Prove: `retrieve "What is lockout/tagout?"` returns `osha3120…` near the top.

### 6. Ask (retrieve + generate)
Wire prompt + LLM. Enforce refuse-when-missing.
- Prove: grounded question cites a source; Site B LOTO question refuses.

### 7. CLI
Wire `cli.py` commands to your functions.
- Prove: `doctor`, `ingest`, `retrieve`, `ask` work end-to-end.

### 8. Eval pass
Walk `evals/questions.jsonl` by hand (or a tiny runner you write).
- Note failures; fix chunking / top-k / prompt before adding features.

### 9. Custom corpus
Add ≥5 site-shaped docs under `data/raw/custom/` (see CORPUS.md). Re-ingest. Add eval questions.

## Done when

- [ ] You can explain each step of ARCHITECTURE.md without notes
- [ ] Grounded ask works against local Qwen
- [ ] At least two refuse cases pass
- [ ] Custom docs change answers in a way you can demonstrate

## Deliberately later

- Better PDF parsing / tables / figures (`~/Tools/RAG-Anything`)
- FastAPI + Docker (portfolio piece 2)
- LangSmith / automated eval harness
