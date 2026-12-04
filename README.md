# safety-rag (learn-by-building)

Local air-gappable RAG over workplace safety docs. **Implementation is yours.**

This repo is a **plan + stubs + corpus**. Fill in `src/safety_rag/` following [docs/PLAN.md](docs/PLAN.md).  
Snippets & gotchas: [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Corpus: [docs/CORPUS.md](docs/CORPUS.md). Embeddings: [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md).

## What’s already here

- `data/raw/osha` + `data/raw/niosh` — public-domain seed PDFs
- `data/raw/custom/` — drop site-shaped manuals here
- `evals/questions.jsonl` — grounded + must-refuse prompts
- `scripts/fetch_seed_docs.py` — re-download seed pubs if needed
- Stub modules under `src/safety_rag/`

## Target runtime (when you wire it)

- Chat: Qwen one-click OpenAI API → `http://127.0.0.1:8888/v1`
- Embeddings: local (on-box)
- Store: your choice under `data/processed/`

```bash
cp .env.example .env
# then implement, then e.g.:
# uv sync
# uv run safety-rag doctor
# uv run safety-rag ingest
# uv run safety-rag ask "What is lockout/tagout?"
```

## Chat window

```bash
uv run safety-rag gui
uv run python -m safety_rag
uv run python gui.py
```

## Build order

See [docs/PLAN.md](docs/PLAN.md) + [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).  
Short version: config → LLM ping → embeddings → ingest → retrieve → ask → CLI → evals → custom docs.
