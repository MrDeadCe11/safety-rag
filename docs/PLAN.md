# Build plan — implement this yourself

Goal: understand every layer by writing it. Stubs mark the seams; fill them in order.

**How to implement each step (snippets + gotchas):** [IMPLEMENTATION.md](IMPLEMENTATION.md)

## Prerequisites

- [ ] Any **OpenAI-compatible** chat server reachable from this machine (`/v1/models` + `/v1/chat/completions`). Ollama, llama.cpp server, vLLM, LM Studio, Docker Model Runner, Omarchy Local AI, a one-click EXL kit, etc. — stack doesn’t matter.
- [ ] `.env` filled from `.env.example`, **or** discovery enabled: leave `OPENAI_BASE_URL` / `LLM_MODEL` unset and let config find a live `/v1` (see IMPLEMENTATION.md §1–2).
- [ ] Seed PDFs present under `data/raw/` (re-run `scripts/fetch_seed_docs.py` if needed)
- [ ] Read [ARCHITECTURE.md](ARCHITECTURE.md), [CORPUS.md](CORPUS.md), [IMPLEMENTATION.md](IMPLEMENTATION.md), [EMBEDDINGS.md](EMBEDDINGS.md)

## Suggested order

### 1. Config
Implement `load_settings()` in `config.py`.
- Env overrides first; else **scan a configurable host/port range** for OpenAI-compatible gateways; resolve model id from `/v1/models` when `LLM_MODEL` is unset/`auto`.
- No vendor-specific paths or fixed recipe names in the default path.
- Prove: print settings — base URL, how it was found (env vs scan), resolved model id.

### 2. LLM smoke test
Implement `build_llm` / `chat()` in `llm.py`.
- Prove: one completion against the **resolved** gateway (“Reply with exactly: pong”), not a hard-coded port.

### 3. Embeddings
Implement local embedder in `embeddings.py`. Model choice and corpus-size bands: [EMBEDDINGS.md](EMBEDDINGS.md). Pin the model for the corpus you intend to keep before the ingest you intend to keep.
- Prove: embed two short strings; cosine similarity higher for related pair than unrelated.

### 4. Ingest (load → chunk → store)
Implement `ingest.py`.
- Start with **one** PDF, then all of `data/raw/`.
- Prove: vector store directory exists; chunk count > 0.

### 5. Retrieve only
Implement `retrieve()` in `query.py`. No LLM, no tool loop, no memory framework.

Two lookups on the chunks already stored, then one merged list:

1. **Vector.** Embed the question with the same model and normalization as ingest. Take `top_k` nearest chunks.
2. **Exact token.** If the question contains an identifier (`1910.147`, a CAS number, an equipment tag), also fetch stored chunks whose text contains that string. Chroma `where_document` `$contains` is enough at this size. A separate keyword index waits until the corpus is large.

Dedupe by chunk id. Keep vector order for the paraphrase hits. Include an exact-token hit even when its distance is worse. One call returns the hits. The function does not search a second time.

- Prove: `retrieve "What is lockout/tagout?"` returns `osha3120…` near the top.
- Prove: a question that quotes an identifier stored in that PDF (try `1910.147`) returns the chunk that contains it.
- If the right file comes back as a whole page, change `chunk_page` to `chunk_size` / `chunk_overlap` and re-ingest that file before continuing.

### 6. Ask (retrieve + generate)
Wire prompt + LLM. The model sees only the hits from step 5. It does not search, and it does not get tools.
- Enforce refuse-when-missing.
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
- [ ] Grounded ask works against **whichever OpenAI-compatible model discovery (or `.env`) points at** — swap server/model without code changes
- [ ] At least two refuse cases pass
- [ ] Custom docs change answers in a way you can demonstrate

## Deliberately later

- A second retrieve after one query rewrite. Cap it at one extra search. Do not grow this into an agent that searches until it decides to stop.
- A separate keyword index. Step 5's `$contains` scan is the small-corpus version of exact-token lookup.
- Memory frameworks and knowledge graphs (Letta, Mem0, and similar). This product is not conversation memory.
- Better PDF parsing / tables / figures (`~/Tools/RAG-Anything`)
- FastAPI + Docker (portfolio piece 2)
- LangSmith / automated eval harness
