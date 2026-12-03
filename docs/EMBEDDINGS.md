# Embeddings

The embedder is a local sentence model. It turns text into one vector: a fixed list of numbers whose direction stands for the meaning of that text. The chat model never sees these vectors and is not the embedder.

Ingest embeds each chunk once and writes a row to the vector store: vector, chunk text, source, page. A later ingest of an unchanged file embeds nothing. A query embeds only the question, then the store returns the rows with the highest cosine. `TOP_K` is how many rows come back.

## How a vector is built

`SentenceTransformer.encode` does four things:

1. The tokenizer splits the text into token ids and truncates anything past the model's limit.
2. The transformer turns each token into its own vector. Each token's vector depends on the tokens around it.
3. Pooling collapses those token vectors into one. MiniLM takes the mean. `Qwen3-Embedding` keeps the last token.
4. `normalize_embeddings=True` divides that vector by its length, so the stored vector has length 1.

After normalization, cosine is the dot product. Matching components raise it; components that disagree cancel it. Training put related sentences in the same direction, so a higher cosine means a closer topic. Retrieval sorts stored rows by that score.

## Pick a model once

Choose the model for the corpus you intend to store, write it to `EMBEDDING_MODEL`, and stamp it on the index with the dimension, the query instruction, the document prefix, `CHUNK_SIZE`, and `CHUNK_OVERLAP`. Query and later ingests have to match that stamp. A mismatch means the rows are from a different vector space; refuse to search and require `--rebuild`.

Free RAM, a busy GPU, and the file count at this moment do not choose the model. Growing from the seed PDFs into a company library is a planned rebuild onto the model you already pinned, or a decision to change the pin and re-embed everything.

`.env.example` ships `sentence-transformers/all-MiniLM-L6-v2` so the three-string cosine check in [IMPLEMENTATION.md](IMPLEMENTATION.md) §3 has a small model. Throw that index away when the corpus you intend to keep is a larger band.

Chunk counts below assume the default window, 800 characters with 120 overlap. One safety procedure is tens of chunks. The seed set in `data/raw/` is thousands of chunks. A multi-site library is millions. Raw float32 storage is `chunks × dimensions × 4` bytes.

| Intended corpus | Model | Store | Use it when |
|---|---|---|---|
| Proof only. A few strings, or one PDF, to show the wrapper and the lockout/tagout retrieve | `sentence-transformers/all-MiniLM-L6-v2` | 384 dims | The cosine check and the first retrieve spike. Input limit is 256 tokens. Discard this index before the corpus you mean to keep. |
| Up to about 100,000 chunks. English. Chunks that stay under about 512 tokens. Ingest has to run on CPU | `nomic-ai/nomic-embed-text-v1.5` | 768 dims, or 256–512 via MRL | Fast ingest, 8,192-token limit, Apache-2.0. About 3 GB per million chunks at 768 dims. |
| This project's default, from the proof-of-concept set through about 10 million chunks | `Qwen/Qwen3-Embedding-0.6B` | 1,024 dims under about 1 million chunks (~4 GB/million). 512 dims as the count approaches 10 million (~20 GB at 10 million) | 32,768-token limit, Apache-2.0, instruction on the query. Pin this if the seed set is a stand-in for a real library. |
| Evals still miss the right passage after the reranker below | `Qwen/Qwen3-Embedding-4B` | 768–1,024 dims via MRL. Native width is 2,560 | Same query instruction as the 0.6B. Full re-embed. |
| Same failure after the 4B index | `Qwen/Qwen3-Embedding-8B` | Truncate with MRL. Native width is 4,096, about 160 GB at 10 million chunks | Strongest dense model in this family. The ingest is a multi-day job on one GPU. |

All five are Apache-2.0 Hugging Face models loaded through `sentence-transformers`.

## Memory to run the model

Three separate bills. The figures below are the model. The vector index is extra and is the "Store" column above. The chat model is a third process and already occupies its own memory. These budgets assume the default 800-character chunks and a batch of a few dozen. A batch of full 8k or 32k sequences costs more, because the attention cache grows with the tokens in flight.

| Model | Weights on disk | RAM, CPU run | VRAM, GPU run, model alone |
|---|---|---|---|
| `all-MiniLM-L6-v2` | 0.1 GB | 1 GB | under 1 GB. One measured run peaked at 0.24 GB |
| `nomic-embed-text-v1.5` | 0.5 GB | 1 GB | about 1 GB. One measured run peaked at 0.5 GB |
| `Qwen3-Embedding-0.6B` | 1.2 GB | 4 GB | about 3 GB. One measured run peaked at 2.5 GB |
| `Qwen3-Embedding-4B` | 8 GB (published bf16) | 10 GB | about 10 GB at short chunks. An 8 GB GPU does not hold the bf16 weights. This row is weight size plus overhead, not a measured peak |
| `Qwen3-Embedding-8B` | 14 GB | 18 GB | about 17 GB. One measured run peaked at 16.6 GB. A 24 GB GPU is the practical fit |
| `Qwen3-Reranker-0.6B` | 1.2 GB | 4 GB | about 3 GB. Loaded at query time for the top 50, then released |

CPU is the normal place for this embedder while the chat server is resident. MiniLM, Nomic, and the 0.6B model are comfortable there. The 4B and 8B models need the RAM in that column free in addition to the chat server, and a CPU ingest at that size is the slow path. A GPU run needs the VRAM column free on top of whatever the chat server is holding. If it is not free, stay on CPU rather than swapping models.

## Prefixes

`embed_documents` and `embed_query` are different calls because some models require a different prefix on each side. Skip the prefix and the cosine ranking gets worse on every row you already stored.

| Model | Documents | Questions |
|---|---|---|
| MiniLM | the chunk text | the question |
| Nomic v1.5 | `search_document: ` + text | `search_query: ` + question |
| Qwen3-Embedding (0.6B, 4B, 8B) | the chunk text | the instruction block below |

```text
Instruct: Given a workplace safety question, retrieve the procedure or standard passage that answers it
Query: What is lockout/tagout?
```

## Large libraries

Past about a million chunks, two things matter more than jumping from 0.6B to 8B:

- Rescore the top 50 with `Qwen/Qwen3-Reranker-0.6B` before the chat model sees them. The reranker reads text. It does not replace the stored vectors.
- Exact identifiers (`1910.147`, CAS numbers, equipment tags) are fetched in `retrieve()` with `where_document` `$contains` ([PLAN.md](PLAN.md) step 5). A separate keyword index is the version of that lookup once a `$contains` scan is too slow.

## When the index is stale

| Change | What to do |
|---|---|
| File added, edited, or removed | Re-embed that file only. Hash the file and store the hash on its rows. |
| `EMBEDDING_MODEL`, dimension, normalization, instruction, document prefix, `CHUNK_SIZE`, or `CHUNK_OVERLAP` | `--rebuild`. Every stored vector was produced by the old recipe. |

## Prove it

The wrapper is proven before any PDF is indexed. Embed the three strings in [IMPLEMENTATION.md](IMPLEMENTATION.md) §3 and check that the lockout/tagout pair has a higher dot product than lockout/tagout against bloodborne pathogens.

The index is proven after ingesting one PDF: `retrieve "What is lockout/tagout?"` returns `osha3120` near the top. The corpus is proven by walking `evals/questions.jsonl`: in-corpus questions retrieve the right source, and questions the corpus cannot answer do not.
