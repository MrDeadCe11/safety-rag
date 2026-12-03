# Implementation guide — hints & snippets

Not a finished solution. Each section shows **the shape** of the code and the gotchas. Fill the stubs; don’t paste blindly.

Deps to add as you go (`uv add …`):

| Step | Packages |
|---|---|
| 1 | already have `python-dotenv` |
| 2 | `openai` **or** raw `httpx` (already listed) |
| 3–5 | `sentence-transformers`, `numpy` (usually pulled in), plus a store e.g. `chromadb` |
| 4 | `pypdf` (or `pymupdf`) |
| 7 | `typer` already listed |

---

## 1. Config (`config.py`)

**Idea:** one `Settings` object; everything else takes `settings`, not scattered `os.getenv`. Chat talks to **any OpenAI-compatible** server. Do not hard-code vendor, host OS, recipe names, or a single port.

### Resolution order (chat)

1. **Explicit env wins:** `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `LLM_MODEL` when set (and `LLM_MODEL` not `auto`).
2. **Else discover** a live OpenAI-compatible base URL by scanning (below).
3. **Model id:** if `LLM_MODEL` is unset / empty / `auto`, `GET {base}/models` (send Bearer if you have a key) and take a served id from the JSON — usually `data[0].id`. Some servers also list under `models[]`; accept either. Never invent a name that isn’t in that response.
4. If discovery finds **zero** endpoints → fail with “set `OPENAI_BASE_URL` or start a local OpenAI-compatible server.” If **several** → fail or require disambiguation (`OPENAI_BASE_URL` / `OPENAI_PORT`); don’t silently pick.

Embeddings stay local (`EMBEDDING_MODEL`); the chat server is **not** an embedder unless you deliberately point embed traffic there later.

### Discover OpenAI-compatible gateways (port scan)

Contract you’re probing: `GET http://{host}:{port}/v1/models` returns JSON with at least one model id. Optional `Authorization: Bearer {key}`.

**Knobs (env, with sensible defaults — tune per machine, don’t bake one stack in):**

| Env | Role | Example default |
|---|---|---|
| `OPENAI_HOST` | Host to probe | `127.0.0.1` |
| `OPENAI_PORT` | Single port; skip range scan if set | (unset) |
| `OPENAI_PORT_RANGE` | Inclusive range to scan | `11434,12434-12449,8080,8888` or similar — **you choose**; document in `.env.example` |
| `OPENAI_API_KEY` | Bearer for probes + chat | `local` / empty / real secret |
| `OPENAI_SCAN_TIMEOUT` | Per-port timeout | `1.0`–`2.0` seconds |

**Algorithm:**

1. Build the port list: `OPENAI_PORT` alone, else parse `OPENAI_PORT_RANGE` (support `N` and `A-B` tokens).
2. For each port, request `http://{OPENAI_HOST}:{port}/v1/models` with a short timeout.
   - **Hit:** HTTP 200 + parseable body with ≥1 model id (`data[].id` or equivalent).
   - **Auth wall:** HTTP 401/403 → retry once with `OPENAI_API_KEY` if you hadn’t sent it; still failing → record as “needs key” (not a silent miss). If the user set a key and it’s wrong, surface that.
   - **Miss:** connection refused, timeout, non-JSON, empty model list.
3. Collect hits. One hit → `openai_base_url = http://{host}:{port}/v1`. Multiple → require explicit `OPENAI_BASE_URL` (print the candidates in the error / `doctor`).
4. Resolve `llm_model` from that base’s `/v1/models` unless env fixed it.

Keep the scanner **protocol-only**. No reads of `~/.local/state/...`, Docker inspect, or vendor config in the default path. Those can be optional helpers later; they must not be required for another machine or stack.

```python
import os
from pathlib import Path
from dotenv import load_dotenv

def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")

    def path_from_env(key: str, default: str) -> Path:
        value = Path(os.getenv(key, default))
        return value if value.is_absolute() else ROOT / value

    # Pseudocode — implement resolution + scan above.
    # base = OPENAI_BASE_URL or unique scan hit
    # key  = OPENAI_API_KEY or ""
    # model = LLM_MODEL if set and not "auto" else first id from GET {base}/models

    return Settings(
        openai_base_url=...,  # http://127.0.0.1:<port>/v1
        openai_api_key=...,
        llm_model=...,        # id from /v1/models
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        raw_docs_dir=path_from_env("RAW_DOCS_DIR", "data/raw"),
        chroma_dir=path_from_env("CHROMA_DIR", "data/processed/chroma"),
        collection_name=os.getenv("COLLECTION_NAME", "safety_docs"),
        top_k=int(os.getenv("TOP_K", "5")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
    )
```

**Prove:**
```bash
# any OpenAI-compatible server up; or set OPENAI_BASE_URL explicitly
uv run python -c "from safety_rag.config import load_settings; print(load_settings())"
# Expect a resolved …/v1 base and llm_model matching that server’s /v1/models
```

---

## 2. LLM ping (`llm.py`)

**Idea:** any OpenAI-compatible `/v1/chat/completions` server. No vendor SDK — base URL + optional Bearer key + served model id from settings.

### Option A — `openai` SDK

```python
from openai import OpenAI

def chat(settings: Settings, system: str, user: str) -> str:
    client = OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return (resp.choices[0].message.content or "").strip()
```

### Option B — raw `httpx`

```python
import httpx

def chat(settings: Settings, system: str, user: str) -> str:
    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json=payload,
        timeout=120.0,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()
```

**Gotchas**
- Base URL must include `/v1` (scanner builds `http://host:port/v1`).
- Some servers ignore the API key; some require it (401 without Bearer). Discovery should try with the configured key and report auth failures clearly — don’t assume “no key needed.”
- `model` must be an id from that server’s `/v1/models`, not a folder name, recipe id, or Hugging Face repo path unless the server itself registers it that way.
- Reasoning / “thinking” models may fill `reasoning` / `reasoning_content` before `content`. If pong is empty, raise `LLM_MAX_TOKENS` or treat non-empty reasoning fields as a successful smoke when `content` is blank.
- Narrow `OPENAI_PORT_RANGE` on shared machines; a wide scan is convenience, not a security boundary.
- Multiple stacks on one host → multiple hits; force `OPENAI_BASE_URL` or `OPENAI_PORT`.

**Prove:**
```bash
# replace HOST/PORT/KEY with whatever your server uses; or rely on discovery
curl -s "http://127.0.0.1:${PORT}/v1/models" -H "Authorization: Bearer ${OPENAI_API_KEY:-local}"
uv run python -c "
from safety_rag.config import load_settings
from safety_rag.llm import chat
print(chat(load_settings(), 'You are terse.', 'Reply with exactly: pong'))
"
```

---

## 3. Embeddings (`embeddings.py`)

**Idea:** the chat model is not the embedder. Load a local sentence model, normalize vectors so cosine is the dot product, and put that model's document prefix and query instruction in the two methods below. Which model goes with which corpus: [EMBEDDINGS.md](EMBEDDINGS.md). The three-string proof can use MiniLM. An index you keep uses the model that table assigns to the corpus you intend to store.

```python
from sentence_transformers import SentenceTransformer

class LocalEmbeddings:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()
```

**Prove similarity intuition:**
```python
import numpy as np
emb = LocalEmbeddings("sentence-transformers/all-MiniLM-L6-v2")
a, b, c = emb.embed_documents([
    "lockout tagout energy isolation",
    "control of hazardous energy LOTO",
    "bloodborne pathogens needle stick",
])
cos = lambda x, y: float(np.dot(x, y))  # already normalized
print(cos(a, b), cos(a, c))  # first should be higher
```

First `SentenceTransformer(...)` download needs network once; after that it’s cached under `~/.cache`.

---

## 4. Ingest (`ingest.py`)

Break it into three loops you can test separately: **load → chunk → upsert**.

### 4a. Load one PDF

```python
from pypdf import PdfReader

def load_pdf(path: Path) -> list[dict]:
    """Return [{'text': ..., 'source': str, 'page': int}, ...]"""
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "source": str(path), "page": i})
    return pages
```

Wrap in `try/except` so one corrupt PDF doesn’t kill the whole run.

### 4b. Chunk

Simple character window is enough for v1 (you can switch to token-aware later):

```python
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks
```

Or use `langchain_text_splitters.RecursiveCharacterTextSplitter` if you prefer — same idea.

Attach metadata to every chunk: `source`, `page`, maybe `chunk_id`.

### 4c. Persist (Chroma example)

```python
import chromadb
from chromadb.config import Settings as ChromaSettings

def get_collection(settings: Settings, rebuild: bool = False):
    if rebuild and settings.chroma_dir.exists():
        import shutil
        shutil.rmtree(settings.chroma_dir)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    # if rebuild, delete collection or wipe dir as above
    return client.get_or_create_collection(name=settings.collection_name)

# upsert in batches
collection.add(
    ids=[...],           # unique strings
    documents=[...],     # chunk texts
    metadatas=[...],     # {source, page}
    embeddings=[...],    # from LocalEmbeddings.embed_documents
)
```

**Prove:** after ingest, `settings.chroma_dir` exists and `collection.count()` > 0. Start with **one** PDF (`osha3120-lockout-tagout.pdf`) before walking all of `data/raw/`.

**Gotchas**
- Chroma `ids` must be unique across the collection.
- Batch embed (e.g. 32–64 texts) or you’ll wait forever.
- `page` in pypdf is 0-based; show humans `page + 1`.

---

## 5. Retrieve (`query.py`)

**Idea:** one function, no LLM. Vector search for paraphrase, plus an exact-token fetch when the question names an identifier. Merge by chunk id. Open the existing collection; do not wipe it. See [PLAN.md](PLAN.md) step 5.

```python
import re

from safety_rag.embeddings import LocalEmbeddings

# 1910.147 and 50-00-0. Add an equipment-tag pattern when a site doc has one.
IDENTIFIERS = re.compile(r"\b\d{3,4}\.\d{1,4}\b|\b\d{2,7}-\d{2}-\d\b")

def retrieve(settings: Settings, question: str) -> list[dict]:
    emb = LocalEmbeddings(settings)
    collection = get_collection(settings)  # existing store; embedding_function=None
    qvec = emb.embed_query(question)
    result = collection.query(query_embeddings=[qvec], n_results=settings.top_k)
    hits = []
    seen = set()
    for doc, meta, dist, cid in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
        result["ids"][0],
    ):
        seen.add(cid)
        hits.append({"id": cid, "text": doc, "metadata": meta, "distance": dist})
    for token in IDENTIFIERS.findall(question):
        found = collection.get(where_document={"$contains": token}, include=["documents", "metadatas"])
        for cid, doc, meta in zip(found["ids"], found["documents"], found["metadatas"]):
            if cid in seen:
                continue
            seen.add(cid)
            hits.append({"id": cid, "text": doc, "metadata": meta, "distance": None})
    return hits
```

Exact-token hits are appended. They do not replace a closer paraphrase hit. No second query, and no call to the chat model.

**Prove by eye:**

- `What is lockout/tagout?` → sources containing `osha3120`.
- A question that quotes an identifier stored in that PDF (`1910.147` if the page text has it) → the chunk that contains the token, even when the rest of the wording is unrelated.
- If the hit is the whole page, fix `chunk_page` to `chunk_size` / `chunk_overlap` and re-ingest before calling this done.

If the vector proof fails, check: same embedding model as ingest? query normalized like the stored vectors? collection opened with `embedding_function=None`?

---

## 6. Ask — grounded generation (`query.py`)

**Idea:** the model only sees retrieved text. Your system prompt is the product.

```python
SYSTEM = """You are a workplace safety assistant.
Answer ONLY using the provided context.
If the context is insufficient, say you don't know and what is missing.
Cite sources as [source: <filename> p.<page>].
Do not invent procedures, limits, or site-specific rules."""

def format_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        meta = h["metadata"]
        src = Path(meta.get("source", "?")).name
        page = meta.get("page")
        page_s = f" p.{int(page) + 1}" if page is not None else ""
        blocks.append(f"[{i}] source={src}{page_s}\n{h['text']}")
    return "\n\n".join(blocks)

def ask(settings: Settings, question: str) -> Answer:
    hits = retrieve(settings, question)
    # optional: if best distance is terrible, refuse without calling the LLM
    context = format_context(hits)
    user = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer from context only:"
    text = chat(settings, SYSTEM, user)
    return Answer(question=question, answer=text, contexts=hits)
```

**Refuse policy (pick one and stick to it)**
1. **Prompt-only** — trust the system prompt (simple; models sometimes ignore it).
2. **Score gate** — if top distance/similarity is worse than a threshold, return a fixed “I don’t know…” string without calling the LLM.
3. **Both** — gate + prompt.

Test with `evals/questions.jsonl` `refuse-1` / `refuse-2` (Site B packaging line, Bay 4 crane plan).

---

## 7. CLI (`cli.py`)

Wire stubs to real functions. Pattern:

```python
@app.command("ask")
def ask_cmd(question: str, show_context: bool = False) -> None:
    settings = load_settings()
    result = ask(settings, question)
    if show_context:
        for i, h in enumerate(result.contexts, 1):
            typer.echo(f"--- {i} {h['metadata']}")
            typer.echo(h["text"][:400])
    typer.echo(result.answer)
```

`doctor` should:
1. Print resolved settings (base URL, model id, discovery vs env, embed model, paths, port range used)
2. `GET {base}/models` (with key if set) — list served ids; confirm `settings.llm_model` is among them
3. Clear errors: no hits → “set `OPENAI_BASE_URL` or start an OpenAI-compatible server”; multiple hits → list candidates; 401 → “API key required/wrong”; empty model list → “server up but no models loaded”

---

## 8. Eval pass

Minimal hand-runner sketch:

```python
import json
from pathlib import Path
from safety_rag.config import load_settings
from safety_rag.query import ask, retrieve

settings = load_settings()
for line in Path("evals/questions.jsonl").read_text().splitlines():
    row = json.loads(line)
    q = row["question"]
    if "expected_source_substr" in row:
        hits = retrieve(settings, q)
        blob = " ".join(h["metadata"].get("source", "") for h in hits)
        ok = row["expected_source_substr"] in blob
        print(("OK" if ok else "MISS"), row["id"], "→", blob)
    else:
        ans = ask(settings, q).answer.lower()
        ok = row.get("expected_contains", "don't know") in ans
        print(("OK" if ok else "FAIL"), row["id"], ans[:120])
```

Don’t automate perfection on day one — log misses, then tweak `CHUNK_SIZE`, `TOP_K`, or the prompt.

---

## 9. Custom corpus

Same ingest path. Drop files in `data/raw/custom/`, rebuild, add questions that **only** those files can answer. That’s the FDE demo: public OSHA corpus + site SOPs.

---

## Debugging cheat sheet

| Symptom | Likely cause |
|---|---|
| `Connection refused` on ask | Nothing on that host/port; fix `OPENAI_BASE_URL` or start a server / widen scan range |
| Multiple scan hits | Two stacks up — set `OPENAI_BASE_URL` or `OPENAI_PORT` |
| `401` / invalid API key | Server requires Bearer; set `OPENAI_API_KEY` |
| Wrong / unknown `model` | Stale hard-coded name; re-query `/v1/models` after switching models |
| Empty `content`, non-empty reasoning | Reasoning model burned `max_tokens` on thinking — raise limit or read reasoning fields |
| Empty retrieve | Forgot ingest, or wiped store, or path wrong |
| Retrieve unrelated docs | Different embed model than ingest; too-large chunks; bad query |
| LLM invents Site B LOTO | Prompt too weak / no score gate |
| Ingest crashes mid-run | One bad PDF — isolate with try/except per file |
| OOM on GPU | Chat model + giant embed batch; embed on CPU is fine |

## Suggested spike order (half-day slices)

1. config + llm pong  
2. embeddings cosine check  
3. ingest **one** PDF + retrieve LOTO  
4. ask + refuse  
5. full corpus ingest + eval walk  
6. custom docs
