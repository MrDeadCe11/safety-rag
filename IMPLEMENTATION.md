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

**Idea:** one `Settings` object; everything else takes `settings`, not scattered `os.getenv`.

```python
import os
from pathlib import Path
from dotenv import load_dotenv

def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")

    def path_from_env(key: str, default: str) -> Path:
        value = Path(os.getenv(key, default))
        return value if value.is_absolute() else ROOT / value

    return Settings(
        openai_base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8888/v1"),
        openai_api_key=os.getenv("OPENAI_API_KEY", "local"),
        llm_model=os.getenv("LLM_MODEL", "qwen3.8-27b-exl3-2.0bpw"),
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
uv run python -c "from safety_rag.config import load_settings; print(load_settings())"
```

---

## 2. LLM ping (`llm.py`)

**Idea:** talk to the one-click kit like any OpenAI-compatible server. No special Qwen SDK.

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
- Base URL must include `/v1` (kit default: `http://127.0.0.1:8888/v1`).
- `model` must match whatever `/v1/models` returns (check with `curl`).
- Don’t run Unsloth and the Qwen kit on `:8888` at the same time.

**Prove:**
```bash
# kit up first
curl -s http://127.0.0.1:8888/v1/models -H 'Authorization: Bearer local' | head
uv run python -c "
from safety_rag.config import load_settings
from safety_rag.llm import chat
print(chat(load_settings(), 'You are terse.', 'Reply with exactly: pong'))
"
```

---

## 3. Embeddings (`embeddings.py`)

**Idea:** chat model ≠ embedder. Use a small local sentence model. Normalize vectors so cosine ≈ dot product.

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

**Idea:** embed the question with the **same** model/settings as ingest, then ask the store for nearest neighbors.

```python
def retrieve(settings: Settings, question: str) -> list[dict]:
    emb = LocalEmbeddings(settings.embedding_model)
    collection = get_collection(settings)  # open existing; don't wipe
    qvec = emb.embed_query(question)
    result = collection.query(query_embeddings=[qvec], n_results=settings.top_k)
    # result["documents"][0], result["metadatas"][0], result["distances"][0]
    hits = []
    for doc, meta, dist in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits
```

**Prove by eye:**  
`What is lockout/tagout?` → sources containing `osha3120`.  
If not, check: same embedding model? rebuilt after code change? query embedding normalized like docs?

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
1. Print key settings
2. `GET {base}/models` with the API key
3. Print clear error if connection refused (“start the one-click kit”)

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
| `Connection refused` on ask | Qwen kit not running / wrong port |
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
