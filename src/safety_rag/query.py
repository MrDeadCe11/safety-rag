"""Retrieve + answer.

Order of implementation:
1. retrieve() only — vector top-k plus exact-token hits, no LLM (docs/PLAN.md step 5)
2. ask() — retrieve, build grounded prompt, call llm.chat, cite sources (step 6)

Refuse when context is insufficient or the question is site-specific and absent
from the corpus (see evals/questions.jsonl refuse-* entries).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safety_rag.config import Settings
from safety_rag.embeddings import LocalEmbeddings
import re

import chromadb
from chromadb.config import Settings as ChromaSettings


SYSTEM_PROMPT = (Path(__file__).parent / "systemprompt.md").read_text(encoding="utf-8").strip()


@dataclass
class Answer:
    question: str
    answer: str
    contexts: list[Any]  # replace Any with your document/chunk type

# 1910.147 and 50-00-0. Add an equipment-tag pattern when a site doc has one.
IDENTIFIERS = re.compile(r"\b\d{3,4}\.\d{1,4}\b|\b\d{2,7}-\d{2}-\d\b")

def get_collection(settings: Settings) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(settings.chroma_dir), settings=(ChromaSettings(anonymized_telemetry=False)))
    return client.get_or_create_collection(settings.collection_name)

def retrieve(settings: Settings, question: str) -> list[dict]:
    emb = LocalEmbeddings(settings)
    collection = get_collection(settings)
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
    text = chat(settings, SYSTEM_PROMPT, user)
    return Answer(question=question, answer=text, contexts=hits)
