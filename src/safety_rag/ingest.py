"""Ingest: load docs → chunk → embed → persist vector store.

Suggested path (you may diverge):
1. Find PDF/TXT/MD under settings.raw_docs_dir
2. Extract text (start with one PDF; handle corrupt files without dying)
3. Chunk with overlap
4. Embed via LocalEmbeddings
5. Write to settings.chroma_dir (or your store)

Prove: chunk count > 0 and store exists on disk (PLAN.md step 4).
"""

from __future__ import annotations

from safety_rag.config import Settings


def ingest(settings: Settings, rebuild: bool = False) -> int:
    """Index documents. Return number of chunks written.

    If rebuild=True, wipe the existing store first.
    """
    raise NotImplementedError("See IMPLEMENTATION.md §4 / PLAN.md step 4")
