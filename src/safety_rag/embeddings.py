"""Local embeddings — vectors must not leave the machine.

TODO: pick a model (e.g. sentence-transformers MiniLM / nomic) and implement
`embed_documents` + `embed_query`. Prove with a tiny similarity check
(PLAN.md step 3).
"""

from __future__ import annotations


class LocalEmbeddings:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        # See IMPLEMENTATION.md §3
        raise NotImplementedError("Load your local embedding model here")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("IMPLEMENTATION.md §3")

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("IMPLEMENTATION.md §3")
