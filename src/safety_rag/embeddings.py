"""Local embeddings — vectors must not leave the machine.

The model id is `Settings.embedding_model`. Prove with a tiny similarity
check (docs/PLAN.md step 3): `uv run python -m safety_rag.embeddings`.
"""
from __future__ import annotations

import os

import numpy as np
from sentence_transformers import SentenceTransformer

from safety_rag.config import Settings, load_settings


class LocalEmbeddings:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.embedding_model
        local_only = not settings.allow_external_calls
        if local_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        self.model = SentenceTransformer(self.model_name, local_files_only=local_only)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()



if __name__ == "__main__":
    emb = LocalEmbeddings(load_settings())
    a, b, c = emb.embed_documents([
        "lockout tagout energy isolation",
        "control of hazardous energy LOTO",
        "bloodborne pathogens needle stick",
    ])
    cos = lambda x, y: float(np.dot(x, y))  # already normalized
    print(emb.model_name, cos(a, b), cos(a, c))  # first cosine should be higher