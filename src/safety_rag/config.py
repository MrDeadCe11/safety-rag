"""Settings loaded from environment / `.env`.

Implement `load_settings()` so the rest of the app has one place for paths,
model ids, and retrieval knobs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    openai_base_url: str
    openai_api_key: str
    llm_model: str
    embedding_model: str
    raw_docs_dir: Path
    chroma_dir: Path  # or rename to vector_store_dir if you pick another store
    collection_name: str
    top_k: int
    chunk_size: int
    chunk_overlap: int
    llm_temperature: float
    llm_max_tokens: int


def load_settings() -> Settings:
    """Load and return Settings from `.env` + defaults.

    TODO:
    - load_dotenv(ROOT / ".env")
    - read OPENAI_BASE_URL, LLM_MODEL, EMBEDDING_MODEL, paths, TOP_K, …
    - resolve relative paths against ROOT
    """
    load_dotenv(ROOT / ".env")
    def path_from_env(key: str, default: str) -> Path:
        value = Path(os.getenv(key, default))
        return value if value.is_absolute() else ROOT / value

    settings = Settings(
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

    print("settings loaded: ", settings)

    return settings
