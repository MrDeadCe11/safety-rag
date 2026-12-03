"""Settings loaded from environment / `.env`.

Implement `load_settings()` so the rest of the app has one place for paths,
model ids, and retrieval knobs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

import httpx
from pydantic_core import Some
import yaml
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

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
    allow_external_calls: bool


def find_reachable_openai_base_url() -> str:
    """Scan local ports for an OpenAI-compatible server."""
    for port in range(10000, 65535):
        url = f"http://127.0.0.1:{port}/v1"
        client = OpenAI(base_url=url, api_key="local", timeout=0.5, max_retries=0)
        try:
            client.models.list()
            return url
        except APIStatusError:
            # Any HTTP response means something is listening on this port.
            return url
        except APIConnectionError:
            continue
    raise RuntimeError("No reachable OpenAI server found")

def ping_openai_base_url(openai_base_url: str) -> bool:
    """ Ping openai_base_url to check if it is reachable """
    try:
        response = httpx.get(openai_base_url)
        return True
    except httpx.RequestError as e:
        return False

def models_url(openai_base_url: str) -> str:
    """ `openai_base_url` already ends in `/v1`. """
    return openai_base_url.rstrip("/") + "/models"


def check_bearer_token_valid(openai_base_url: str, bearer_token: str) -> bool:
    """ Check if bearer token is valid """
    if not bearer_token:
        return False
    try:
        response = httpx.get(
            models_url(openai_base_url),
            headers={"Authorization": f"Bearer {bearer_token}"},
        )
        return response.status_code == 200
    except httpx.RequestError as e:
        print(f"Error checking bearer token: {e}")
        return False


def fetch_served_model_id(openai_base_url: str, api_key: str) -> str:
    """ Model id from GET {base}/models. `data[0].id`, else `models[0]`. """
    response = httpx.get(
        models_url(openai_base_url),
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
    )
    response.raise_for_status()
    body = response.json()
    entries = body.get("data") if isinstance(body, dict) else None
    if not entries and isinstance(body, dict):
        entries = body.get("models")
    if not entries:
        raise RuntimeError(f"No model ids at {models_url(openai_base_url)}")
    first = entries[0]
    model_id = first.get("id") if isinstance(first, dict) else first
    if not model_id:
        raise RuntimeError(f"No model id at {models_url(openai_base_url)}")
    return str(model_id)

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
    
    openai_base_url = os.getenv("OPENAI_BASE_URL")
    """ if OPENAI_BASE_URL is not set or not reachable, find a reachable openai server """
    if not openai_base_url or not ping_openai_base_url(openai_base_url):
        found_openai_base_url = find_reachable_openai_base_url()
        if found_openai_base_url:
            openai_base_url = found_openai_base_url
        else:
            raise Exception("No reachable openai server found")

    openai_api_key = os.getenv("OPENAI_API_KEY", "local")
    if not check_bearer_token_valid(openai_base_url, openai_api_key):
        raise Exception("Invalid bearer token")

    llm_model = os.getenv("LLM_MODEL")
    if not llm_model or llm_model.strip().lower() == "auto":
        llm_model = fetch_served_model_id(openai_base_url, openai_api_key)
    
    embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    raw_docs_dir = path_from_env("RAW_DOCS_DIR", "data/raw")
    chroma_dir = path_from_env("CHROMA_DIR", "data/processed/chroma")
    collection_name = os.getenv("COLLECTION_NAME", "safety_docs")
    top_k = int(os.getenv("TOP_K", "5"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "120"))
    llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "512"))
    allow_external_calls = os.getenv("ALLOW_EXTERNAL_CALLS", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    settings = Settings(
        openai_base_url=openai_base_url,
        openai_api_key=openai_api_key,
        llm_model=llm_model,
        embedding_model=embedding_model,
        raw_docs_dir=raw_docs_dir,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        top_k=top_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        llm_temperature=llm_temperature,
        llm_max_tokens=llm_max_tokens,
        allow_external_calls=allow_external_calls,
    )

    print("settings loaded: ", settings)

    return settings
