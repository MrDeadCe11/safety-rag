"""Ingest: load docs → chunk → embed → persist vector store.

Suggested path (you may diverge):
1. Find PDF/TXT/MD under settings.raw_docs_dir
2. Extract text (start with one PDF; handle corrupt files without dying)
3. Chunk with overlap
4. Embed via LocalEmbeddings
5. Write to settings.chroma_dir (or your store)

Prove: chunk count > 0 and store exists on disk (docs/PLAN.md step 4).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from pypdf import PdfReader

from safety_rag.config import Settings
from safety_rag.embeddings import LocalEmbeddings


def corpus_files(
    raw_docs_dir: Path,
    paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Every PDF under `raw_docs_dir`, or just `paths` when that list is non-empty."""
    if not paths:
        return sorted(path for path in raw_docs_dir.glob("**/*.pdf") if path.is_file())
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        candidates = [path] if path.is_absolute() else [path, raw_docs_dir / path]
        match = next((candidate for candidate in candidates if candidate.is_file()), None)
        if match is None:
            raise FileNotFoundError(raw)
        files.append(match)
    return files


def read_pdf(path: Path) -> list[dict]:
    """Pages from one PDF. Swap this function to change the PDF library.

    Each page is ``{"path", "page_number", "content"}``. ``page_number`` is 1-based.
    Empty pages are omitted.
    """
    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        pages.append({
            "path": str(path),
            "page_number": index + 1,
            "content": text,
        })
    return pages


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        paths: Sequence[str | Path] | None = None,
        reader: Callable[[Path], list[dict]] = read_pdf,
    ):
        self.settings = settings
        self.paths = list(paths) if paths else []
        self.reader = reader
        self.embeddings = LocalEmbeddings(settings)
        self.chroma = chromadb.PersistentClient(
            path=str(settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = None
    def _open_collection(self, rebuild: bool) -> None:
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        if rebuild:
            try:
                self.chroma.delete_collection(self.settings.collection_name)
            except ValueError:
                pass
        self.collection = self.chroma.get_or_create_collection(
            name=self.settings.collection_name,
            embedding_function=None,
        )
        
    def load_documents(self) -> list[dict]:
        documents = []
        for file in corpus_files(self.settings.raw_docs_dir, self.paths):
            try:
                documents.extend(self.reader(file))
            except Exception as exc:
                print(f"skip {file}: {exc}")
                continue
        return documents

    def chunk_page(self, page: dict) -> list[dict]:
        chunks = []
        for chunk in page["content"].split("\n\n"):
            text = chunk.strip()
            if not text:
                continue
            chunks.append({
                "path": page["path"],
                "page_number": page["page_number"],
                "chunk": text,
            })
        return chunks
    def upsert(self, chunks: list[dict]) -> int:
        if not chunks or self.collection is None:
            return 0
        vectors = self.embeddings.embed_documents([chunk["chunk"] for chunk in chunks])
        self.collection.upsert(
            ids=[
                f"{chunk['path']}:{chunk['page_number']}:{index}"
                for index, chunk in enumerate(chunks)
            ],
            documents=[chunk["chunk"] for chunk in chunks],
            metadatas=[
                {"source": chunk["path"], "page": chunk["page_number"]}
                for chunk in chunks
            ],
            embeddings=vectors,
        )
        return len(chunks)
    def run(self, rebuild: bool = False) -> int:
        self._open_collection(rebuild)
        written = 0
        for document in self.load_documents():
            written += self.upsert(self.chunk_page(document))
        return written


def ingest(
    settings: Settings,
    rebuild: bool = False,
    paths: Sequence[str | Path] | None = None,
    reader: Callable[[Path], list[dict]] = read_pdf,
) -> int:
    """Index documents. Return number of chunks written.

    If rebuild=True, wipe the existing store first.
    `paths` limits the run to those files. An empty list indexes `settings.raw_docs_dir`.
    `reader` turns one file into pages. The default is `read_pdf`.
    """
    return Ingestor(settings, paths, reader).run(rebuild)
