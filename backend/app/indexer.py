"""Text chunking and local ChromaDB dense embedding indexer."""

from __future__ import annotations

import hashlib
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from backend.app.crawler import CrawledPage
from backend.app.storage import (
    DEFAULT_INDEX_ROOT,
    chroma_collection_name,
    get_chroma_dir,
    normalize_domain,
    save_chunks,
)

DEFAULT_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_CHUNK_SIZE = 600
DEFAULT_CHUNK_OVERLAP = 100


class Embedder(Protocol):
    """Protocol for local embedding backends."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Lazy wrapper around a local sentence-transformers model (no paid APIs)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, *, query_cache_size: int = 64) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._query_cache_size = query_cache_size
        self._query_cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
            return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if len(texts) == 1 and self._query_cache_size > 0:
            with self._lock:
                cached = self._query_cache.get(texts[0])
            if cached is not None:
                return [list(cached)]
        model = self._get_model()
        with self._lock:
            vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        result = [[float(x) for x in row] for row in vectors]
        if len(texts) == 1 and self._query_cache_size > 0:
            with self._lock:
                if len(self._query_cache) >= self._query_cache_size:
                    oldest_key = next(iter(self._query_cache))
                    del self._query_cache[oldest_key]
                self._query_cache[texts[0]] = list(result[0])
        return result


@lru_cache(maxsize=2)
def get_default_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(model_name=model_name)


def chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks preferring word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(start + 1, end - chunk_overlap)
        # Advance to start of the next word if landing mid-word.
        if next_start > 0 and next_start < length and cleaned[next_start - 1] != " ":
            word_boundary = cleaned.find(" ", next_start, end)
            if word_boundary != -1:
                next_start = word_boundary + 1
        start = next_start

    return chunks


def build_chunks_from_pages(
    pages: list[CrawledPage],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Convert crawled pages into deterministic chunk dicts with URL and title metadata."""
    records: list[dict[str, Any]] = []
    for page in pages:
        pieces = chunk_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, piece in enumerate(pieces):
            chunk_id = hashlib.sha256(f"{page.url}#{idx}".encode("utf-8")).hexdigest()[:24]
            records.append(
                {
                    "chunk_id": chunk_id,
                    "url": page.url,
                    "title": page.title,
                    "chunk_index": idx,
                    "text": piece,
                }
            )
    return records


def _get_chroma_client(chroma_dir: Path) -> Any:
    import chromadb

    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def index_domain_pages(
    domain: str,
    pages: list[CrawledPage],
    *,
    base_dir: Path = DEFAULT_INDEX_ROOT,
    embedder: Embedder | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """Chunk pages, persist chunks.json (for BM25), and rebuild domain ChromaDB collection."""
    normalized = normalize_domain(domain)
    chunks = build_chunks_from_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    save_chunks(normalized, chunks, base_dir=base_dir)

    chroma_dir = get_chroma_dir(normalized, base_dir=base_dir)
    client = _get_chroma_client(chroma_dir)
    collection_name = chroma_collection_name(normalized)

    existing = {col.name for col in client.list_collections()}
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if not chunks:
        return 0

    active_embedder = embedder if embedder is not None else get_default_embedder()
    documents = [
        f"{c['title']}\n{c['text']}" if c["title"] else c["text"]
        for c in chunks
    ]
    embeddings = active_embedder.embed(documents)

    collection.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[
            {
                "url": c["url"],
                "title": c["title"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ],
    )
    return len(chunks)
