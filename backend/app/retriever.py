"""Hybrid dense (ChromaDB) + sparse (BM25) retrieval and grounded extractive answering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from backend.app.indexer import Embedder, _get_chroma_client, get_default_embedder
from backend.app.schemas import AskResponse, Citation, RetrievedChunk
from backend.app.storage import (
    DEFAULT_INDEX_ROOT,
    chroma_collection_name,
    get_chroma_dir,
    load_chunks,
    normalize_domain,
)

ABSTAIN_MESSAGE = "I could not find this on the site"
DEFAULT_ALPHA = 0.6
DEFAULT_BM25_K = 2.0
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with lightweight stopword removal."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def saturate_bm25(score: float, k: float = DEFAULT_BM25_K) -> float:
    """Map non-negative BM25 score smoothly into [0, 1) without corpus-max inflation."""
    if score <= 0.0:
        return 0.0
    return score / (score + k)


def hybrid_search(
    domain: str,
    question: str,
    *,
    top_k: int = 5,
    alpha: float = DEFAULT_ALPHA,
    bm25_k: float = DEFAULT_BM25_K,
    base_dir: Path = DEFAULT_INDEX_ROOT,
    embedder: Embedder | None = None,
) -> list[RetrievedChunk]:
    """Run dense ChromaDB + BM25 hybrid retrieval for a crawled domain."""
    normalized = normalize_domain(domain)
    chunks = load_chunks(normalized, base_dir=base_dir)
    if not chunks:
        return []

    chunk_by_id: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in chunks}

    # 1. Sparse BM25 scores.
    tokenized_corpus = [
        tokenize(f"{c.get('title', '')} {c.get('text', '')}")
        for c in chunks
    ]
    query_tokens = tokenize(question)
    bm25_scores: dict[str, float] = {}
    if query_tokens and any(tokenized_corpus):
        bm25 = BM25Okapi(tokenized_corpus)
        raw_scores = bm25.get_scores(query_tokens)
        for chunk, raw in zip(chunks, raw_scores):
            bm25_scores[chunk["chunk_id"]] = max(0.0, float(raw))

    # 2. Dense cosine similarity from ChromaDB.
    chroma_dir = get_chroma_dir(normalized, base_dir=base_dir)
    dense_scores: dict[str, float] = {}
    if chroma_dir.exists():
        client = _get_chroma_client(chroma_dir)
        collection_name = chroma_collection_name(normalized)
        existing = {col.name for col in client.list_collections()}
        if collection_name in existing:
            collection = client.get_collection(name=collection_name)
            active_embedder = embedder if embedder is not None else get_default_embedder()
            query_vector = active_embedder.embed([question])[0]
            n_results = min(len(chunks), max(top_k * 3, 10))
            query_result = collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                include=["distances"],
            )
            ids_row = (query_result.get("ids") or [[]])[0]
            dists_row = (query_result.get("distances") or [[]])[0]
            for cid, dist in zip(ids_row, dists_row):
                # Chroma cosine distance is in [0, 2]; clamp similarity to [0, 1].
                dense_scores[cid] = max(0.0, min(1.0, 1.0 - float(dist)))

    # 3. Combine scores.
    ranked: list[RetrievedChunk] = []
    for cid, chunk in chunk_by_id.items():
        dense_sim = dense_scores.get(cid, 0.0)
        bm25_raw = bm25_scores.get(cid, 0.0)
        bm25_norm = saturate_bm25(bm25_raw, k=bm25_k)
        combined = min(1.0, max(0.0, alpha * dense_sim + (1.0 - alpha) * bm25_norm))
        ranked.append(
            RetrievedChunk(
                chunk_id=cid,
                url=chunk["url"],
                title=chunk.get("title", ""),
                chunk_index=chunk["chunk_index"],
                text=chunk["text"],
                dense_score=round(dense_sim, 4),
                bm25_score=round(bm25_raw, 4),
                score=round(combined, 4),
            )
        )

    ranked.sort(key=lambda item: (item.score, item.dense_score, item.bm25_score), reverse=True)
    return ranked[:top_k]


def _pick_best_snippet(text: str, query_tokens: set[str], max_chars: int = 280) -> str:
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    if not sentences:
        return text[:max_chars].strip()
    if query_tokens:
        best = max(
            sentences,
            key=lambda s: (len(query_tokens & set(tokenize(s))), -len(s)),
        )
    else:
        best = sentences[0]
    if len(best) > max_chars:
        return best[: max_chars - 3].rstrip() + "..."
    return best.strip()


def answer_question(
    domain: str,
    question: str,
    *,
    top_k: int = 5,
    confidence_threshold: float = 0.35,
    alpha: float = DEFAULT_ALPHA,
    base_dir: Path = DEFAULT_INDEX_ROOT,
    embedder: Embedder | None = None,
) -> AskResponse:
    """Answer strictly from retrieved site chunks with URL citations or abstain."""
    normalized = normalize_domain(domain)
    chunks = hybrid_search(
        normalized,
        question,
        top_k=top_k,
        alpha=alpha,
        base_dir=base_dir,
        embedder=embedder,
    )

    if not chunks:
        return AskResponse(
            domain=normalized,
            question=question,
            answer=ABSTAIN_MESSAGE,
            abstained=True,
            confidence=0.0,
            citations=[],
            chunks=[],
        )

    best_score = chunks[0].score
    qualifying = [c for c in chunks if c.score >= confidence_threshold]
    if not qualifying:
        return AskResponse(
            domain=normalized,
            question=question,
            answer=ABSTAIN_MESSAGE,
            abstained=True,
            confidence=best_score,
            citations=[],
            chunks=chunks,
        )

    citations: list[Citation] = []
    url_to_citation_id: dict[str, int] = {}
    query_tokens = set(tokenize(question))
    answer_parts: list[str] = []

    for chunk in qualifying[:3]:
        if chunk.url not in url_to_citation_id:
            cid = len(citations) + 1
            url_to_citation_id[chunk.url] = cid
            citations.append(Citation(id=cid, url=chunk.url, title=chunk.title))
        citation_num = url_to_citation_id[chunk.url]
        snippet = _pick_best_snippet(chunk.text, query_tokens)
        if snippet:
            answer_parts.append(f"{snippet} [{citation_num}]")

    if not answer_parts:
        return AskResponse(
            domain=normalized,
            question=question,
            answer=ABSTAIN_MESSAGE,
            abstained=True,
            confidence=best_score,
            citations=[],
            chunks=chunks,
        )

    return AskResponse(
        domain=normalized,
        question=question,
        answer=" ".join(answer_parts),
        abstained=False,
        confidence=best_score,
        citations=citations,
        chunks=qualifying,
    )
