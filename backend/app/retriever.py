"""Hybrid dense (ChromaDB) + sparse (BM25) retrieval and grounded extractive answering."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
_SENTENCE_SPLIT_RE = re.compile(r"(?<!\.\.\.)(?<!\u2026)(?<=[.!?])\s+")
_CURRENCY_RE = re.compile(r"(?:[$£€¥₹]\s?\d{1,6}(?:[.,]\d{2})?|\d{1,6}(?:[.,]\d{2})\s?(?:USD|EUR|GBP|INR))")
_PRICE_QUERY_TERMS: frozenset[str] = frozenset({"price", "priced", "prices", "cost", "costs", "fee", "fees", "pricing", "much"})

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


def _smoothed_bm25_scores(
    tokenized_corpus: list[list[str]],
    query_tokens: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Non-negative smoothed BM25 (Lucene IDF: log(1 + (N-df+0.5)/(df+0.5))).

    Fixes classic BM25Okapi degeneracy where IDF collapses to 0.0 on tiny corpora
    (e.g., N=2 chunks where a matching term appears in 1 chunk: ln(1.5/1.5) == 0).
    """
    n_docs = len(tokenized_corpus)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_lens = [len(doc) for doc in tokenized_corpus]
    avgdl = sum(doc_lens) / n_docs if n_docs > 0 else 0.0
    if avgdl <= 0.0:
        return [0.0] * n_docs

    unique_q = set(query_tokens)
    doc_freqs: dict[str, int] = {t: 0 for t in unique_q}
    doc_tfs: list[Counter[str]] = []
    for doc in tokenized_corpus:
        tf = Counter(doc)
        doc_tfs.append(tf)
        for term in unique_q:
            if tf.get(term, 0) > 0:
                doc_freqs[term] += 1

    idfs: dict[str, float] = {
        term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for term, df in doc_freqs.items()
    }

    scores: list[float] = []
    for tf, dl in zip(doc_tfs, doc_lens):
        total = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            total += idfs[term] * ((freq * (k1 + 1.0)) / denom)
        scores.append(max(0.0, total))
    return scores


def _normalized_chunk_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _canonical_url_rank(url: str) -> tuple[int, int]:
    """Prefer root '/' over '/index.html' and shorter canonical URLs when deduplicating."""
    parsed = urlparse(url)
    is_index = 1 if parsed.path.lower().endswith("/index.html") else 0
    return (is_index, len(url))


def _query_coverage_boost(text: str, query_tokens: list[str]) -> float:
    """Small exact non-stopword coverage boost (strictly 0.0 when no terms match)."""
    if not query_tokens:
        return 0.0
    unique_q = set(query_tokens)
    doc_tokens = set(tokenize(text))
    overlap = len(unique_q & doc_tokens)
    if overlap == 0:
        return 0.0
    ratio = overlap / len(unique_q)
    # Require >= 50% token match OR >= 2 exact terms before granting full boost.
    if ratio < 0.5 and overlap < 2:
        return 0.0
    return min(0.12, 0.12 * ratio)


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
    """Run dense ChromaDB + smoothed BM25 hybrid retrieval with deduplication."""
    normalized = normalize_domain(domain)
    chunks = load_chunks(normalized, base_dir=base_dir)
    if not chunks:
        return []

    chunk_by_id: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in chunks}

    # 1. Sparse smoothed BM25 scores (handles both large and tiny N<=4 corpora cleanly).
    tokenized_corpus = [
        tokenize(f"{c.get('title', '')} {c.get('text', '')}")
        for c in chunks
    ]
    query_tokens = tokenize(question)
    bm25_scores: dict[str, float] = {}
    if query_tokens and any(tokenized_corpus):
        raw_scores = _smoothed_bm25_scores(tokenized_corpus, query_tokens)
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
            n_results = min(len(chunks), max(top_k * 4, 12))
            query_result = collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                include=["distances"],
            )
            ids_row = (query_result.get("ids") or [[]])[0]
            dists_row = (query_result.get("distances") or [[]])[0]
            for cid, dist in zip(ids_row, dists_row):
                dense_scores[cid] = max(0.0, min(1.0, 1.0 - float(dist)))

    # 3. Combine dense + smoothed BM25 + exact-match coverage boost (0.0 on zero overlap).
    ranked: list[RetrievedChunk] = []
    for cid, chunk in chunk_by_id.items():
        dense_sim = dense_scores.get(cid, 0.0)
        bm25_raw = bm25_scores.get(cid, 0.0)
        bm25_norm = saturate_bm25(bm25_raw, k=bm25_k)
        boost = _query_coverage_boost(
            f"{chunk.get('title', '')} {chunk.get('text', '')}",
            query_tokens,
        )
        combined = min(1.0, max(0.0, alpha * dense_sim + (1.0 - alpha) * bm25_norm + boost))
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

    ranked.sort(
        key=lambda item: (item.score, item.dense_score, item.bm25_score, -_canonical_url_rank(item.url)[0], -_canonical_url_rank(item.url)[1]),
        reverse=True,
    )

    # 4. Deduplicate identical chunk bodies (e.g. '/' vs '/index.html').
    deduped: list[RetrievedChunk] = []
    seen_texts: set[str] = set()
    for item in ranked:
        key = _normalized_chunk_key(item.text)
        if key in seen_texts:
            continue
        seen_texts.add(key)
        deduped.append(item)
        if len(deduped) >= top_k:
            break
    return deduped


def _pick_best_snippet(text: str, query_tokens: set[str], max_chars: int = 280) -> str:
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    if not sentences:
        return text[:max_chars].strip()
    wants_price = bool(query_tokens & _PRICE_QUERY_TERMS)
    if query_tokens:
        def _rank(s: str) -> tuple[int, int, int]:
            overlap = len(query_tokens & set(tokenize(s)))
            has_price = 1 if (wants_price and overlap > 0 and _CURRENCY_RE.search(s)) else 0
            return (overlap, has_price, -len(s))

        best = max(sentences, key=_rank)
    else:
        best = sentences[0]
    best = best.strip()
    if len(best) <= max_chars:
        return best

    # Focus window around the earliest matching query token so values like "£51.77"
    # following long catalog prefixes are preserved instead of truncated away.
    anchor = 0
    if query_tokens:
        positions = [
            m.start()
            for m in _TOKEN_RE.finditer(best.lower())
            if m.group(0) in query_tokens
        ]
        if positions:
            anchor = max(0, positions[0] - 24)
    if anchor + max_chars > len(best):
        anchor = max(0, len(best) - max_chars)
    prefix = "..." if anchor > 0 else ""
    suffix = "..." if anchor + max_chars < len(best) else ""
    window = best[anchor : anchor + max_chars - len(prefix) - len(suffix)].strip()
    return f"{prefix}{window}{suffix}"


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
