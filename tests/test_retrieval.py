"""Tests for Phase 3 chunking, ChromaDB + BM25 hybrid retrieval, citations, and abstention."""

import hashlib
import math
from pathlib import Path

import pytest

from backend.app.crawler import CrawledPage
from backend.app.indexer import build_chunks_from_pages, chunk_text, index_domain_pages
from backend.app.retriever import ABSTAIN_MESSAGE, answer_question, hybrid_search, tokenize


class HashEmbedder:
    """Deterministic offline bag-of-words embedder for fast unit tests."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            tokens = tokenize(text)
            if not tokens:
                vec[-1] = 1.0
            else:
                for tok in tokens:
                    digest = hashlib.sha256(tok.encode("utf-8")).digest()
                    bucket = int.from_bytes(digest[:2], "big") % (self.dims - 1)
                    vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def sample_pages() -> list[CrawledPage]:
    return [
        CrawledPage(
            url="https://docs.example/pricing",
            title="Pricing Plans",
            depth=1,
            text=(
                "Our Starter plan costs zero dollars per month and includes local indexing. "
                "The Team plan adds shared workspaces and priority email support. "
                "Annual billing provides a twenty percent discount on Team plans."
            ),
            outgoing_links=[],
            forms=[],
        ),
        CrawledPage(
            url="https://docs.example/refunds",
            title="Refund Policy",
            depth=1,
            text=(
                "Customers may request a full refund within thirty days of purchase. "
                "Refund requests are processed back to the original payment method within five business days."
            ),
            outgoing_links=[],
            forms=[],
        ),
        CrawledPage(
            url="https://docs.example/security",
            title="Security Overview",
            depth=1,
            text=(
                "All embeddings are computed locally using open-source models. "
                "Password, OTP, and payment card values are excluded from page maps."
            ),
            outgoing_links=[],
            forms=[],
        ),
    ]


def test_chunk_text_overlaps_and_preserves_metadata() -> None:
    long_text = " ".join(f"word{i}" for i in range(180))
    pieces = chunk_text(long_text, chunk_size=200, chunk_overlap=40)

    assert len(pieces) > 2
    assert all(len(p) <= 200 for p in pieces)
    # Check overlap between adjacent chunks.
    assert set(pieces[0].split()) & set(pieces[1].split())

    pages = [
        CrawledPage(
            url="https://docs.example/a",
            title="Page A",
            depth=0,
            text=long_text,
            outgoing_links=[],
            forms=[],
        )
    ]
    records = build_chunks_from_pages(pages, chunk_size=200, chunk_overlap=40)
    assert len(records) == len(pieces)
    assert records[0]["url"] == "https://docs.example/a"
    assert records[0]["title"] == "Page A"
    assert records[0]["chunk_index"] == 0
    # Deterministic chunk IDs across runs.
    records_again = build_chunks_from_pages(pages, chunk_size=200, chunk_overlap=40)
    assert [r["chunk_id"] for r in records] == [r["chunk_id"] for r in records_again]

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, chunk_overlap=10)


def test_hybrid_search_ranks_relevant_chunks_with_citations(tmp_path: Path) -> None:
    embedder = HashEmbedder()
    count = index_domain_pages(
        "docs.example",
        sample_pages(),
        base_dir=tmp_path,
        embedder=embedder,
    )
    assert count == 3

    results = hybrid_search(
        "docs.example",
        "What is the refund policy within thirty days?",
        top_k=3,
        base_dir=tmp_path,
        embedder=embedder,
    )
    assert len(results) == 3
    assert results[0].url == "https://docs.example/refunds"
    assert results[0].dense_score > 0.0
    assert results[0].bm25_score > 0.0
    assert results[0].score >= results[1].score

    response = answer_question(
        "docs.example",
        "What is the refund policy within thirty days?",
        top_k=3,
        confidence_threshold=0.30,
        base_dir=tmp_path,
        embedder=embedder,
    )
    assert response.abstained is False
    assert "[1]" in response.answer
    assert "refund" in response.answer.lower()
    assert len(response.citations) >= 1
    assert response.citations[0].url == "https://docs.example/refunds"


def test_answer_question_abstains_when_below_confidence_threshold(tmp_path: Path) -> None:
    embedder = HashEmbedder()
    index_domain_pages(
        "docs.example",
        sample_pages(),
        base_dir=tmp_path,
        embedder=embedder,
    )

    response = answer_question(
        "docs.example",
        "What is the orbital velocity of Neptune?",
        top_k=3,
        confidence_threshold=0.35,
        base_dir=tmp_path,
        embedder=embedder,
    )
    assert response.abstained is True
    assert response.answer == ABSTAIN_MESSAGE
    assert response.citations == []
    assert response.confidence < 0.35


def test_answer_question_handles_empty_index_and_missing_domain(tmp_path: Path) -> None:
    embedder = HashEmbedder()
    index_domain_pages("empty.example", [], base_dir=tmp_path, embedder=embedder)

    empty_res = answer_question(
        "empty.example",
        "Anything here?",
        base_dir=tmp_path,
        embedder=embedder,
    )
    assert empty_res.abstained is True
    assert empty_res.answer == ABSTAIN_MESSAGE
    assert empty_res.confidence == 0.0

    with pytest.raises(FileNotFoundError):
        answer_question(
            "never-crawled.example",
            "Hello?",
            base_dir=tmp_path,
            embedder=embedder,
        )
