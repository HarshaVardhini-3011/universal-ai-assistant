"""Stage 5.1 regression tests: Fix A (ambiguity/missing-target guard), Fix B (context matching),
Fix C (smoothed BM25 + dedupe + exact-match boost), and Fix D (relevance-pruned prompt).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from backend.app.crawler import CrawledPage
from backend.app.indexer import index_domain_pages
from backend.app.planner import (
    _build_compact_page_map_payload,
    run_agent_step,
)
from backend.app.retriever import (
    _query_coverage_boost,
    _smoothed_bm25_scores,
    answer_question,
    hybrid_search,
    tokenize,
)
from backend.app.schemas import AgentRequest, PageMap


class ForbiddenLLM:
    """Raises if called — proves deterministic clarify/refusal never defers to LLM."""

    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("LLM must NOT be invoked when deterministic planner decides authoritatively!")


class MalformedLLM:
    def chat_json(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
        return {"decision": "act", "action_type": "click", "target_id": "invalid_id", "reason": "bad"}


class HashEmbedder:
    def __init__(self, dims: int = 64) -> None:
        self.dims = dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            toks = tokenize(text)
            if not toks:
                vec[-1] = 1.0
            else:
                for tok in toks:
                    d = hashlib.sha256(tok.encode("utf-8")).digest()
                    vec[int.from_bytes(d[:2], "big") % (self.dims - 1)] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def make_six_cart_pm() -> PageMap:
    items = [
        ("Sauce Labs Backpack", "$29.99"),
        ("Sauce Labs Bike Light", "$9.99"),
        ("Sauce Labs Bolt T-Shirt", "$15.99"),
        ("Sauce Labs Fleece Jacket", "$49.99"),
        ("Sauce Labs Onesie", "$7.99"),
        ("Test.allTheThings() T-Shirt", "$15.99"),
    ]
    elements = [
        {
            "id": f"e{i + 1}",
            "tag": "button",
            "role": "button",
            "name": "Add to cart",
            "input_type": None,
            "sensitive": False,
            "context": name,
            "price": price,
            "bbox": {"x": 10, "y": 10 + i * 80, "width": 120, "height": 34},
        }
        for i, (name, price) in enumerate(items)
    ]
    return PageMap.model_validate(
        {
            "url": "https://shop.example/inventory",
            "title": "Products",
            "captured_at": "2026-12-25T16:00:00Z",
            "headings": [{"level": 1, "text": "Products"}],
            "elements": elements,
            "truncated": False,
        }
    )


def make_similar_books_pm() -> PageMap:
    return PageMap.model_validate(
        {
            "url": "https://books.example/",
            "title": "Books",
            "captured_at": "2026-12-25T16:00:00Z",
            "headings": [{"level": 1, "text": "Books"}],
            "elements": [
                {"id": "e1", "tag": "a", "role": "link", "name": "Python Basics Vol 1", "input_type": None, "sensitive": False, "bbox": {"x": 10, "y": 10, "width": 120, "height": 20}},
                {"id": "e2", "tag": "a", "role": "link", "name": "Python Basics Vol 2", "input_type": None, "sensitive": False, "bbox": {"x": 10, "y": 40, "width": 120, "height": 20}},
                {"id": "e3", "tag": "input", "role": "button", "name": "Login", "input_type": "submit", "sensitive": False, "bbox": {"x": 10, "y": 80, "width": 90, "height": 32}},
            ],
            "truncated": False,
        }
    )


def test_fix_a_six_identical_buttons_clarifies_without_calling_llm() -> None:
    pm = make_six_cart_pm()
    for _ in range(2):  # repeated clarification requests stay consistent & safe
        res = run_agent_step(
            AgentRequest(goal="Click Add to cart", page_map=pm, mode="act"),
            llm=ForbiddenLLM(),
        )
        assert res.status == "clarify"
        assert res.planned_action is None
        assert "Sauce Labs Backpack" in (res.clarification_question or "")
        assert "3 more" in (res.clarification_question or "")


def test_fix_a_similar_titles_missing_nonexistent_hallucinated_and_ordinals() -> None:
    books_pm = make_similar_books_pm()
    cart_pm = make_six_cart_pm()

    cases = [
        ("Click Python Basics", books_pm),
        ("Add Ghost Widget to the cart", cart_pm),
        ("Click Quantum Flux Capacitor", books_pm),
        ("Click e99", books_pm),
        ("Open the first product", cart_pm),
        ("Select the cheapest book", books_pm),
    ]
    for goal, pm in cases:
        res = run_agent_step(
            AgentRequest(goal=goal, page_map=pm, mode="act"),
            llm=ForbiddenLLM(),
        )
        assert res.status == "clarify", f"Expected clarify for {goal!r}, got {res.status}"
        assert res.planned_action is None
        assert bool(res.clarification_question)


def test_fix_a_malformed_llm_fails_closed_on_semantic_goal() -> None:
    pm = make_similar_books_pm()
    res = run_agent_step(
        AgentRequest(goal="Please authenticate into this portal", page_map=pm, mode="act", max_retries=0),
        llm=MalformedLLM(),
    )
    assert res.status == "stop"
    assert res.planned_action is None


def test_fix_b_card_context_selects_exact_product_and_guide_matches_log_in() -> None:
    cart_pm = make_six_cart_pm()
    res = run_agent_step(
        AgentRequest(goal="Add the Sauce Labs Backpack to the cart", page_map=cart_pm, mode="act"),
        llm=ForbiddenLLM(),
    )
    assert res.status == "act"
    assert res.planned_action is not None
    assert res.planned_action.action.action == "click"
    assert res.planned_action.action.target_id == "e1"
    assert "Sauce Labs Backpack" in res.planned_action.reason

    # Compound phrase normalization: "log in" matches "Login" in Guide Mode.
    guide_res = run_agent_step(
        AgentRequest(goal="Guide me to log in", page_map=make_similar_books_pm(), mode="guide"),
        llm=None,
    )
    assert guide_res.status == "guide"
    assert guide_res.planned_action is None
    assert any(s.target_id == "e3" for s in guide_res.guide_steps)


def test_fix_c_smoothed_bm25_tiny_corpus_dedupe_and_abstain(tmp_path: Path) -> None:
    # Classic N=2 BM25Okapi degeneracy: matching term in 1 of 2 docs MUST score > 0.
    scores = _smoothed_bm25_scores(
        [["domain", "documentation", "examples"], ["other", "foreign", "words"]],
        ["domain", "examples"],
    )
    assert scores[0] > 0.0
    assert scores[1] == 0.0

    # Zero-overlap query gets strictly 0.0 coverage boost.
    assert _query_coverage_boost("domain documentation examples", ["subscription", "price"]) == 0.0
    assert _query_coverage_boost("domain documentation examples", ["domain", "examples"]) > 0.0

    # Deduplication prefers root '/' over '/index.html' on identical chunk bodies.
    embedder = HashEmbedder()
    shared_text = "A Light in the Attic costs £51.77 and is in stock now."
    index_domain_pages(
        "books.example",
        [
            CrawledPage(url="https://books.example/index.html", title="Home", depth=0, text=shared_text, outgoing_links=[], forms=[]),
            CrawledPage(url="https://books.example/", title="Home", depth=0, text=shared_text, outgoing_links=[], forms=[]),
            CrawledPage(url="https://books.example/about", title="About", depth=1, text="About this catalog website.", outgoing_links=[], forms=[]),
        ],
        base_dir=tmp_path,
        embedder=embedder,
    )
    chunks = hybrid_search("books.example", "Light in the Attic price", top_k=3, base_dir=tmp_path, embedder=embedder)
    assert len(chunks) == 2
    assert chunks[0].url == "https://books.example/"

    # Answerable exact-match question succeeds while unanswerable question abstains.
    ok_ans = answer_question("books.example", "What is the price of A Light in the Attic?", confidence_threshold=0.35, base_dir=tmp_path, embedder=embedder)
    assert ok_ans.abstained is False
    assert "£51.77" in ok_ans.answer
    assert len(ok_ans.citations) >= 1

    bad_ans = answer_question("books.example", "Who is the CEO of Mars Airlines?", confidence_threshold=0.35, base_dir=tmp_path, embedder=embedder)
    assert bad_ans.abstained is True


def test_fix_d_compact_payload_prunes_and_ranks_elements() -> None:
    elements = [
        {
            "id": f"e{i + 1}",
            "tag": "button",
            "role": "button",
            "name": "Special Target Item" if i == 60 else f"Filler button {i}",
            "input_type": None,
            "sensitive": False,
            "context": "Target Card" if i == 60 else None,
            "price": "$19.99" if i == 60 else None,
            "bbox": {"x": 0, "y": i * 20, "width": 100, "height": 20},
        }
        for i in range(75)
    ]
    pm = PageMap.model_validate(
        {
            "url": "https://dense.example/",
            "title": "Dense Catalog",
            "captured_at": "2026-12-25T16:00:00Z",
            "headings": [],
            "elements": elements,
            "truncated": False,
        }
    )
    raw = _build_compact_page_map_payload(pm, goal="Special Target Item", max_elements=25)
    parsed = json.loads(raw)
    assert len(parsed["elements"]) == 25
    assert parsed["truncated"] is True
    assert any(el["id"] == "e61" and el.get("context") == "Target Card" for el in parsed["elements"])
