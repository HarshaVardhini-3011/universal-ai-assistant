"""Tests for Phase 3 URL normalization, domain locking, robots.txt, and BFS crawler."""

from pathlib import Path

import pytest

from backend.app.crawler import (
    FetchedPage,
    RobotsPolicy,
    crawl_site,
    extract_page_content,
    is_same_domain,
    normalize_url,
    parse_robots_txt,
)
from backend.app.storage import (
    chroma_collection_name,
    get_index_dir,
    load_sitemap,
    normalize_domain,
)


def test_normalize_url_and_domain_lock() -> None:
    assert normalize_url("https://Example.COM:443/docs#section") == "https://example.com/docs"
    assert normalize_url("http://example.com:80/a?b=1#x") == "http://example.com/a?b=1"
    assert normalize_url("/pricing", base_url="https://example.com/home") == "https://example.com/pricing"
    assert normalize_url("mailto:test@example.com") is None
    assert normalize_url("javascript:alert(1)") is None
    assert normalize_url("data:text/html,hi") is None

    assert is_same_domain("https://example.com/about", "example.com") is True
    assert is_same_domain("https://example.com:443/about", "example.com") is True
    assert is_same_domain("https://sub.example.com/about", "example.com") is False
    assert is_same_domain("https://other.example/about", "example.com") is False
    assert is_same_domain("http://localhost:8000/docs", "localhost:8000") is True
    assert is_same_domain("http://localhost:9000/docs", "localhost:8000") is False


def test_storage_rejects_path_traversal_and_derives_safe_slugs(tmp_path: Path) -> None:
    assert normalize_domain("https://Example.COM:443/path") == "example.com"
    assert normalize_domain("localhost:8000") == "localhost:8000"
    assert chroma_collection_name("localhost:8000") == "site_localhost_8000"

    target = get_index_dir("example.com", base_dir=tmp_path)
    assert tmp_path.resolve() in target.parents

    for bad in ("../etc", "a/b", "evil\\path", "example..com", ""):
        with pytest.raises(ValueError):
            normalize_domain(bad)


def test_extract_page_content_strips_scripts_and_excludes_form_values() -> None:
    html = """
    <html>
      <head>
        <title>  Account   Settings </title>
        <script>window.secret = "do-not-index";</script>
        <style>.hidden { display: none; }</style>
      </head>
      <body>
        <h1>Manage your account</h1>
        <p>Reset your notification preferences here.</p>
        <a href="/help#faq">Help</a>
        <a href="https://external.example/out">External</a>
        <a href="javascript:void(0)">Ignore</a>
        <form action="/login" method="post">
          <input type="email" name="email" value="alice@example.com" required />
          <input type="password" name="password" value="super-secret-value" required />
          <select name="role"><option value="user">User</option></select>
        </form>
      </body>
    </html>
    """

    title, text, links, forms = extract_page_content("https://example.com/settings", html)

    assert title == "Account Settings"
    assert "do-not-index" not in text
    assert "display: none" not in text
    assert "Manage your account" in text
    assert "Reset your notification preferences here." in text
    assert links == ["https://example.com/help", "https://external.example/out"]
    assert len(forms) == 1
    assert forms[0].action == "https://example.com/login"
    assert forms[0].method == "POST"
    assert [f.name for f in forms[0].fields] == ["email", "password", "role"]
    assert [f.type for f in forms[0].fields] == ["email", "password", "select"]
    serialized_form = forms[0].model_dump_json()
    assert "super-secret-value" not in serialized_form
    assert "alice@example.com" not in serialized_form


def test_crawl_respects_robots_domain_lock_depth_pages_and_delay(tmp_path: Path) -> None:
    pages_by_url = {
        "https://example.com/": """
            <html><head><title>Home</title></head><body>
              <p>Welcome home.</p>
              <a href="/docs">Docs</a>
              <a href="/private">Private</a>
              <a href="https://other.example/leak">External</a>
            </body></html>
        """,
        "https://example.com/docs": """
            <html><head><title>Docs</title></head><body>
              <p>Getting started guide.</p>
              <a href="/docs/deep">Deep</a>
              <a href="/">Home</a>
            </body></html>
        """,
        "https://example.com/docs/deep": """
            <html><head><title>Deep</title></head><body><p>Depth 2 page.</p></body></html>
        """,
        "https://example.com/private": """
            <html><head><title>Private</title></head><body><p>Should not be crawled.</p></body></html>
        """,
    }
    robots = parse_robots_txt("User-agent: *\nDisallow: /private\n")
    fetched_urls: list[str] = []
    delays: list[float] = []

    def fake_fetcher(url: str) -> FetchedPage | None:
        fetched_urls.append(url)
        html = pages_by_url.get(url)
        return FetchedPage(url=url, html=html) if html is not None else None

    output = crawl_site(
        "https://example.com/",
        max_depth=1,
        max_pages=5,
        delay_seconds=0.25,
        respect_robots=True,
        base_dir=tmp_path,
        fetcher=fake_fetcher,
        robots_policy=robots,
        sleep_fn=delays.append,
    )

    assert output.domain == "example.com"
    assert fetched_urls == ["https://example.com/", "https://example.com/docs"]
    assert output.pages_skipped_robots == 1
    assert delays == [0.25]
    assert output.sitemap_path is not None and output.sitemap_path.exists()

    loaded = load_sitemap("example.com", base_dir=tmp_path)
    assert [p.url for p in loaded.pages] == ["https://example.com/", "https://example.com/docs"]

    # Also confirm max_pages caps crawl strictly.
    capped = crawl_site(
        "https://example.com/",
        max_depth=2,
        max_pages=1,
        delay_seconds=0.0,
        respect_robots=False,
        base_dir=tmp_path,
        fetcher=fake_fetcher,
    )
    assert len(capped.pages) == 1

    # Confirm disallow-all robots policy skips start URL.
    blocked = crawl_site(
        "https://example.com/",
        respect_robots=True,
        base_dir=tmp_path,
        fetcher=fake_fetcher,
        robots_policy=RobotsPolicy(disallow_all=True),
    )
    assert len(blocked.pages) == 0
    assert blocked.pages_skipped_robots == 1
