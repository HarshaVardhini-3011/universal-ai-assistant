"""Single-domain Playwright crawler respecting robots.txt, depth, page cap, and polite delay."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from backend.app.schemas import SiteMap, SitemapForm, SitemapFormField, SitemapPage
from backend.app.storage import DEFAULT_INDEX_ROOT, normalize_domain, save_sitemap

USER_AGENT = "UniversalAIAssistant/0.1"
_STRIPPED_TAGS = ("script", "style", "noscript", "svg", "template", "iframe", "head")


@dataclass(frozen=True)
class FetchedPage:
    """Raw HTML returned by a page fetcher for one URL."""

    url: str
    html: str


@dataclass(frozen=True)
class CrawledPage:
    """Extracted clean text and structured metadata for one crawled page."""

    url: str
    title: str
    depth: int
    text: str
    outgoing_links: list[str]
    forms: list[SitemapForm]


@dataclass
class CrawlOutput:
    """Full crawler output including clean page text for downstream chunking."""

    domain: str
    start_url: str
    sitemap: SiteMap
    pages: list[CrawledPage] = field(default_factory=list)
    pages_skipped_robots: int = 0
    sitemap_path: Path | None = None


def normalize_url(raw_url: str, base_url: str | None = None) -> str | None:
    """Resolve and normalize an http(s) URL, stripping fragments and default ports.

    Returns None for non-http(s) schemes or malformed URLs.
    """
    stripped = raw_url.strip()
    if not stripped:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
        return None

    try:
        resolved = urljoin(base_url, stripped) if base_url else stripped
        parsed = urlparse(resolved)
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        return None

    host = (parsed.hostname or "").lower()
    if not host:
        return None

    port = parsed.port
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host
    else:
        netloc = f"{host}:{port}"

    path = parsed.path or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def is_same_domain(url: str, target_domain: str) -> bool:
    """Return True iff url is http(s) and its normalized host[:port] equals target_domain."""
    normalized = normalize_url(url)
    if normalized is None:
        return False
    try:
        return normalize_domain(normalized) == normalize_domain(target_domain)
    except ValueError:
        return False


class RobotsPolicy:
    """Wrapper around RobotFileParser supporting 404=allow, 401/403=disallow-all."""

    def __init__(self, parser: RobotFileParser | None = None, disallow_all: bool = False) -> None:
        self._parser = parser
        self._disallow_all = disallow_all

    def can_fetch(self, url: str, user_agent: str = USER_AGENT) -> bool:
        if self._disallow_all:
            return False
        if self._parser is None:
            return True
        return bool(self._parser.can_fetch(user_agent, url))


def parse_robots_txt(robots_text: str) -> RobotsPolicy:
    parser = RobotFileParser()
    parser.parse(robots_text.splitlines())
    return RobotsPolicy(parser=parser)


def fetch_robots_policy(start_url: str, timeout: float = 10.0) -> RobotsPolicy:
    """Fetch robots.txt from the starting origin."""
    parsed = urlparse(start_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    try:
        response = httpx.get(
            robots_url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.HTTPError:
        return RobotsPolicy()

    if response.status_code in {401, 403}:
        return RobotsPolicy(disallow_all=True)
    if response.status_code == 200:
        return parse_robots_txt(response.text)
    return RobotsPolicy()


def _collapse_whitespace(raw: str) -> str:
    return " ".join(raw.split())


def extract_page_content(url: str, html: str) -> tuple[str, str, list[str], list[SitemapForm]]:
    """Extract (title, clean_text, outgoing_links, forms) from untrusted HTML.

    Strips script/style/iframe tags and never captures form input values.
    """
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title is not None and soup.title.string is not None:
        title = _collapse_whitespace(soup.title.string)[:500]

    # Collect outgoing links before stripping tags (links live in body).
    links: list[str] = []
    seen_links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href")
        if not isinstance(href, str):
            continue
        normalized = normalize_url(href, base_url=url)
        if normalized is not None and normalized not in seen_links:
            seen_links.add(normalized)
            links.append(normalized)

    # Collect form metadata only (never values).
    forms: list[SitemapForm] = []
    for form in soup.find_all("form"):
        raw_action = form.get("action")
        action = (
            normalize_url(raw_action, base_url=url) or url
            if isinstance(raw_action, str) and raw_action.strip()
            else url
        )
        raw_method = form.get("method")
        method = (
            raw_method.strip().upper()[:16]
            if isinstance(raw_method, str) and raw_method.strip()
            else "GET"
        )
        fields: list[SitemapFormField] = []
        for control in form.find_all(["input", "select", "textarea"]):
            tag_name = control.name.lower()
            raw_name = control.get("name")
            field_name = (
                raw_name.strip()[:200]
                if isinstance(raw_name, str) and raw_name.strip()
                else None
            )
            if tag_name == "input":
                raw_type = control.get("type")
                field_type = (
                    raw_type.strip().lower()[:40]
                    if isinstance(raw_type, str) and raw_type.strip()
                    else "text"
                )
            else:
                field_type = tag_name
            required = control.has_attr("required")
            fields.append(SitemapFormField(name=field_name, type=field_type, required=required))
        forms.append(SitemapForm(action=action, method=method, fields=fields))

    # Strip non-content/executable elements before extracting plain text.
    for tag in soup.find_all(_STRIPPED_TAGS):
        tag.decompose()

    text = _collapse_whitespace(soup.get_text(separator=" "))
    return title, text, links, forms


def _playwright_crawl_loop(
    start_url: str,
    domain: str,
    max_depth: int,
    max_pages: int,
    delay_seconds: float,
    robots: RobotsPolicy | None,
    sleep_fn: Callable[[float], None],
) -> tuple[list[CrawledPage], int]:
    """Run BFS crawl using sync Playwright inside a single browser instance."""
    from playwright.sync_api import sync_playwright

    pages: list[CrawledPage] = []
    skipped_robots = 0
    visited: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(start_url, 0)])

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        try:
            while queue and len(pages) < max_pages:
                current_url, depth = queue.popleft()
                if current_url in visited:
                    continue
                if not is_same_domain(current_url, domain):
                    continue
                visited.add(current_url)

                if robots is not None and not robots.can_fetch(current_url):
                    skipped_robots += 1
                    continue

                if pages and delay_seconds > 0:
                    sleep_fn(delay_seconds)

                try:
                    response = page.goto(current_url, wait_until="domcontentloaded", timeout=20_000)
                    if response is not None:
                        content_type = response.headers.get("content-type", "")
                        if content_type and "html" not in content_type.lower():
                            continue
                    final_url = normalize_url(page.url) or current_url
                    if not is_same_domain(final_url, domain):
                        continue
                    visited.add(final_url)
                    html = page.content()
                except Exception:
                    continue

                title, text, links, forms = extract_page_content(final_url, html)
                pages.append(
                    CrawledPage(
                        url=final_url,
                        title=title,
                        depth=depth,
                        text=text,
                        outgoing_links=links,
                        forms=forms,
                    )
                )

                if depth < max_depth:
                    for link in links:
                        if link not in visited and is_same_domain(link, domain):
                            queue.append((link, depth + 1))
        finally:
            context.close()
            browser.close()

    return pages, skipped_robots


def crawl_site(
    start_url: str,
    *,
    max_depth: int = 2,
    max_pages: int = 25,
    delay_seconds: float = 0.5,
    respect_robots: bool = True,
    base_dir: Path = DEFAULT_INDEX_ROOT,
    fetcher: Callable[[str], FetchedPage | None] | None = None,
    robots_policy: RobotsPolicy | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> CrawlOutput:
    """Crawl a single domain strictly within max_depth/max_pages and save sitemap.json."""
    normalized_start = normalize_url(start_url)
    if normalized_start is None:
        raise ValueError(f"Invalid http(s) start URL: {start_url!r}")
    domain = normalize_domain(normalized_start)

    robots: RobotsPolicy | None = None
    if respect_robots:
        robots = robots_policy if robots_policy is not None else fetch_robots_policy(normalized_start)

    if fetcher is not None:
        pages: list[CrawledPage] = []
        skipped_robots = 0
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(normalized_start, 0)])

        while queue and len(pages) < max_pages:
            current_url, depth = queue.popleft()
            if current_url in visited:
                continue
            if not is_same_domain(current_url, domain):
                continue
            visited.add(current_url)

            if robots is not None and not robots.can_fetch(current_url):
                skipped_robots += 1
                continue

            if pages and delay_seconds > 0:
                sleep_fn(delay_seconds)

            fetched = fetcher(current_url)
            if fetched is None:
                continue

            final_url = normalize_url(fetched.url) or current_url
            if not is_same_domain(final_url, domain):
                continue
            visited.add(final_url)

            title, text, links, forms = extract_page_content(final_url, fetched.html)
            pages.append(
                CrawledPage(
                    url=final_url,
                    title=title,
                    depth=depth,
                    text=text,
                    outgoing_links=links,
                    forms=forms,
                )
            )

            if depth < max_depth:
                for link in links:
                    if link not in visited and is_same_domain(link, domain):
                        queue.append((link, depth + 1))
    else:
        pages, skipped_robots = _playwright_crawl_loop(
            start_url=normalized_start,
            domain=domain,
            max_depth=max_depth,
            max_pages=max_pages,
            delay_seconds=delay_seconds,
            robots=robots,
            sleep_fn=sleep_fn,
        )

    sitemap = SiteMap(
        domain=domain,
        start_url=normalized_start,
        crawled_at=datetime.now(timezone.utc).isoformat(),
        pages=[
            SitemapPage(
                url=p.url,
                title=p.title,
                depth=p.depth,
                outgoing_links=p.outgoing_links,
                forms=p.forms,
            )
            for p in pages
        ],
    )
    sitemap_path = save_sitemap(sitemap, base_dir=base_dir)

    return CrawlOutput(
        domain=domain,
        start_url=normalized_start,
        sitemap=sitemap,
        pages=pages,
        pages_skipped_robots=skipped_robots,
        sitemap_path=sitemap_path,
    )
