"""Safe domain normalization and local index persistence under backend/data/indexes/."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.app.schemas import SiteMap

DEFAULT_INDEX_ROOT = Path(__file__).resolve().parent.parent / "data" / "indexes"
_DOMAIN_ALLOWED_RE = re.compile(r"^[a-z0-9.-]+(?::\d{1,5})?$")
_SLUG_UNSAFE_RE = re.compile(r"[^a-z0-9._-]+")


def normalize_domain(raw_domain_or_url: str) -> str:
    """Normalize a domain (or URL) to lowercase host[:non-default-port].

    Raises ValueError on invalid inputs or path-traversal attempts.
    """
    value = raw_domain_or_url.strip().lower()
    if not value:
        raise ValueError("Domain must not be empty")
    if ".." in value or "\\" in value:
        raise ValueError("Invalid domain")

    if "://" in value:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("URL must use http or https scheme with a valid host")
        host = (parsed.hostname or "").lower()
        port = parsed.port
        scheme = parsed.scheme
    else:
        if "/" in value or "?" in value or "#" in value:
            raise ValueError("Domain must not contain path, query, or fragment")
        parsed = urlparse(f"http://{value}")
        host = (parsed.hostname or "").lower()
        port = parsed.port
        scheme = "http"

    if not host or host.startswith(".") or host.endswith(".") or ".." in host:
        raise ValueError(f"Invalid domain: {raw_domain_or_url!r}")

    if port is not None:
        if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
            netloc = host
        else:
            netloc = f"{host}:{port}"
    else:
        netloc = host

    if not _DOMAIN_ALLOWED_RE.match(netloc):
        raise ValueError(f"Invalid domain characters: {raw_domain_or_url!r}")

    return netloc


def domain_to_slug(domain: str) -> str:
    """Convert a normalized domain into a filesystem- and Chroma-safe slug."""
    normalized = normalize_domain(domain)
    slug = normalized.replace(":", "_")
    slug = _SLUG_UNSAFE_RE.sub("_", slug).strip("._-")
    if not slug:
        raise ValueError(f"Could not derive safe slug for domain: {domain!r}")
    return slug[:120]


def chroma_collection_name(domain: str) -> str:
    """Derive a valid ChromaDB collection name (3-63 chars, [a-z0-9._-])."""
    slug = domain_to_slug(domain)
    raw = f"site_{slug}"
    if len(raw) > 63:
        raw = raw[:63].rstrip("._-")
    return raw


def get_index_dir(domain: str, base_dir: Path = DEFAULT_INDEX_ROOT) -> Path:
    """Resolve backend/data/indexes/<domain_slug> safely inside base_dir."""
    root = base_dir.resolve()
    target = (root / domain_to_slug(domain)).resolve()
    if root not in target.parents:
        raise ValueError("Resolved index directory escapes base_dir")
    return target


def get_sitemap_path(domain: str, base_dir: Path = DEFAULT_INDEX_ROOT) -> Path:
    return get_index_dir(domain, base_dir) / "sitemap.json"


def get_chunks_path(domain: str, base_dir: Path = DEFAULT_INDEX_ROOT) -> Path:
    return get_index_dir(domain, base_dir) / "chunks.json"


def get_chroma_dir(domain: str, base_dir: Path = DEFAULT_INDEX_ROOT) -> Path:
    return get_index_dir(domain, base_dir) / "chroma"


def save_sitemap(sitemap: SiteMap, base_dir: Path = DEFAULT_INDEX_ROOT) -> Path:
    path = get_sitemap_path(sitemap.domain, base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(sitemap.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_sitemap(domain: str, base_dir: Path = DEFAULT_INDEX_ROOT) -> SiteMap:
    path = get_sitemap_path(domain, base_dir)
    return SiteMap.model_validate_json(path.read_text(encoding="utf-8"))


def save_chunks(
    domain: str,
    chunks: list[dict[str, Any]],
    base_dir: Path = DEFAULT_INDEX_ROOT,
) -> Path:
    path = get_chunks_path(domain, base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_chunks(domain: str, base_dir: Path = DEFAULT_INDEX_ROOT) -> list[dict[str, Any]]:
    path = get_chunks_path(domain, base_dir)
    if not path.exists():
        raise FileNotFoundError(f"No chunks index found for domain '{normalize_domain(domain)}'")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Corrupted chunks.json: expected a list")
    return data
