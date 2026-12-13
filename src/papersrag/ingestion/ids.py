"""Stable document identifiers.

* PDF  -> sha256 of the file bytes: the same file added twice is one document,
  wherever it lives on disk.
* URL  -> sha256 of the canonical URL: tracking params and fragments do not
  create duplicates. Page content can change, so it gets its own content_hash.
"""

from __future__ import annotations

import hashlib
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING = re.compile(r"^(utm_|fbclid$|gclid$|mc_|ref$|ref_src$)")


def sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def pdf_doc_id(pdf_bytes: bytes) -> str:
    return sha16(pdf_bytes)


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = (parts.scheme or "https").lower()
    if scheme == "http":
        scheme = "https"
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/") or "/"
    query = sorted((k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k))
    return urlunsplit((scheme, host, path, urlencode(query), ""))


def url_doc_id(url: str) -> str:
    return sha16(canonical_url(url).encode())


def content_hash(text: str) -> str:
    return sha16(text.encode())


_ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$")


def arxiv_id(url: str) -> str | None:
    """Return the version-less arXiv id from an abs/pdf URL, if any."""
    m = _ARXIV_ID.search(url.strip().split("?")[0].split("#")[0].rstrip("/"))
    return m.group(1) if m else None
