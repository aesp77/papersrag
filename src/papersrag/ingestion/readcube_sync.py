"""Live sync from the ReadCube Papers cloud library (ported from papers-classifier).

papers-classifier pulls the library through ReadCube's web sync API using the
browser session you are already signed in with: you copy one request as cURL
from DevTools, and ``parse_curl`` keeps its cookies, client id and version.
No passwords, no API keys. This module does the same, then writes
``papers_extracted.jsonl`` in the exact format ``readcube_import`` reads, so a
sync is "extract + import" in one command (``rag sync-readcube``).

Read only: nothing here writes to ReadCube.

The auth file holds live session cookies: it lives under ``data/`` (gitignored)
with owner-only permissions. Never commit it.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

SYNC_BASE = "https://sync.readcube.com"
ORIGIN = "https://app.readcube.com"
REQUIRED_COOKIES = ("_readcube_session", "user_web_token")
DEFAULT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/147.0.0.0 Safari/537.36")


class AuthError(RuntimeError):
    """The session cookies expired: copy a fresh cURL and run ``rag readcube-login``."""


# --------------------------------------------------------------------------- auth

@dataclass
class ReadCubeAuth:
    cookie_header: str
    client_id: str
    client_version: str
    user_agent: str = DEFAULT_UA
    collection_id: str | None = None

    @classmethod
    def load(cls, path: Path) -> ReadCubeAuth:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Copy a sync.readcube.com request as cURL from DevTools "
                "and run `rag readcube-login --from-file <file>`.")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: data.get(k) for k in cls.__dataclass_fields__ if k in data})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:  # Windows: best effort
            pass


_HEADER_RE = re.compile(r"-H\s+(['\"])(?P<name>[^:'\"]+):\s*(?P<value>.*?)\1", re.DOTALL)
_B_FLAG_RE = re.compile(r"(?:-b|--cookie)\s+(['\"])(?P<value>.*?)\1", re.DOTALL)
_URL_RE = re.compile(r"curl\s+(?:-X\s+\w+\s+)?(['\"])(?P<url>https?://[^'\"]+)\1")
_COLLECTION_RE = re.compile(r"/collections/(?P<id>[0-9a-fA-F-]{36})")


def _header(text: str, name: str) -> str | None:
    for m in _HEADER_RE.finditer(text):
        if m.group("name").strip().lower() == name:
            return m.group("value").strip()
    return None


def parse_curl(text: str) -> ReadCubeAuth:
    """Pull cookies, client_id/version, User-Agent and collection id out of a
    DevTools "Copy as cURL (bash)" of any sync.readcube.com request."""
    cookie = _header(text, "cookie")
    if not cookie and (m := _B_FLAG_RE.search(text)):
        cookie = m.group("value").strip()
    if not cookie:
        raise ValueError("No cookie found in the pasted cURL.")
    present = {c.split("=", 1)[0].strip() for c in cookie.split(";") if "=" in c}
    missing = [c for c in REQUIRED_COOKIES if c not in present]
    if missing:
        raise ValueError(f"Cookie string is missing {missing}; copy a sync.readcube.com request.")
    m = _URL_RE.search(text)
    url = m.group("url") if m else ""
    q = parse_qs(urlparse(url).query)
    client_id, client_version = (q.get("client_id") or [None])[0], (q.get("client_version")
                                                                     or [None])[0]
    if not client_id or not client_version:
        raise ValueError("No client_id/client_version in the cURL URL; copy a request to "
                         "sync.readcube.com that has them.")
    col = _COLLECTION_RE.search(url)
    return ReadCubeAuth(cookie_header=cookie, client_id=client_id,
                        client_version=client_version,
                        user_agent=_header(text, "user-agent") or DEFAULT_UA,
                        collection_id=col.group("id") if col else None)


# ------------------------------------------------------------------------- client

class SyncClient:
    """Read-only client for the sync API: paced, retries 429/5xx, 401 -> AuthError."""

    def __init__(self, auth: ReadCubeAuth, http: httpx.Client | None = None,
                 min_interval_s: float = 0.7, sleep=time.sleep):
        self.auth = auth
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._last = 0.0
        self.http = http or httpx.Client(timeout=30)
        self.headers = {"accept": "application/json", "origin": ORIGIN,
                        "user-agent": auth.user_agent, "cookie": auth.cookie_header}

    def _pace(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            self._sleep(wait)
        self._last = time.monotonic()

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict:
        merged = {"client": "webapp", "client_id": self.auth.client_id,
                  "client_version": self.auth.client_version} | (params or {})
        for attempt in range(4):
            self._pace()
            r = self.http.get(url, params=merged, headers=self.headers)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise AuthError("ReadCube rejected the session cookies (expired or rotated). "
                                "Copy a fresh cURL and run `rag readcube-login`.")
            if r.status_code == 429 or r.status_code >= 500:
                self._sleep(float(r.headers.get("Retry-After", 2 * (attempt + 1))))
                continue
            r.raise_for_status()
        raise RuntimeError(f"ReadCube: gave up on {url} after retries")

    def list_names(self, collection_id: str) -> dict[str, str]:
        payload = self.get_json(f"{SYNC_BASE}/collections/{collection_id}/lists")
        return {e["id"]: e["name"] for e in (payload.get("lists") or [])
                if isinstance(e, dict) and e.get("id") and e.get("name")}

    def iter_items(self, collection_id: str, size: int = 100) -> Iterator[dict]:
        scroll_id, seen = None, 0
        while True:
            params: dict[str, Any] = {"size": size, "sort[]": ["year,desc", "created,asc"]}
            if scroll_id:
                params["scroll_id"] = scroll_id
            page = self.get_json(f"{SYNC_BASE}/collections/{collection_id}/items", params)
            items = page.get("items") or []
            if not items:
                return
            yield from items
            seen += len(items)
            scroll_id, total = page.get("scroll_id"), page.get("total")
            if not scroll_id or (total is not None and seen >= total):
                return


# ------------------------------------------------------------------------ records

_LATEX = [re.compile(p) for p in (
    r"\\documentclass\s*(\[[^\]]*\])?\s*\{[^}]*\}", r"\\usepackage\s*(\[[^\]]*\])?\s*\{[^}]*\}",
    r"\\setlength\s*\{[^}]*\}\s*\{[^}]*\}", r"\\begin\s*\{[^}]*\}", r"\\end\s*\{[^}]*\}")]
_KEEP_ARG = re.compile(r"\\(?:hbox|mathrm|text)\s*\{([^}]*)\}")


def clean_abstract(text: str | None) -> str:
    """Strip the LaTeX preamble junk ReadCube sometimes stores in abstracts."""
    if not text:
        return ""
    out = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.DOTALL)
    for p in _LATEX:
        out = p.sub(" ", out)
    out = _KEEP_ARG.sub(lambda m: m.group(1), out)
    out = re.sub(r"\\[A-Za-z]+\b\*?", " ", out).replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", out).strip()


_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(?P<id>[\w./-]+)", re.IGNORECASE)
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(?P<id>[\w./-]+?)(?:v\d+)?(?:\.pdf)?"
                        r"(?:[?#].*)?$", re.IGNORECASE)


def arxiv_id_of(ext_ids: dict, article: dict) -> str | None:
    raw = ext_ids.get("arxiv") or ext_ids.get("arxiv_id")
    if not raw and (m := _ARXIV_DOI.search(ext_ids.get("doi") or "")):
        raw = m.group("id")
    if not raw and (m := _ARXIV_URL.search(article.get("url") or "")):
        raw = m.group("id")
    if not raw:
        return None
    raw = raw.strip().rstrip("/").replace(".pdf", "")
    return re.sub(r"v\d+$", "", raw)


def build_record(item: dict, list_names: dict[str, str]) -> dict:
    """Raw sync item -> the papers_extracted.jsonl record readcube_import expects."""
    article = item.get("article") or {}
    ext = item.get("ext_ids") or {}
    user = item.get("user_data") or {}
    aid = arxiv_id_of(ext, article)
    doi = ext.get("doi")
    urls = {"arxiv": f"https://arxiv.org/abs/{aid}" if aid else None,
            "doi": f"https://doi.org/{doi}" if doi else None,
            "publisher": article.get("url")}
    best = urls["arxiv"] or urls["doi"] or urls["publisher"]
    return {"id": item.get("id"), "title": article.get("title"),
            "authors": article.get("authors") or [], "year": article.get("year"), "doi": doi,
            "abstract": clean_abstract(article.get("abstract")),
            "journal": article.get("journal"),
            "tags": [list_names.get(i, i) for i in item.get("list_ids") or []],
            "urls": urls, "best_url": best, "created": user.get("created"),
            "modified": user.get("modified"), "unread": user.get("unread"),
            "deleted": bool(item.get("deleted", False)), "source": "readcube_sync_api"}


@dataclass
class SyncReport:
    total: int
    new_ids: list[str]
    path: Path


def sync_extract(client: SyncClient, collection_id: str, export_dir: Path) -> SyncReport:
    """Pull every item and (atomically) rewrite ``export_dir/papers_extracted.jsonl``.
    Returns which ReadCube ids were not in the previous file."""
    export_dir.mkdir(parents=True, exist_ok=True)
    out = export_dir / "papers_extracted.jsonl"
    before: set[str] = set()
    if out.exists():
        before = {json.loads(line).get("id") for line in out.read_text("utf-8").splitlines()
                  if line.strip()}
    try:
        names = client.list_names(collection_id)
    except AuthError:
        raise
    except (httpx.HTTPError, RuntimeError, ValueError):  # lists are cosmetic: use raw ids
        names = {}
    tmp = out.with_suffix(".jsonl.tmp")
    seen: set[str] = set()
    new: list[str] = []
    with tmp.open("w", encoding="utf-8") as fh:
        for item in client.iter_items(collection_id):
            iid = item.get("id")
            if not iid or iid in seen:
                continue
            seen.add(iid)
            if iid not in before:
                new.append(iid)
            fh.write(json.dumps(build_record(item, names), ensure_ascii=False) + "\n")
    if not seen:  # never replace a good export with an empty one
        tmp.unlink(missing_ok=True)
        raise RuntimeError("ReadCube returned no items; kept the previous export.")
    tmp.replace(out)
    return SyncReport(total=len(seen), new_ids=new, path=out)
