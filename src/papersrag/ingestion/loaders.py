"""Loaders turn a PDF file or a URL into a ``ParsedDocument``.

PDFs use ``PyMuPDF4LLMLoader`` (langchain-pymupdf4llm). It emits Markdown, so
headings, lists and tables survive, and with ``use_layout`` it handles
two-column papers. Maths stays as text; see docs/stage5-retrieval-quality.md
for the trade-off versus heavier parsers (Docling, Marker, Nougat).

Web articles use trafilatura, which strips navigation and ads and returns
Markdown plus metadata. URLs that serve a PDF (arXiv, most journals) are
downloaded and routed to the PDF loader.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import httpx

from papersrag.ingestion.ids import arxiv_id
from papersrag.ingestion.models import Page, ParsedDocument

log = logging.getLogger(__name__)

USER_AGENT = "papersrag/0.1 (personal reading library)"
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+[^\s\"<>.,;])", re.I)


def _pdf_date(raw: str | None) -> str | None:
    # PDF dates look like "D:20240105120000Z"
    if not raw:
        return None
    m = re.search(r"(\d{4})(\d{2})?(\d{2})?", raw)
    if not m:
        return None
    y, mo, d = m.groups()
    return "-".join(x for x in (y, mo, d) if x)


def _split_authors(raw: str | None) -> list[str]:
    if not raw:
        return []
    parts = re.split(r";|,(?=\s*[A-Z][a-z]*\.?\s)|\band\b", raw)
    return [p.strip() for p in parts if p.strip()]


def _guess_title(markdown: str) -> str:
    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    for line in markdown.splitlines():
        if len(line.strip()) > 10:
            return line.strip()[:200]
    return ""


def load_pdf(path: str | Path) -> ParsedDocument:
    from langchain_pymupdf4llm import PyMuPDF4LLMLoader

    docs = PyMuPDF4LLMLoader(str(path), mode="page").load()
    pages = [Page(number=int(d.metadata.get("page", i)) + 1, text=d.page_content)
             for i, d in enumerate(docs) if d.page_content.strip()]
    meta = docs[0].metadata if docs else {}
    first_pages = "\n".join(p.text for p in pages[:2])
    title = (meta.get("title") or "").strip() or _guess_title(first_pages)
    doi = meta.get("doi") or (m.group(1) if (m := _DOI.search(first_pages)) else None)
    return ParsedDocument(
        pages=pages,
        title=title,
        authors=_split_authors(meta.get("author")),
        date=_pdf_date(meta.get("creationdate") or meta.get("creationDate")),
        doi=doi,
    )


def resolve_pdf_url(url: str) -> str:
    """Prefer the PDF for known hosts: arXiv abs pages are thin landing pages."""
    if aid := arxiv_id(url):
        return f"https://arxiv.org/pdf/{aid}"
    return url


def fetch(url: str, client: httpx.Client | None = None) -> httpx.Response:
    own = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=60,
                                    headers={"User-Agent": USER_AGENT})
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return resp
    finally:
        if own:
            client.close()


def is_pdf_response(resp: httpx.Response) -> bool:
    ctype = resp.headers.get("content-type", "")
    return "pdf" in ctype or resp.content[:5] == b"%PDF-"


def parse_html(html: str, url: str) -> ParsedDocument:
    import trafilatura

    doc = trafilatura.bare_extraction(html, url=url, with_metadata=True,
                                      output_format="python", include_tables=True)
    text = trafilatura.extract(html, url=url, output_format="markdown",
                               include_tables=True) or ""
    if not text.strip():
        raise ValueError(f"No readable article text found at {url}")
    title = getattr(doc, "title", None) or _guess_title(text)
    author = getattr(doc, "author", None)
    date = getattr(doc, "date", None)
    return ParsedDocument(pages=[Page(number=None, text=text)], title=title or "",
                          authors=_split_authors(author), date=date)
