"""Scan arXiv for new papers relevant to the library.

1. fetch   recent submissions in your categories from the arXiv API
           (Atom feed, no key needed; arXiv asks for <= 1 request / 3 s).
2. score   embed title + abstract with the *same* embedding model as the
           index, compare with the document vectors of your library:
           relevance = mean of the top-3 cosine similarities. Papers close to
           several things you keep rank above papers close to one outlier.
3. act     print the ranking; optionally add the top ones to the library
           (tagged ``arxiv-scan``, unread) and write a BibTeX file to import
           into ReadCube Papers (File > Import, or drag the .bib in).

Already-present papers are skipped, and every scanned id is remembered so the
next scan only shows new ones.
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx
from langchain_core.embeddings import Embeddings

from papersrag.ingestion.catalog import Catalog
from papersrag.personal.docvectors import cosine

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
SEEN_KEY = "arxiv:seen"


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    abstract: str
    authors: list[str]
    published: str
    category: str
    doi: str | None = None
    score: float = 0.0
    nearest: list[str] = field(default_factory=list)  # titles of closest library docs

    @property
    def abs_url(self) -> str:
        return f"https://arxiv.org/abs/{self.arxiv_id}"


def _clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def parse_feed(xml: str) -> list[ArxivPaper]:
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("a:entry", NS):
        raw_id = _clean(e.findtext("a:id", namespaces=NS))
        m = re.search(r"arxiv\.org/abs/(.+?)(v\d+)?$", raw_id)
        if not m:
            continue
        cat = e.find("arxiv:primary_category", NS)
        out.append(ArxivPaper(
            arxiv_id=m.group(1),
            title=_clean(e.findtext("a:title", namespaces=NS)),
            abstract=_clean(e.findtext("a:summary", namespaces=NS)),
            authors=[_clean(a.findtext("a:name", namespaces=NS))
                     for a in e.findall("a:author", NS)],
            published=_clean(e.findtext("a:published", namespaces=NS))[:10],
            category=cat.get("term") if cat is not None else "",
            doi=_clean(e.findtext("arxiv:doi", namespaces=NS)) or None,
        ))
    return out


def fetch_recent(categories: list[str], max_results: int = 200, query: str = "",
                 http: httpx.Client | None = None, page_size: int = 100,
                 pause: float = 3.0) -> list[ArxivPaper]:
    cats = " OR ".join(f"cat:{c}" for c in categories)
    search = f"({cats}) AND ({query})" if query else cats
    own = http is None
    http = http or httpx.Client(timeout=60, headers={"User-Agent": "papersrag/0.1"})
    papers: list[ArxivPaper] = []
    try:
        for start in range(0, max_results, page_size):
            resp = http.get(API, params={"search_query": search, "start": start,
                                         "max_results": min(page_size, max_results - start),
                                         "sortBy": "submittedDate", "sortOrder": "descending"})
            resp.raise_for_status()
            batch = parse_feed(resp.text)
            papers += batch
            if len(batch) < page_size:
                break
            time.sleep(pause)
    finally:
        if own:
            http.close()
    return papers


def score_papers(papers: list[ArxivPaper], embeddings: Embeddings,
                 doc_vectors: dict[str, list[float]], catalog: Catalog,
                 top: int = 3) -> list[ArxivPaper]:
    if not papers or not doc_vectors:
        return papers
    vecs = embeddings.embed_documents([f"Title: {p.title}\n\n{p.abstract}" for p in papers])
    for p, v in zip(papers, vecs):
        sims = sorted(((cosine(v, dv), d) for d, dv in doc_vectors.items()), reverse=True)[:top]
        p.score = sum(s for s, _ in sims) / len(sims)
        p.nearest = [r.title for _, d in sims if (r := catalog.get(d))]
    return sorted(papers, key=lambda p: p.score, reverse=True)


def filter_new(papers: list[ArxivPaper], catalog: Catalog) -> list[ArxivPaper]:
    seen = set(json.loads(catalog.get_meta(SEEN_KEY) or "[]"))
    return [p for p in papers if p.arxiv_id not in seen and not catalog.find_by_arxiv(p.arxiv_id)]


def remember(papers: list[ArxivPaper], catalog: Catalog, cap: int = 20000) -> None:
    seen = json.loads(catalog.get_meta(SEEN_KEY) or "[]")
    seen = list(dict.fromkeys(seen + [p.arxiv_id for p in papers]))[-cap:]
    catalog.set_meta(SEEN_KEY, json.dumps(seen))


def overrides(p: ArxivPaper) -> dict:
    """Catalog metadata from the arXiv API: cleaner than what the PDF carries
    (arXiv PDFs often lack title/author metadata; their date is compile time)."""
    return {"title": p.title, "authors": p.authors, "date": p.published, "doi": p.doi}


def _bib_escape(s: str) -> str:
    return s.replace("{", "").replace("}", "").replace("\\", "")


def to_bibtex(papers: list[ArxivPaper]) -> str:
    entries = []
    for p in papers:
        fields = {
            "title": p.title, "author": " and ".join(p.authors), "year": p.published[:4],
            "eprint": p.arxiv_id, "archivePrefix": "arXiv", "primaryClass": p.category,
            "url": p.abs_url, "abstract": p.abstract, "keywords": "arxiv-scan",
        }
        if p.doi:
            fields["doi"] = p.doi
        body = ",\n".join(f"  {k} = {{{_bib_escape(v)}}}" for k, v in fields.items() if v)
        entries.append(f"@article{{arxiv{p.arxiv_id.replace('/', '_').replace('.', '_')},\n{body}\n}}")
    return "\n\n".join(entries) + "\n"


def write_export(papers: list[ArxivPaper], exports_dir: Path) -> Path:
    exports_dir.mkdir(parents=True, exist_ok=True)
    path = exports_dir / f"arxiv-{date.today().isoformat()}.bib"
    path.write_text(to_bibtex(papers))
    return path
