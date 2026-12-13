"""Import a ReadCube Papers library exported by papers-classifier.

papers-classifier (aesp77/papers-classifier) pulls the whole library through
the ReadCube cloud sync API into ``papers_extracted.jsonl``, classifies it
into topic buckets (``papers_classified.jsonl``) and keeps per-paper
summaries (``summaries/<readcube_id>.md``). This module turns that directory
into papersrag documents:

* arXiv items          -> full PDF from arXiv (best case: full text, pages).
* DOI / other items    -> the abstract as an "abstract-only" document, so the
  paper is still searchable and citable. Publisher landing pages are mostly
  navigation and paywalls; ``try_doi=True`` attempts the DOI anyway and keeps
  it only if it serves a PDF.
* ReadCube lists       -> tags;  classifier topics -> ``topic:<bucket>`` tags.
* unread flag          -> read status;  existing summaries -> summary cache.

Idempotent: items are keyed by their ReadCube id (``external_id``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from papersrag.ingestion import ids, loaders
from papersrag.ingestion.library import Library


@dataclass
class ReadCubeReport:
    full_text: list[str] = field(default_factory=list)
    abstract_only: list[str] = field(default_factory=list)
    existing: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    summaries: int = 0

    @property
    def added(self) -> list[str]:
        return self.full_text + self.abstract_only


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_summary(path: Path) -> str | None:
    """Body of a summaries/*.md file without YAML front matter or HTML comments.
    Returns None for unfilled skeletons."""
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if text.startswith("---"):
        parts = text.split("---", 2)
        text = parts[2] if len(parts) == 3 else text
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()
    body = re.sub(r"^#.*$", "", text, flags=re.MULTILINE).strip()
    return text if len(body) > 80 else None


def _topics(classified: dict | None, unclassified: str = "unclassified") -> list[str]:
    if not classified:
        return []
    return [f"topic:{t}" for t in classified.get("topics") or [] if t != unclassified]


def _overrides(r: dict) -> dict:
    year = r.get("year")
    return {"title": r.get("title"), "authors": r.get("authors") or None,
            "date": str(year) if year else None, "doi": r.get("doi"),
            "external_id": r.get("id"), "read": r.get("unread") is False or None}


def import_readcube(library: Library, export_dir: str | Path, *, try_doi: bool = False,
                    limit: int | None = None,
                    progress: Callable[[str], None] | None = None) -> ReadCubeReport:
    d = Path(export_dir)
    records = read_jsonl(d / "papers_extracted.jsonl")
    if not records:
        raise FileNotFoundError(f"No papers_extracted.jsonl in {d}")
    classified = {r["id"]: r for r in read_jsonl(d / "papers_classified.jsonl")}
    rep = ReadCubeReport()
    cat = library.catalog
    for r in records[:limit]:
        rid, title = r.get("id"), r.get("title") or "(untitled)"
        if r.get("deleted") or not rid:
            rep.skipped.append(f"{title} ({'deleted in ReadCube' if rid else 'no id'})")
            continue
        tags = [t.lower() for t in r.get("tags") or []] + _topics(classified.get(rid))
        tags.append("readcube")
        urls = r.get("urls") or {}
        # Same paper twice in ReadCube (two ids, one arXiv id or DOI): match it
        # without refetching, and keep the first ReadCube id.
        aid = ids.arxiv_id(urls.get("arxiv") or "")
        existing = (cat.find_by_external(rid) or (aid and cat.find_by_arxiv(aid))
                    or (r.get("doi") and cat.find_by_doi(r["doi"])))
        if existing:
            cat.add_tags(existing.doc_id, tags)
            rep.existing.append(existing.doc_id)
            continue
        ov = _overrides(r)
        try:
            rec = None
            if urls.get("arxiv"):
                try:
                    rec, created = library.add_url(urls["arxiv"], tags=tags, overrides=ov)
                    if not created:
                        rep.existing.append(rec.doc_id)
                        continue
                except Exception as exc:  # arXiv down/withdrawn: fall back to abstract
                    if progress:
                        progress(f"arXiv failed for {title}: {exc}; using abstract")
            if rec is None and try_doi and urls.get("doi"):
                resp = loaders.fetch(urls["doi"], library.http)
                if loaders.is_pdf_response(resp):
                    rec, _ = library.add_pdf_bytes(resp.content, urls["doi"], tags=tags,
                                                   overrides=ov)
            if rec is not None:
                if not cat.get(rec.doc_id).external_id:
                    cat.upsert(cat.get(rec.doc_id).model_copy(update={"external_id": rid}))
                rep.full_text.append(rec.doc_id)
            elif r.get("abstract"):
                text = f"# {title}\n\n## Abstract\n\n{r['abstract']}"
                source = r.get("best_url") or f"readcube:{rid}"
                rec, _ = library.add_text(f"readcube:{rid}", text, source=source, title=title,
                                          tags=tags + ["abstract-only"], overrides=ov)
                rep.abstract_only.append(rec.doc_id)
            else:
                rep.skipped.append(f"{title} (no arXiv PDF, no abstract)")
                continue
            if summary := load_summary(d / "summaries" / f"{rid}.md"):
                cat.set_summary(rec.doc_id, summary)
                rep.summaries += 1
            if progress:
                progress(f"{'full' if rec.doc_id in rep.full_text else 'abstract'}  {title}")
        except Exception as exc:
            rep.errors.append(f"{title}: {exc}")
    return rep


def load_taxonomy(export_dir: str | Path) -> list[dict]:
    """Bucket ids, labels and descriptions, for the UI and docs."""
    p = Path(export_dir) / "taxonomy.yaml"
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return data.get("buckets", data if isinstance(data, list) else [])
