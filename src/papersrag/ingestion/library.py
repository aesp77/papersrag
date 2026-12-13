"""Ingestion facade: ``add_pdf`` and ``add_url``.

Both are idempotent. Adding the same item twice returns the existing record
(merging any new tags) instead of creating a duplicate. Parsed text is cached
in ``data/parsed/{doc_id}.json`` so re-indexing under a new chunk/embedding
config never re-parses PDFs.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import httpx

from papersrag.ingestion import loaders
from papersrag.ingestion.catalog import Catalog
from papersrag.ingestion.ids import arxiv_id, canonical_url, content_hash, pdf_doc_id, url_doc_id
from papersrag.ingestion.models import DocumentRecord, Page, ParsedDocument


class Library:
    def __init__(self, catalog: Catalog, raw_dir: Path, parsed_dir: Path,
                 http: httpx.Client | None = None):
        self.catalog = catalog
        self.raw_dir = Path(raw_dir)
        self.parsed_dir = Path(parsed_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        self.http = http

    # ---- parsed cache -----------------------------------------------------
    def _save_parsed(self, doc_id: str, parsed: ParsedDocument) -> None:
        path = self.parsed_dir / f"{doc_id}.json"
        path.write_text(json.dumps([asdict(p) for p in parsed.pages], ensure_ascii=False))

    def pages(self, doc_id: str) -> list[Page]:
        path = self.parsed_dir / f"{doc_id}.json"
        return [Page(**p) for p in json.loads(path.read_text())]

    # ---- add --------------------------------------------------------------
    def _merge_existing(self, existing: DocumentRecord, tags: list[str]) -> DocumentRecord:
        if tags:
            self.catalog.add_tags(existing.doc_id, tags)
        return self.catalog.get(existing.doc_id)  # type: ignore[return-value]

    def add_pdf_bytes(self, data: bytes, source: str, *, tags: list[str] | None = None,
                      overrides: dict | None = None) -> tuple[DocumentRecord, bool]:
        tags = [t.lower() for t in (tags or [])]
        doc_id = pdf_doc_id(data)
        if existing := self.catalog.get(doc_id):
            return self._merge_existing(existing, tags), False
        raw = self.raw_dir / f"{doc_id}.pdf"
        raw.write_bytes(data)
        try:
            parsed = loaders.load_pdf(raw)
            if not parsed.pages:
                raise ValueError(f"No text extracted from {source} (scanned PDF? try OCR first)")
        except Exception:
            raw.unlink(missing_ok=True)  # leave no orphan files behind
            raise
        rec = DocumentRecord(
            doc_id=doc_id, source_type="pdf", source=source, title=parsed.title,
            authors=parsed.authors, date=parsed.date, doi=parsed.doi,
            arxiv_id=arxiv_id(source), tags=tags, content_hash=content_hash(parsed.text),
        )
        if overrides:
            rec = rec.model_copy(update={k: v for k, v in overrides.items() if v})
        self._save_parsed(doc_id, parsed)
        self.catalog.upsert(rec)
        return rec, True

    def add_pdf(self, path: str | Path, *, tags: list[str] | None = None,
                overrides: dict | None = None) -> tuple[DocumentRecord, bool]:
        path = Path(path).expanduser().resolve()
        return self.add_pdf_bytes(path.read_bytes(), str(path), tags=tags, overrides=overrides)

    def add_url(self, url: str, *, tags: list[str] | None = None,
                overrides: dict | None = None) -> tuple[DocumentRecord, bool]:
        tags = [t.lower() for t in (tags or [])]
        aid = arxiv_id(url)
        if aid and (existing := self.catalog.find_by_arxiv(aid)):
            return self._merge_existing(existing, tags), False
        doc_id = url_doc_id(url)
        if existing := self.catalog.get(doc_id):
            return self._merge_existing(existing, tags), False

        resp = loaders.fetch(loaders.resolve_pdf_url(url), self.http)
        if loaders.is_pdf_response(resp):
            # The id stays URL-based (the URL is what you add again later), but
            # we still keep the PDF bytes and parse them as a paper.
            raw = self.raw_dir / f"{doc_id}.pdf"
            raw.write_bytes(resp.content)
            try:
                parsed = loaders.load_pdf(raw)
            except Exception:
                raw.unlink(missing_ok=True)
                raise
        else:
            parsed = loaders.parse_html(resp.text, url)
        if not parsed.pages:
            (self.raw_dir / f"{doc_id}.pdf").unlink(missing_ok=True)
            raise ValueError(f"No text extracted from {url} (scanned PDF? try OCR first)")
        rec = DocumentRecord(
            doc_id=doc_id, source_type="url", source=canonical_url(url), title=parsed.title,
            authors=parsed.authors, date=parsed.date, doi=parsed.doi, arxiv_id=aid,
            tags=tags, content_hash=content_hash(parsed.text),
        )
        if overrides:
            rec = rec.model_copy(update={k: v for k, v in overrides.items() if v})
        self._save_parsed(doc_id, parsed)
        self.catalog.upsert(rec)
        return rec, True

    def add_text(self, key: str, text: str, *, source: str, title: str,
                 tags: list[str] | None = None, overrides: dict | None = None
                 ) -> tuple[DocumentRecord, bool]:
        """Add a document from plain text (e.g. an abstract when the full paper
        is paywalled). ``key`` is a stable external key used for the id."""
        from papersrag.ingestion.ids import sha16

        tags = [t.lower() for t in (tags or [])]
        doc_id = sha16(f"text:{key}".encode())
        if existing := self.catalog.get(doc_id):
            return self._merge_existing(existing, tags), False
        if not text.strip():
            raise ValueError(f"No text for {title or key}")
        parsed = ParsedDocument(pages=[Page(number=None, text=text)], title=title)
        rec = DocumentRecord(doc_id=doc_id, source_type="url", source=source, title=title,
                             tags=tags, content_hash=content_hash(text))
        if overrides:
            rec = rec.model_copy(update={k: v for k, v in overrides.items() if v is not None})
        self._save_parsed(doc_id, parsed)
        self.catalog.upsert(rec)
        return rec, True

    def add(self, path_or_url: str, **kw) -> tuple[DocumentRecord, bool]:
        """One entry point for the CLI: URL if it looks like one, else a file."""
        if path_or_url.startswith(("http://", "https://")):
            return self.add_url(path_or_url, **kw)
        return self.add_pdf(path_or_url, **kw)

    def remove(self, doc_id: str) -> None:
        self.catalog.delete(doc_id)
        for p in (self.raw_dir / f"{doc_id}.pdf", self.parsed_dir / f"{doc_id}.json"):
            p.unlink(missing_ok=True)

    def copy_pdf_to(self, doc_id: str, dest: Path) -> Path | None:
        src = self.raw_dir / f"{doc_id}.pdf"
        if not src.exists():
            return None
        dest.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy2(src, dest / src.name))
