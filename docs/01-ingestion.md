# Stage 1: ingestion

**Goal:** one command turns a PDF or URL into a catalog record plus cached
parsed text.

- `ids.py`: PDF id = sha256(bytes)[:16]; URL id = sha256(canonical URL).
  Canonicalisation drops `utm_*`, fragments, `www.`, trailing slashes. arXiv
  abs/pdf links resolve to the same paper via `arxiv_id`.
- `loaders.py`: `PyMuPDF4LLMLoader(mode="page", use_layout=True)` gives
  Markdown per page (headings, tables, two-column order). Web pages go
  through trafilatura (boilerplate removal + metadata). PDFs behind URLs are
  detected by content type or `%PDF-` magic bytes.
- `catalog.py`: SQLite, four tables: `documents`, `tags`, `indexed`
  (doc × collection × content hash), `meta` (scheduler state).
- `library.py`: `add_pdf`, `add_url`, `add` (auto-detect). Idempotent.
  Failure leaves no orphan files and no half record.
- `papers_import.py`: ReadCube Papers → BibTeX + PDFs. Tolerant BibTeX
  parser, matching by `file` field, DOI in filename, then fuzzy title.

**LangChain concept:** a *document loader* returns `Document(page_content,
metadata)`. We use the loader, then convert to our own `ParsedDocument`
because the catalog, not LangChain metadata, is our source of truth.

**Try next:** OCR for scanned PDFs (`pip install rapidocr` is picked up by
pymupdf4llm), or Docling for heavy-maths papers (see stage 5).
