"""Split parsed pages into chunks with provenance metadata.

We split page by page, so every chunk has an exact page number to cite. The
cost: a paragraph that runs across a page break becomes two chunks. For
citations that is the right trade; overlap softens the boundary.

Vector-store metadata holds only *immutable* fields (ids, title, page). Tags
and read status stay in the catalog (see ingestion/catalog.py).
"""

from __future__ import annotations

import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from papersrag.config import ChunkConfig
from papersrag.ingestion.models import DocumentRecord, Page

_NS = uuid.UUID("6f1c3c1e-6a59-4d8e-9b55-0b6c1e4c2a11")

# Markdown-aware separators: prefer breaking at headings, then paragraphs.
_SEPARATORS = ["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""]


def chunk_id(doc_id: str, collection: str, index: int) -> str:
    """Deterministic point id: re-indexing overwrites instead of duplicating."""
    return str(uuid.uuid5(_NS, f"{doc_id}:{collection}:{index}"))


def citation_key(cid: str) -> str:
    """Short key the LLM cites, e.g. [3f2a9c1b]. Short = fewer copy errors."""
    return cid.replace("-", "")[:8]


def chunk_document(rec: DocumentRecord, pages: list[Page], cfg: ChunkConfig,
                   collection: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap,
        separators=_SEPARATORS, keep_separator="start", strip_whitespace=True,
    )
    out: list[Document] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            if len(piece.strip()) < 30:  # page numbers, stray headers
                continue
            i = len(out)
            cid = chunk_id(rec.doc_id, collection, i)
            text = f"Title: {rec.title}\n\n{piece}" if cfg.prepend_title and rec.title else piece
            out.append(Document(
                page_content=text,
                id=cid,
                metadata={
                    "doc_id": rec.doc_id,
                    "chunk_id": cid,
                    "key": citation_key(cid),
                    "chunk_index": i,
                    "page": page.number,
                    "title": rec.title,
                    "authors": rec.authors,
                    "year": rec.year,
                    "source": rec.source,
                    "source_type": rec.source_type,
                },
            ))
    return out
