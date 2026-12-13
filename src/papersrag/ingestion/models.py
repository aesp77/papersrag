"""Plain data types shared by ingestion, indexing and the agent layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

SourceType = Literal["pdf", "url"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRecord(BaseModel):
    """One row of the catalog. The catalog, not the vector store, is the source
    of truth for metadata. Mutable fields (read, tags) live only here, so
    marking a paper read never requires re-embedding."""

    doc_id: str
    source_type: SourceType
    source: str  # original path or canonical URL
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    date: str | None = None  # ISO date or year
    doi: str | None = None
    arxiv_id: str | None = None
    external_id: str | None = None  # e.g. ReadCube item id
    tags: list[str] = Field(default_factory=list)
    read: bool = False
    added_at: str = Field(default_factory=utcnow)
    read_at: str | None = None
    content_hash: str = ""
    summary: str | None = None

    @property
    def year(self) -> int | None:
        if self.date and self.date[:4].isdigit():
            return int(self.date[:4])
        return None

    def citation_label(self) -> str:
        first = self.authors[0].split()[-1] if self.authors else "Unknown"
        etal = " et al." if len(self.authors) > 1 else ""
        return f"{first}{etal} ({self.year or 'n.d.'})"


@dataclass
class Page:
    number: int | None  # 1-based page number for PDFs, None for web articles
    text: str


@dataclass
class ParsedDocument:
    """Output of a loader, before it becomes a catalog record."""

    pages: list[Page]
    title: str = ""
    authors: list[str] = field(default_factory=list)
    date: str | None = None
    doi: str | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)
