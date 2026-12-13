"""Library tools for agents.

``search_library`` uses ``response_format="content_and_artifact"``: the model
sees formatted passage text (content) while the raw ``Document`` objects ride
along as the ToolMessage ``artifact``. After the run we collect artifacts to
resolve citation keys, without asking the model to echo metadata back.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, tool

from papersrag.generation.citations import format_passages
from papersrag.ingestion.catalog import Catalog, DocFilter
from papersrag.retrieval.retriever import LibraryRetriever


def _filter(tags, unread_only, author, year_from, year_to) -> DocFilter | None:
    f = DocFilter(tags=tags or None, read=False if unread_only else None, author=author or None,
                  year_from=year_from, year_to=year_to)
    return None if f.is_empty() else f


def make_library_tools(retriever: LibraryRetriever, catalog: Catalog) -> list[BaseTool]:
    @tool(response_format="content_and_artifact")
    def search_library(query: str, tags: list[str] | None = None, unread_only: bool = False,
                       author: str | None = None, year_from: int | None = None,
                       year_to: int | None = None, k: int = 6) -> tuple[str, list[Document]]:
        """Search passages in the user's library of papers and articles.

        Args:
            query: what to look for, phrased as a search query.
            tags: only documents with any of these tags.
            unread_only: only documents the user has not read yet.
            author: only documents with an author matching this (substring).
            year_from: only documents published in or after this year.
            year_to: only documents published in or before this year.
            k: number of passages to return (1-12).
        """
        k = max(1, min(int(k), 12))
        docs = retriever.search(query, k=k,
                                filter=_filter(tags, unread_only, author, year_from, year_to))
        if not docs:
            return "No passages found. Try a different query or fewer filters.", []
        return format_passages(docs), docs

    @tool
    def list_library(tags: list[str] | None = None, unread_only: bool = False,
                     author: str | None = None, year_from: int | None = None,
                     year_to: int | None = None, limit: int = 20) -> str:
        """List documents in the library (metadata only, no content), newest first.

        Use for questions about the library itself: what is unread, what is tagged X,
        what do I have by author Y.
        """
        recs = catalog.list(_filter(tags, unread_only, author, year_from, year_to),
                            limit=max(1, min(int(limit), 100)))
        if not recs:
            return "No matching documents."
        return "\n".join(
            f"- {r.doc_id[:10]} | {r.title} | {', '.join(r.authors[:3])} | {r.year or 'n.d.'}"
            f" | {'read' if r.read else 'unread'} | tags: {', '.join(r.tags) or '-'}"
            for r in recs)

    @tool
    def get_document(doc_id: str) -> str:
        """Get metadata and the stored summary for one document by id (or id prefix)."""
        rec = catalog.get(doc_id) or catalog.find_by_prefix(doc_id)
        if rec is None:
            return f"No document with id {doc_id}."
        return (f"Title: {rec.title}\nAuthors: {', '.join(rec.authors)}\nDate: {rec.date}\n"
                f"Source: {rec.source}\nRead: {rec.read}\nTags: {', '.join(rec.tags)}\n"
                f"Summary: {rec.summary or '(none yet)'}")

    return [search_library, list_library, get_document]
