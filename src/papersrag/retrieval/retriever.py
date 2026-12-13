"""Library retrieval: metadata filter -> vector/hybrid search -> rerank.

``LibraryRetriever`` is a LangChain ``BaseRetriever``, so it plugs into any
LCEL chain, gets traced in LangSmith as a retriever run, and can be wrapped as
a tool. Its ``search`` method takes a per-call ``DocFilter``; the standard
``invoke(query)`` path uses ``default_filter``.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from papersrag.indexing.store import doc_filter
from papersrag.ingestion.catalog import Catalog, DocFilter
from papersrag.retrieval.rerank import Reranker


class LibraryRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: Any  # QdrantVectorStore
    catalog: Catalog
    reranker: Any = None  # Reranker protocol
    k: int = 6
    fetch_k: int = 30
    default_filter: DocFilter | None = None

    def search(self, query: str, k: int | None = None,
               filter: DocFilter | None = None) -> list[Document]:
        k = k or self.k
        if not query.strip():
            return []
        qfilter = None
        if filter is not None and not filter.is_empty():
            ids = self.catalog.matching_doc_ids(filter)
            if not ids:
                return []
            qfilter = doc_filter(ids)
        n = max(self.fetch_k, k) if self.reranker else k
        hits = self.store.similarity_search_with_score(query, k=n, filter=qfilter)
        docs = [Document(page_content=d.page_content, id=d.metadata.get("chunk_id"),
                         metadata={**d.metadata, "score": float(s)}) for d, s in hits]
        if self.reranker:
            docs = self.reranker.rerank(query, docs, top_n=k)
        return docs[:k]

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.search(query, filter=self.default_filter)
