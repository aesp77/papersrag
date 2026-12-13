"""Index catalog documents into the vector store.

Re-indexing a document = delete its points, then add the new chunks. Chunk
ids are deterministic (uuid5 of doc_id + collection + index), and the catalog
records the content hash each doc was indexed with, so ``index_pending`` only
touches new or changed documents.

LangChain's ``index()`` + ``SQLRecordManager`` (now in langchain-classic) does
similar bookkeeping per chunk. We already have a catalog keyed by document, so
a document-level delete-and-replace is simpler and has no extra database.
"""

from __future__ import annotations

from collections.abc import Callable

from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from papersrag.config import IndexConfig
from papersrag.indexing.chunking import chunk_document
from papersrag.indexing.store import doc_filter
from papersrag.ingestion.library import Library


class Indexer:
    def __init__(self, library: Library, store: QdrantVectorStore, cfg: IndexConfig,
                 batch_size: int = 64):
        self.library = library
        self.store = store
        self.cfg = cfg
        self.batch_size = batch_size

    @property
    def collection(self) -> str:
        return self.cfg.collection_name

    def delete_document(self, doc_id: str) -> None:
        self.store.client.delete(self.collection,
                                 points_selector=models.FilterSelector(filter=doc_filter([doc_id])))

    def index_document(self, doc_id: str) -> int:
        rec = self.library.catalog.get(doc_id)
        if rec is None:
            raise KeyError(doc_id)
        chunks = chunk_document(rec, self.library.pages(doc_id), self.cfg.chunk, self.collection)
        # Unmark first: if embedding fails halfway (Ollama down), the doc shows
        # up in needs_indexing() again instead of looking indexed with 0 chunks.
        self.library.catalog.unmark_indexed(doc_id, self.collection)
        self.delete_document(doc_id)
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i: i + self.batch_size]
            self.store.add_documents(batch, ids=[c.id for c in batch])
        self.library.catalog.mark_indexed(doc_id, self.collection, len(chunks), rec.content_hash)
        return len(chunks)

    def index_pending(self, progress: Callable[[str, int], None] | None = None) -> dict[str, int]:
        done: dict[str, int] = {}
        for doc_id in self.library.catalog.needs_indexing(self.collection):
            done[doc_id] = n = self.index_document(doc_id)
            if progress:
                progress(doc_id, n)
        return done

    def count(self) -> int:
        return self.store.client.count(self.collection).count
