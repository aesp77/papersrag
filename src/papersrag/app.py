"""Composition root: builds every component from ``Settings``.

All wiring lives here, so modules stay independent and testable (tests build
the same objects with fake models). The CLI only talks to ``App``.
Components are created lazily: ``rag list`` never loads an embedding model.
"""

from __future__ import annotations

from functools import cached_property

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from papersrag.config import IndexConfig, Settings
from papersrag.ingestion.catalog import Catalog
from papersrag.ingestion.library import Library


class App:
    def __init__(self, settings: Settings | None = None, *, index_config: IndexConfig | None = None,
                 embeddings: Embeddings | None = None, sparse=None,
                 llm: BaseChatModel | None = None, judge_llm: BaseChatModel | None = None,
                 reranker=None, qdrant_client=None, http=None):
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        self._index_config = index_config
        self._embeddings = embeddings
        self._sparse = sparse
        self._llm = llm
        self._judge = judge_llm
        self._reranker = reranker
        self._client = qdrant_client
        self._http = http

    # ---- config & storage -------------------------------------------------
    @cached_property
    def index_config(self) -> IndexConfig:
        return self._index_config or self.settings.index_config()

    @cached_property
    def catalog(self) -> Catalog:
        return Catalog(self.settings.catalog_path)

    @cached_property
    def library(self) -> Library:
        return Library(self.catalog, self.settings.raw_dir, self.settings.parsed_dir,
                       http=self._http)

    @cached_property
    def qdrant(self):
        if self._client is not None:
            return self._client
        from papersrag.indexing.store import make_client

        try:
            return make_client(str(self.settings.qdrant_path), self.settings.qdrant_url)
        except RuntimeError as exc:
            if "already accessed" in str(exc):
                raise RuntimeError(
                    "The embedded vector store is open in another process (the Streamlit UI "
                    "or another `rag` command). Stop it, or run the Qdrant server "
                    "(`docker compose up -d qdrant`) and set "
                    "PAPERSRAG_QDRANT_URL=http://localhost:6333 so several processes can "
                    "share it.") from exc
            raise

    # ---- models -----------------------------------------------------------
    @cached_property
    def embeddings(self) -> Embeddings:
        if self._embeddings is not None:
            return self._embeddings
        from papersrag.indexing.embeddings import make_embeddings

        return make_embeddings(self.index_config.embed, self.settings.ollama_base_url)

    @cached_property
    def sparse(self):
        if self._sparse is not None:
            return self._sparse
        from papersrag.indexing.embeddings import make_sparse

        return make_sparse(self.index_config.embed)

    def _chat(self, name: str) -> BaseChatModel:
        from langchain.chat_models import init_chat_model

        kwargs = {"temperature": 0}
        if name.startswith("ollama:"):
            kwargs.update(base_url=self.settings.ollama_base_url, num_ctx=16384)
        return init_chat_model(name, **kwargs)

    @cached_property
    def llm(self) -> BaseChatModel:
        return self._llm or self._chat(self.settings.chat_model)

    @cached_property
    def judge_llm(self) -> BaseChatModel:
        if self._judge is not None:
            return self._judge
        if self.settings.judge_model:
            return self._chat(self.settings.judge_model)
        return self.llm

    @cached_property
    def reranker(self):
        if self._reranker is not None:
            return self._reranker or None
        if not self.settings.reranker_model:
            return None
        from papersrag.retrieval.rerank import CrossEncoderReranker

        return CrossEncoderReranker(self.settings.reranker_model)

    # ---- pipeline ---------------------------------------------------------
    @cached_property
    def store(self):
        from papersrag.indexing.store import open_store

        return open_store(self.qdrant, self.index_config, self.embeddings, self.sparse)

    @cached_property
    def indexer(self):
        from papersrag.indexing.indexer import Indexer

        return Indexer(self.library, self.store, self.index_config)

    @cached_property
    def retriever(self):
        from papersrag.retrieval.retriever import LibraryRetriever

        return LibraryRetriever(store=self.store, catalog=self.catalog, reranker=self.reranker,
                                k=self.settings.k, fetch_k=self.settings.fetch_k)

    @cached_property
    def rag(self):
        from papersrag.generation.rag import build_rag_graph

        return build_rag_graph(self.retriever, self.llm)

    @cached_property
    def tools(self):
        from papersrag.agent.tools import make_library_tools

        return make_library_tools(self.retriever, self.catalog)

    def agent(self, checkpointer=None):
        from papersrag.agent.agent import build_agent

        return build_agent(self.llm, self.tools, checkpointer=checkpointer)

    # ---- convenience ------------------------------------------------------
    def add(self, path_or_url: str, tags: list[str] | None = None, index: bool = True,
            overrides: dict | None = None):
        rec, created = self.library.add(path_or_url, tags=tags, overrides=overrides)
        n = None
        if index and (created or not self.catalog.is_indexed(rec.doc_id,
                                                             self.index_config.collection_name)):
            n = self.indexer.index_document(rec.doc_id)
        return rec, created, n

    def remove(self, doc_id: str) -> None:
        """Delete a document everywhere, from every collection, without loading
        any embedding model (so it works while Ollama is down)."""
        from papersrag.indexing.store import doc_filter
        from qdrant_client import models

        for c in self.qdrant.get_collections().collections:
            if c.name.startswith("papers_"):
                self.qdrant.delete(c.name, points_selector=models.FilterSelector(
                    filter=doc_filter([doc_id])))
        self.library.remove(doc_id)

    def ask(self, question: str, filter=None, k: int | None = None):
        from papersrag.generation.rag import answer_question

        return answer_question(self.rag, question, filter=filter, k=k)
