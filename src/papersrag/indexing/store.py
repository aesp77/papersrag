"""Qdrant vector store setup.

Embedded mode (``QdrantClient(path=...)``) is a local file database: no
server, nothing leaves the machine. It holds a file lock, so only one process
can open it. When scheduled jobs and an interactive session need it at the
same time, run the Qdrant Docker image and set ``PAPERSRAG_QDRANT_URL``.

The collection has two named vectors: ``dense`` (semantic) and ``sparse``
(BM25). ``RetrievalMode.HYBRID`` queries both and fuses the rankings with
Reciprocal Rank Fusion inside Qdrant.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

from papersrag.config import IndexConfig

DENSE, SPARSE = "dense", "sparse"


def make_client(path: str | None = None, url: str = "") -> QdrantClient:
    if url:
        return QdrantClient(url=url)
    return QdrantClient(path=path) if path else QdrantClient(":memory:")


def ensure_collection(client: QdrantClient, cfg: IndexConfig, dim: int) -> None:
    name = cfg.collection_name
    if client.collection_exists(name):
        return
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config=(
            {SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)}
            if cfg.hybrid else None
        ),
    )
    # Payload index makes doc_id filters fast on the server; embedded mode ignores it.
    client.create_payload_index(name, "metadata.doc_id", models.PayloadSchemaType.KEYWORD)


def open_store(client: QdrantClient, cfg: IndexConfig, embeddings: Embeddings,
               sparse=None) -> QdrantVectorStore:
    dim = len(embeddings.embed_query("dimension probe"))
    ensure_collection(client, cfg, dim)
    hybrid = cfg.hybrid and sparse is not None
    return QdrantVectorStore(
        client=client,
        collection_name=cfg.collection_name,
        embedding=embeddings,
        vector_name=DENSE,
        sparse_embedding=sparse if hybrid else None,
        sparse_vector_name=SPARSE,
        retrieval_mode=RetrievalMode.HYBRID if hybrid else RetrievalMode.DENSE,
    )


def lookup_keys(client: QdrantClient, collection: str, keys: list[str]):
    """Fetch chunks by citation key straight from the store. Used where the
    passages a model saw are not all visible to us (Deep Agents subagents)."""
    from langchain_core.documents import Document

    if not keys:
        return []
    points, _ = client.scroll(collection, limit=len(keys) * 2, with_payload=True,
                              scroll_filter=models.Filter(must=[models.FieldCondition(
                                  key="metadata.key", match=models.MatchAny(any=keys))]))
    return [Document(page_content=p.payload["page_content"], metadata=p.payload["metadata"])
            for p in points]


def doc_filter(doc_ids: list[str]) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(
        key="metadata.doc_id", match=models.MatchAny(any=doc_ids))])
