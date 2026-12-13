"""Cross-encoder reranking.

A bi-encoder (the embedding model) scores query and passage independently,
which is fast but coarse. A cross-encoder reads them together and is far more
precise, but too slow to run over the whole library. So: retrieve
``fetch_k`` candidates cheaply, rerank them, keep the top ``k``.

fastembed runs the cross-encoder via ONNX on CPU; ``BAAI/bge-reranker-base``
is a solid default. On the DGX a larger reranker (Qwen3-Reranker, bge-v2-m3)
can be swapped in behind the same ``Reranker`` protocol.
"""

from __future__ import annotations

from typing import Protocol

from langchain_core.documents import Document


class Reranker(Protocol):
    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        if not docs:
            return []
        scores = list(self._load().rerank(query, [d.page_content for d in docs]))
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)[:top_n]
        out = []
        for s, d in ranked:
            d = Document(page_content=d.page_content, id=d.id,
                         metadata={**d.metadata, "rerank_score": float(s)})
            out.append(d)
        return out
