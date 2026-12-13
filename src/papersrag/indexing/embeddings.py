"""Embedding models.

Qwen3-Embedding (and E5/GTE-style models) are *asymmetric*: queries need an
instruction prefix, documents do not. ``OllamaEmbeddings`` does not know that,
so ``InstructQueryEmbeddings`` wraps any ``Embeddings`` and prefixes queries
only. Forgetting this silently costs a few points of recall.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from papersrag.config import EmbedConfig


class InstructQueryEmbeddings(Embeddings):
    def __init__(self, base: Embeddings, instruction: str):
        self.base = base
        self.instruction = instruction

    def _q(self, text: str) -> str:
        return f"Instruct: {self.instruction}\nQuery: {text}" if self.instruction else text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.base.embed_query(self._q(text))


def make_embeddings(cfg: EmbedConfig, base_url: str) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    base = OllamaEmbeddings(model=cfg.model, base_url=base_url)
    return InstructQueryEmbeddings(base, cfg.query_instruction)


def make_sparse(cfg: EmbedConfig):
    """BM25 sparse vectors via fastembed (downloads a tiny model once)."""
    if not cfg.sparse_model:
        return None
    from langchain_qdrant import FastEmbedSparse

    return FastEmbedSparse(model_name=cfg.sparse_model)
