from __future__ import annotations

import sys
from pathlib import Path

import pymupdf
import pytest
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).parent))

from fakes import BowEmbeddings, FakeSparse, ScriptedChat, cite_first_passage  # noqa: E402

from papersrag.app import App  # noqa: E402
from papersrag.config import EmbedConfig, IndexConfig, Settings  # noqa: E402


def make_pdf(path: Path, title: str, pages: list[str], author: str = "Ada Lovelace",
             date: str = "D:20230115") -> Path:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
    doc.set_metadata({"title": title, "author": author, "creationDate": date})
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


CORPUS = {
    "volatility.pdf": ("Rough Volatility Models", "Jim Gatheral; Thibault Jaisson", "D:20180301", [
        "Rough volatility. We show that log-volatility behaves essentially as a fractional "
        "Brownian motion with Hurst exponent H of order 0.1 at any reasonable time scale.",
        "The rough fractional stochastic volatility model fits the term structure of the "
        "volatility skew of SPX options remarkably well with very few parameters.",
    ]),
    "transformer.pdf": ("Attention Is All You Need", "Ashish Vaswani; Noam Shazeer", "D:20170612", [
        "We propose the Transformer, a model architecture based solely on attention mechanisms, "
        "dispensing with recurrence and convolutions entirely.",
        "On the WMT 2014 English-to-German translation task the big transformer model achieves "
        "a BLEU score of 28.4, improving over the existing best results.",
    ]),
    "rag.pdf": ("Retrieval-Augmented Generation for Knowledge-Intensive NLP", "Patrick Lewis",
                "D:20200522", [
        "Retrieval augmented generation combines a parametric seq2seq generator with a "
        "non-parametric dense vector index of Wikipedia accessed by a neural retriever.",
    ]),
}


@pytest.fixture
def corpus_dir(tmp_path) -> Path:
    d = tmp_path / "pdfs"
    for name, (title, author, date, pages) in CORPUS.items():
        make_pdf(d / name, title, pages, author=author, date=date)
    return d


@pytest.fixture
def index_config() -> IndexConfig:
    return IndexConfig(version="test", embed=EmbedConfig(model="bow", sparse_model="fake-bm25"))


@pytest.fixture
def make_app(tmp_path, index_config):
    def _make(respond=cite_first_passage, reranker=False, **kw) -> App:
        settings = Settings(data_dir=tmp_path / "data", _env_file=None)
        kw.setdefault("embeddings", BowEmbeddings())
        return App(settings, index_config=index_config, sparse=FakeSparse(),
                   llm=ScriptedChat(respond=respond, calls=[]), reranker=reranker,
                   qdrant_client=QdrantClient(":memory:"), **kw)
    return _make


@pytest.fixture
def app(make_app) -> App:
    return make_app()


@pytest.fixture
def loaded_app(app, corpus_dir) -> App:
    for p in sorted(corpus_dir.glob("*.pdf")):
        app.add(str(p), tags=["finance"] if "volatility" in p.name else ["ml"])
    return app
