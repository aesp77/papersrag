"""End-to-end smoke test against the REAL stack: Ollama embeddings + chat
model, fastembed BM25 and reranker downloads, embedded Qdrant on disk.

Skipped by default. On the DGX:  pytest -m integration
"""

import pytest

from conftest import CORPUS, make_pdf
from papersrag.app import App
from papersrag.config import Settings

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def real_app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("real")
    app = App(Settings(data_dir=tmp / "data"))
    for name, (title, author, date, pages) in CORPUS.items():
        app.add(str(make_pdf(tmp / name, title, pages, author=author, date=date)))
    return app


def test_real_retrieval(real_app):
    docs = real_app.retriever.search("How rough is volatility? Hurst parameter", k=3)
    assert docs[0].metadata["title"] == "Rough Volatility Models"


def test_real_cited_answer(real_app):
    ans = real_app.ask("What BLEU score does the big transformer achieve on WMT 2014 En-De?")
    print(ans.answer, ans.sources_markdown(), sep="\n")
    assert ans.grounded and "28.4" in ans.answer


def test_real_refusal(real_app):
    ans = real_app.ask("What is the capital of Australia?")
    assert not ans.found, ans.answer


def test_real_agent(real_app):
    from papersrag.agent.agent import ask_agent

    ans = ask_agent(real_app.agent(), "In my finance papers, what Hurst exponent is reported?")
    print(ans.answer)
    assert ans.grounded
