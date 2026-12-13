from langchain_core.documents import Document

from papersrag.ingestion.catalog import DocFilter


def titles(docs):
    return [d.metadata["title"] for d in docs]


def test_hybrid_search_finds_the_right_paper(loaded_app):
    docs = loaded_app.retriever.search("Hurst exponent of log volatility", k=2)
    assert titles(docs)[0] == "Rough Volatility Models"
    assert docs[0].metadata["page"] == 1


def test_tag_and_read_filters_are_applied_via_catalog(loaded_app):
    r = loaded_app.retriever
    docs = r.search("attention transformer BLEU", k=5, filter=DocFilter(tags=["finance"]))
    assert set(titles(docs)) == {"Rough Volatility Models"}
    vol = loaded_app.catalog.list(DocFilter(tags=["finance"]))[0]
    loaded_app.catalog.set_read(vol.doc_id)
    assert r.search("volatility", filter=DocFilter(tags=["finance"], read=False)) == []


def test_empty_query_returns_nothing(loaded_app):
    assert loaded_app.retriever.search("   ") == []


def test_langchain_retriever_interface(loaded_app):
    docs = loaded_app.retriever.invoke("BLEU score translation")
    assert titles(docs)[0] == "Attention Is All You Need"


class ReverseReranker:
    def rerank(self, query, docs, top_n):
        return list(reversed(docs))[:top_n]


def test_reranker_is_applied_to_wider_candidate_pool(make_app, corpus_dir):
    app = make_app(reranker=ReverseReranker())
    for p in corpus_dir.glob("*.pdf"):
        app.add(str(p))
    plain = make_app().retriever  # unused, just constructs
    docs = app.retriever.search("Hurst exponent volatility", k=1)
    assert len(docs) == 1 and titles(docs)[0] != "Rough Volatility Models"
    del plain


def test_cross_encoder_wrapper_sorts_by_score(monkeypatch):
    from papersrag.retrieval.rerank import CrossEncoderReranker

    class M:
        def rerank(self, q, texts):
            return [len(t) for t in texts]
    r = CrossEncoderReranker("x")
    r._model = M()
    out = r.rerank("q", [Document("aa", metadata={}), Document("aaaa", metadata={})], 1)
    assert out[0].page_content == "aaaa" and out[0].metadata["rerank_score"] == 4
