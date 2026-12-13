import itertools

from langchain_core.messages import AIMessage

from papersrag.ingestion.catalog import DocFilter
from papersrag.personal import themes as th
from papersrag.personal.digest import LAST_KEY, build_digest, write_digest
from papersrag.personal.docvectors import document_vectors
from papersrag.personal.recommend import read_next, related
from conftest import make_pdf


def vecs(app):
    return document_vectors(app.qdrant, app.index_config.collection_name)


def test_document_vectors_cover_every_indexed_doc(loaded_app):
    v = vecs(loaded_app)
    assert set(v) == {r.doc_id for r in loaded_app.catalog.list()}
    assert abs(sum(x * x for x in next(iter(v.values()))) - 1) < 1e-6


def test_related_prefers_topical_neighbour(loaded_app, tmp_path):
    p = make_pdf(tmp_path / "v2.pdf", "Pricing Under Rough Volatility",
                 ["Rough volatility fractional Brownian motion Hurst exponent volatility skew "
                  "SPX options term structure."])
    rec, _, _ = loaded_app.add(str(p))
    out = related(rec.doc_id, vecs(loaded_app), loaded_app.catalog, n=1)
    assert out[0].record.title == "Rough Volatility Models"


def test_read_next_follows_recent_reading(loaded_app, tmp_path):
    p = make_pdf(tmp_path / "v2.pdf", "Pricing Under Rough Volatility",
                 ["Rough volatility fractional Brownian motion Hurst exponent volatility skew."])
    loaded_app.add(str(p))
    vol = loaded_app.catalog.list(DocFilter(tags=["finance"]))[0]
    loaded_app.catalog.set_read(vol.doc_id)
    out = read_next(vecs(loaded_app), loaded_app.catalog, n=1)
    assert out[0].record.title == "Pricing Under Rough Volatility"
    assert "recent reading" in out[0].reason


def test_digest_summarises_new_docs_once(make_app, corpus_dir):
    app = make_app(respond=lambda m: AIMessage("- bullet summary"))
    for p in corpus_dir.glob("*.pdf"):
        app.add(str(p))
    text = build_digest(app)
    assert text.count("- bullet summary") == 3 and "## Read next" in text
    write_digest(app, text)
    assert app.catalog.get_meta(LAST_KEY)
    assert "Nothing new" in build_digest(app)
    assert all(r.summary for r in app.catalog.list())


def test_themes_cluster_and_answer(make_app, corpus_dir, tmp_path):
    names = itertools.count(1)
    app = make_app(respond=lambda m: AIMessage(
        f"NAME: Theme {next(names)}\nDESCRIPTION: things" if "NAME:" in m[-1].content
        else "Your library covers [T1]."))
    for p in corpus_dir.glob("*.pdf"):
        app.add(str(p))
    for i in range(2):
        app.add(str(make_pdf(tmp_path / f"v{i}.pdf", f"Rough Vol {i}",
                             [f"rough volatility Hurst exponent fractional Brownian {i}"])))
    v = vecs(app)
    comms = th.communities(th.build_graph(v, m=2, threshold=0.2))
    assert sorted(len(c) for c in comms)[-1] >= 2
    ts = th.build_themes(v, app.catalog, app.llm, min_size=1)
    th.save_themes(app.catalog, "c", ts)
    assert [t.id for t in th.load_themes(app.catalog, "c")] == [t.id for t in ts]
    assert th.answer_global("what themes?", ts, app.catalog, app.llm) == "Your library covers [T1]."
