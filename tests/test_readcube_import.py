import json

import httpx

from conftest import make_pdf
from papersrag.ingestion.catalog import DocFilter
from papersrag.ingestion.readcube_import import import_readcube, load_summary

RECORDS = [
    {"id": "rc-1", "title": "Volatility is Rough", "authors": ["Jim Gatheral"], "year": 2018,
     "doi": None, "abstract": "log-volatility behaves like fBM with H about 0.1",
     "tags": ["RL"], "unread": False, "urls": {"arxiv": "https://arxiv.org/abs/1410.3394",
                                               "doi": None}, "best_url": "https://arxiv.org/abs/1410.3394"},
    {"id": "rc-2", "title": "Mixture of MLP experts for trend forecasting", "authors": ["R. E."],
     "year": 2011, "doi": "10.1016/j.ijforecast.2010.02.015",
     "abstract": "A mixture of experts ensemble of MLPs forecasts Tehran stock exchange trends.",
     "tags": [], "unread": True, "urls": {"arxiv": None,
                                          "doi": "https://doi.org/10.1016/j.ijforecast.2010.02.015"},
     "best_url": "https://doi.org/10.1016/j.ijforecast.2010.02.015"},
    {"id": "rc-3", "title": "Nothing", "abstract": "", "urls": {}, "tags": []},
    {"id": "rc-4", "title": "Deleted", "deleted": True, "urls": {}},
]


def _export(tmp_path):
    d = tmp_path / "rc"
    (d / "summaries").mkdir(parents=True, exist_ok=True)
    (d / "papers_extracted.jsonl").write_text("\n".join(json.dumps(r) for r in RECORDS))
    (d / "papers_classified.jsonl").write_text("\n".join(json.dumps(
        {"id": r["id"], "topics": t}) for r, t in zip(RECORDS, [["vol-calibration"],
                                                               ["unclassified"], [], []])))
    (d / "summaries" / "rc-2.md").write_text(
        "---\npaper_id: rc-2\n---\n\n# Title\n<!-- source unreachable -->\n\n## What it is\n"
        + "A 2011 paper applying a mixture of experts to daily trend classification. " * 3)
    (d / "summaries" / "rc-1.md").write_text("---\nx: 1\n---\n# T\n## What it is\n<!-- TODO: fill -->\n")
    return d


def test_import_readcube_end_to_end(app, tmp_path):
    pdf = make_pdf(tmp_path / "v.pdf", "", ["Rough volatility full text, Hurst exponent 0.1."])
    app._http = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, content=pdf.read_bytes(),
                                 headers={"content-type": "application/pdf"})))
    app.__dict__.pop("library", None)
    rep = import_readcube(app.library, _export(tmp_path))
    assert len(rep.full_text) == 1 and len(rep.abstract_only) == 1
    assert sorted(rep.skipped) == ["Deleted (deleted in ReadCube)",
                                  "Nothing (no arXiv PDF, no abstract)"]
    assert rep.summaries == 1  # the unfilled skeleton for rc-1 is ignored

    vol = app.catalog.find_by_external("rc-1")
    assert vol.title == "Volatility is Rough" and vol.read and vol.arxiv_id == "1410.3394"
    assert {"rl", "topic:vol-calibration", "readcube"} <= set(vol.tags)
    mlp = app.catalog.find_by_external("rc-2")
    assert "abstract-only" in mlp.tags and not mlp.read and mlp.date == "2011"
    assert "topic:unclassified" not in mlp.tags and "mixture of experts" in mlp.summary

    app.indexer.index_pending()
    docs = app.retriever.search("Tehran stock exchange experts", k=1)
    assert docs[0].metadata["title"].startswith("Mixture of MLP")
    assert app.catalog.matching_doc_ids(DocFilter(tags=["topic:vol-calibration"])) == [vol.doc_id]

    again = import_readcube(app.library, _export(tmp_path))
    assert again.added == [] and len(again.existing) == 2


def test_arxiv_failure_falls_back_to_abstract(app, tmp_path):
    app._http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    app.__dict__.pop("library", None)
    rep = import_readcube(app.library, _export(tmp_path))
    assert len(rep.abstract_only) == 2 and rep.full_text == []


def test_summary_loader_ignores_skeletons(tmp_path):
    p = tmp_path / "s.md"
    p.write_text("---\na: 1\n---\n# T\n## What it is\n<!-- TODO: fill -->\n## Method\n")
    assert load_summary(p) is None
    assert load_summary(tmp_path / "missing.md") is None


def test_catalog_migration_adds_external_id(tmp_path):
    import sqlite3
    from papersrag.ingestion.catalog import Catalog
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, source_type TEXT NOT NULL, "
                "source TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', authors TEXT NOT NULL "
                "DEFAULT '[]', date TEXT, doi TEXT, arxiv_id TEXT, read INTEGER NOT NULL DEFAULT 0, "
                "added_at TEXT NOT NULL, read_at TEXT, content_hash TEXT NOT NULL DEFAULT '', "
                "summary TEXT)")
    con.execute("INSERT INTO documents (doc_id, source_type, source, added_at) VALUES "
                "('d1','pdf','/x','2026')")
    con.commit(); con.close()
    c = Catalog(db)
    assert c.get("d1").external_id is None and c.count() == 1
