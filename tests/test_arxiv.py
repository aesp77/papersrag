import httpx

from papersrag.discovery import arxiv
from papersrag.ingestion.papers_import import parse_bibtex

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2512.00001v1</id>
    <published>2025-12-01T00:00:00Z</published>
    <title>Calibrating  rough volatility
      with neural networks</title>
    <summary>We calibrate rough volatility models with a Hurst exponent and fractional Brownian motion to SPX options.</summary>
    <author><name>A. Author</name></author><author><name>B. {Brace}</name></author>
    <arxiv:primary_category term="q-fin.CP"/>
    <arxiv:doi>10.1234/xyz</arxiv:doi>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2512.00002v2</id>
    <published>2025-12-02T00:00:00Z</published>
    <title>A survey of protein folding</title>
    <summary>Proteins fold. Biology and amino acid chains.</summary>
    <author><name>C. Bio</name></author>
    <arxiv:primary_category term="q-bio.BM"/>
  </entry>
</feed>"""


def test_parse_feed():
    ps = arxiv.parse_feed(FEED)
    assert [p.arxiv_id for p in ps] == ["2512.00001", "2512.00002"]
    assert ps[0].title == "Calibrating rough volatility with neural networks"
    assert ps[0].category == "q-fin.CP" and ps[0].doi == "10.1234/xyz"


def test_fetch_builds_category_query():
    seen = {}

    def handler(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, text=FEED)
    http = httpx.Client(transport=httpx.MockTransport(handler))
    ps = arxiv.fetch_recent(["q-fin.CP", "cs.LG"], max_results=50, query="abs:volatility",
                            http=http, pause=0)
    assert seen["search_query"] == "(cat:q-fin.CP OR cat:cs.LG) AND (abs:volatility)"
    assert seen["sortBy"] == "submittedDate" and len(ps) == 2


def test_scoring_ranks_relevant_paper_first_and_skips_seen(loaded_app):
    from papersrag.personal.docvectors import document_vectors

    ps = arxiv.filter_new(arxiv.parse_feed(FEED), loaded_app.catalog)
    v = document_vectors(loaded_app.qdrant, loaded_app.index_config.collection_name)
    ranked = arxiv.score_papers(ps, loaded_app.embeddings, v, loaded_app.catalog)
    assert ranked[0].arxiv_id == "2512.00001"
    assert ranked[0].nearest[0] == "Rough Volatility Models"
    assert ranked[0].score > ranked[1].score
    arxiv.remember(ps, loaded_app.catalog)
    assert arxiv.filter_new(arxiv.parse_feed(FEED), loaded_app.catalog) == []


def test_bibtex_export_roundtrips_through_our_importer(tmp_path):
    ps = arxiv.parse_feed(FEED)
    path = arxiv.write_export(ps, tmp_path)
    entries = parse_bibtex(path.read_text())
    assert entries[0]["eprint"] == "2512.00001"
    assert entries[0]["author"] == "A. Author and B. Brace"
    assert entries[0]["title"] == "Calibrating rough volatility with neural networks"
