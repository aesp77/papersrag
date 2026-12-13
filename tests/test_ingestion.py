import httpx
import pytest

from conftest import make_pdf
from papersrag.ingestion.library import Library
from papersrag.ingestion.catalog import Catalog
from papersrag.ingestion import loaders


def test_load_pdf_pages_and_metadata(corpus_dir):
    parsed = loaders.load_pdf(corpus_dir / "volatility.pdf")
    assert parsed.title == "Rough Volatility Models"
    assert parsed.authors == ["Jim Gatheral", "Thibault Jaisson"]
    assert parsed.date == "2018-03-01"
    assert [p.number for p in parsed.pages] == [1, 2]
    assert "Hurst exponent" in parsed.pages[0].text


def test_add_pdf_is_idempotent_and_merges_tags(app, corpus_dir):
    rec, created = app.library.add_pdf(corpus_dir / "rag.pdf", tags=["ml"])
    again, created2 = app.library.add_pdf(corpus_dir / "rag.pdf", tags=["to-review"])
    assert created and not created2
    assert again.doc_id == rec.doc_id and again.tags == ["ml", "to-review"]
    assert app.catalog.count() == 1
    assert app.library.pages(rec.doc_id)[0].number == 1


HTML = """<html><head><title>Why hybrid search works</title>
<meta name="author" content="Jane Doe"><meta property="article:published_time" content="2024-05-02">
</head><body><nav>Home | About</nav><article><h1>Why hybrid search works</h1>
<p>Dense retrieval captures meaning while BM25 captures exact terms such as tickers and
acronyms. Combining both with reciprocal rank fusion is robust across query types.</p>
<p>In our tests hybrid search improved recall at ten by eight points over dense alone.</p>
</article><footer>Copyright</footer></body></html>"""


def _client(routes):
    def handler(req: httpx.Request):
        body, ctype = routes[str(req.url)]
        return httpx.Response(200, content=body, headers={"content-type": ctype})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_add_url_html_article(tmp_path):
    url = "https://blog.example.com/hybrid?utm_source=x"
    lib = Library(Catalog(":memory:"), tmp_path / "raw", tmp_path / "parsed",
                  http=_client({url: (HTML.encode(), "text/html")}))
    rec, created = lib.add_url(url, tags=["search"])
    assert created and rec.source_type == "url"
    assert rec.title == "Why hybrid search works"
    assert rec.source == "https://blog.example.com/hybrid"
    text = lib.pages(rec.doc_id)[0].text
    assert "reciprocal rank fusion" in text and "Copyright" not in text
    assert lib.add_url("http://blog.example.com/hybrid/")[1] is False


def test_add_arxiv_abs_url_fetches_pdf(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", "Some arXiv Paper", ["Body text of the paper here."])
    lib = Library(Catalog(":memory:"), tmp_path / "raw", tmp_path / "parsed",
                  http=_client({"https://arxiv.org/pdf/2401.00001": (pdf.read_bytes(),
                                                                     "application/pdf")}))
    rec, _ = lib.add_url("https://arxiv.org/abs/2401.00001v2")
    assert rec.arxiv_id == "2401.00001" and rec.title == "Some arXiv Paper"
    # same paper via the pdf link is recognised as a duplicate
    assert lib.add_url("https://arxiv.org/pdf/2401.00001v1")[1] is False


def test_empty_html_is_rejected(tmp_path):
    url = "https://x.example.com/empty"
    lib = Library(Catalog(":memory:"), tmp_path / "raw", tmp_path / "parsed",
                  http=_client({url: (b"<html><body></body></html>", "text/html")}))
    with pytest.raises(ValueError):
        lib.add_url(url)
    assert lib.catalog.count() == 0


def test_image_only_pdf_is_rejected(tmp_path):
    import pymupdf
    doc = pymupdf.open(); doc.new_page(); doc.save(tmp_path / "blank.pdf")
    lib = Library(Catalog(":memory:"), tmp_path / "raw", tmp_path / "parsed")
    with pytest.raises(ValueError):
        lib.add_pdf(tmp_path / "blank.pdf")
    assert lib.catalog.count() == 0
