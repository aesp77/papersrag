from papersrag.ingestion.ids import arxiv_id, canonical_url, pdf_doc_id, url_doc_id


def test_canonical_url_drops_tracking_fragment_and_www():
    a = canonical_url("http://www.Example.com/post/?utm_source=x&b=2&a=1#section")
    assert a == "https://example.com/post?a=1&b=2"


def test_url_ids_equal_for_equivalent_urls():
    assert url_doc_id("https://example.com/a/") == url_doc_id("http://www.example.com/a?utm_medium=e")


def test_pdf_id_depends_on_bytes_only():
    assert pdf_doc_id(b"%PDF-1") == pdf_doc_id(b"%PDF-1") != pdf_doc_id(b"%PDF-2")


def test_arxiv_id_from_abs_and_pdf_urls():
    assert arxiv_id("https://arxiv.org/abs/2401.01234v3") == "2401.01234"
    assert arxiv_id("https://arxiv.org/pdf/2401.01234.pdf") == "2401.01234"
    assert arxiv_id("https://example.com/x") is None
