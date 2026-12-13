from papersrag.ingestion.catalog import Catalog, DocFilter
from papersrag.ingestion.models import DocumentRecord


def rec(i, **kw):
    return DocumentRecord(doc_id=f"d{i}", source_type="pdf", source=f"/p{i}.pdf",
                          title=f"T{i}", **kw)


def test_roundtrip_tags_read_and_filters():
    c = Catalog(":memory:")
    c.upsert(rec(1, authors=["Jim Gatheral"], date="2018-03", tags=["finance"]))
    c.upsert(rec(2, authors=["Ashish Vaswani"], date="2017", tags=["ml"]))
    c.set_read("d1")
    c.add_tags("d2", ["NLP "])
    assert c.get("d1").read and c.get("d1").read_at
    assert c.get("d2").tags == ["ml", "nlp"]
    assert c.matching_doc_ids(DocFilter(read=False)) == ["d2"]
    assert c.matching_doc_ids(DocFilter(tags=["finance", "nope"])) == ["d1"]
    assert c.matching_doc_ids(DocFilter(author="gather")) == ["d1"]
    assert c.matching_doc_ids(DocFilter(year_from=2018)) == ["d1"]
    assert c.matching_doc_ids(DocFilter(doc_ids=[])) == []
    assert c.find_by_prefix("d") is None  # ambiguous prefix
    assert DocFilter().is_empty()


def test_needs_indexing_tracks_collection_and_content_hash():
    c = Catalog(":memory:")
    c.upsert(rec(1, content_hash="h1"))
    assert c.needs_indexing("col") == ["d1"]
    c.mark_indexed("d1", "col", 3, "h1")
    assert c.needs_indexing("col") == [] and c.needs_indexing("col2") == ["d1"]
    c.upsert(rec(1, content_hash="h2"))
    assert c.needs_indexing("col") == ["d1"]


def test_sql_injection_in_filter_values_is_harmless():
    c = Catalog(":memory:")
    c.upsert(rec(1, tags=["x"]))
    assert c.matching_doc_ids(DocFilter(author="'; DROP TABLE documents; --")) == []
    assert c.count() == 1
