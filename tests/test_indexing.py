from papersrag.config import ChunkConfig, EmbedConfig, IndexConfig
from papersrag.indexing.chunking import chunk_document
from papersrag.ingestion.models import DocumentRecord, Page


def test_chunks_carry_page_and_stable_ids():
    rec = DocumentRecord(doc_id="abc", source_type="pdf", source="/x.pdf", title="T",
                         date="2020")
    pages = [Page(1, "word " * 400), Page(2, "other " * 50)]
    cfg = ChunkConfig(chunk_size=500, chunk_overlap=50)
    a = chunk_document(rec, pages, cfg, "col")
    b = chunk_document(rec, pages, cfg, "col")
    assert [c.id for c in a] == [c.id for c in b]
    assert {c.metadata["page"] for c in a} == {1, 2}
    assert all(c.page_content.startswith("Title: T") for c in a)
    assert a[0].metadata["key"] == a[0].id.replace("-", "")[:8]
    assert a[0].metadata["year"] == 2020
    assert "tags" not in a[0].metadata and "read" not in a[0].metadata


def test_collection_name_changes_with_any_setting():
    a = IndexConfig(version="v1")
    b = IndexConfig(version="v1", chunk=ChunkConfig(chunk_size=1000))
    c = IndexConfig(version="v1", embed=EmbedConfig(model="other"))
    assert len({a.collection_name, b.collection_name, c.collection_name}) == 3
    assert a.collection_name.startswith("papers_v1_")


def test_index_then_reindex_has_no_duplicates(loaded_app):
    idx = loaded_app.indexer
    n = idx.count()
    assert n > 0
    assert idx.index_pending() == {}  # nothing changed
    doc_id = loaded_app.catalog.list()[0].doc_id
    idx.index_document(doc_id)
    assert idx.count() == n


def test_marking_read_does_not_require_reindex(loaded_app):
    doc_id = loaded_app.catalog.list()[0].doc_id
    loaded_app.catalog.set_read(doc_id)
    assert loaded_app.catalog.needs_indexing(loaded_app.index_config.collection_name) == []


def test_real_config_file_loads():
    from pathlib import Path
    from papersrag.config import load_index_config
    cfg = load_index_config(Path(__file__).parents[1] / "configs/index/v1.toml")
    assert cfg.version == "v1" and cfg.hybrid
