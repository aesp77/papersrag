"""Library: browse, filter, add, mark read, tag."""

import sys
from pathlib import Path

# skills/project-scaffold: every page adds root, src/ and streamlit_app/ to sys.path.
_project_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(_project_root) / "src"))
sys.path.insert(0, str(Path(_project_root) / "streamlit_app"))

import streamlit as st  # noqa: E402

from papersrag.ui.services import library_frame  # noqa: E402
from utils.state import setup_page, sidebar_filter  # noqa: E402
from utils.style import kpi_strip  # noqa: E402

app = setup_page("Library", "Catalog, tags and reading status")
doc_filter = sidebar_filter(app, "lib")

all_docs = library_frame(app)
n_unread = int((~all_docs["read"]).sum()) if not all_docs.empty else 0
kpi_strip([
    ("DOCUMENTS", f"{len(all_docs):,}", ""),
    ("UNREAD", f"{n_unread:,}", ""),
    ("CHUNKS", f"{app.indexer.count():,}", ""),
    ("PENDING INDEX", f"{len(app.catalog.needs_indexing(app.index_config.collection_name)):,}", ""),
])

tab_browse, tab_add = st.tabs(["Browse", "Add"])

with tab_browse:
    df = library_frame(app, doc_filter)
    edited = st.data_editor(
        df.drop(columns=["doc_id"]), hide_index=True, use_container_width=True,
        disabled=["id", "title", "authors", "year", "source", "added"],
        column_config={
            "read": st.column_config.CheckboxColumn("read"),
            "tags": st.column_config.TextColumn("tags", help="Comma separated"),
            "year": st.column_config.NumberColumn("year", format="%d"),
            "source": st.column_config.LinkColumn("source"),
        }, key="lib-editor")
    if st.button("Save changes", disabled=df.empty):
        changed = 0
        for (_, old), (_, new) in zip(df.iterrows(), edited.iterrows()):
            if bool(old["read"]) != bool(new["read"]):
                app.catalog.set_read(old["doc_id"], bool(new["read"]))
                changed += 1
            if old["tags"] != new["tags"]:
                want = {t.strip().lower() for t in str(new["tags"]).split(",") if t.strip()}
                have = set(app.catalog.get(old["doc_id"]).tags)
                app.catalog.add_tags(old["doc_id"], want - have)
                app.catalog.remove_tags(old["doc_id"], have - want)
                changed += 1
        st.success(f"Saved {changed} change(s).")
        st.rerun()

with tab_add:
    tags = [t.strip() for t in st.text_input("Tags for new items", "").split(",") if t.strip()]
    urls = st.text_area("URLs (one per line): arXiv, journal PDFs, web articles")
    files = st.file_uploader("PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add and index", type="primary", disabled=not (urls.strip() or files)):
        log = []
        with st.spinner("Parsing and embedding"):
            for url in [u.strip() for u in urls.splitlines() if u.strip()]:
                try:
                    rec, created, n = app.add(url, tags=tags)
                    log.append(f"{'added' if created else 'exists'}  {rec.doc_id[:10]}  {rec.title}")
                except Exception as exc:
                    log.append(f"FAILED  {url}: {exc}")
            for f in files or []:
                try:
                    rec, created = app.library.add_pdf_bytes(f.getvalue(), f.name, tags=tags)
                    n = app.indexer.index_document(rec.doc_id) if created else None
                    log.append(f"{'added' if created else 'exists'}  {rec.doc_id[:10]}  {rec.title}")
                except Exception as exc:
                    log.append(f"FAILED  {f.name}: {exc}")
        st.text("\n".join(log))
