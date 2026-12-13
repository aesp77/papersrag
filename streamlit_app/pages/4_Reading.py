"""Reading: what to read next, related papers, themes, digest."""

import sys
from pathlib import Path

# skills/project-scaffold: every page adds root, src/ and streamlit_app/ to sys.path.
_project_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(_project_root) / "src"))
sys.path.insert(0, str(Path(_project_root) / "streamlit_app"))

import streamlit as st  # noqa: E402

import pandas as pd  # noqa: E402

from papersrag.personal import themes as th  # noqa: E402
from papersrag.personal.docvectors import document_vectors  # noqa: E402
from papersrag.personal.recommend import read_next, related  # noqa: E402
from utils.state import setup_page  # noqa: E402

app = setup_page("Reading", "What to read next, how papers connect, library themes")
col = app.index_config.collection_name


@st.cache_data(ttl=300, show_spinner=False)
def _vectors(_n_docs: int):  # cache key = library size
    return document_vectors(app.qdrant, col)


vecs = _vectors(app.catalog.count())
t_next, t_related, t_themes, t_digest = st.tabs(["Read next", "Related", "Themes", "Digest"])

with t_next:
    out = read_next(vecs, app.catalog, n=10)
    st.dataframe(pd.DataFrame([{"score": round(s.score, 3), "title": s.record.title,
                                "year": s.record.year, "why": s.reason,
                                "id": s.record.doc_id[:10]} for s in out]),
                 hide_index=True, use_container_width=True)

with t_related:
    recs = app.catalog.list()
    if recs:
        pick = st.selectbox("Paper", recs, format_func=lambda r: r.title or r.doc_id)
        rel = related(pick.doc_id, vecs, app.catalog, n=8)
        st.dataframe(pd.DataFrame([{"similarity": round(s.score, 3), "title": s.record.title,
                                    "year": s.record.year, "read": s.record.read}
                                   for s in rel]), hide_index=True, use_container_width=True)
        if st.button("Summarise this paper"):
            from papersrag.personal.summaries import summarize
            with st.spinner("Summarising"):
                st.markdown(summarize(app.library, app.llm, pick.doc_id))
        elif pick.summary:
            st.markdown(pick.summary)

with t_themes:
    ts = th.load_themes(app.catalog, col)
    if st.button("Rebuild themes", help="Summarises every paper once, then clusters"):
        from papersrag.personal.summaries import summarize
        with st.spinner("Summarising papers and building themes"):
            for r in app.catalog.list():
                summarize(app.library, app.llm, r.doc_id)
            ts = th.build_themes(vecs, app.catalog, app.llm)
            th.save_themes(app.catalog, col, ts)
    for t in ts:
        with st.expander(f"[{t.id}] {t.name} · {len(t.doc_ids)} papers"):
            st.write(t.description)
            st.text("\n".join(r.title for d in t.doc_ids if (r := app.catalog.get(d))))
    q = st.text_input("Ask across themes", placeholder="What are the main topics I read about?")
    if q and ts:
        st.markdown(th.answer_global(q, ts, app.catalog, app.llm))

with t_digest:
    from papersrag.personal.digest import build_digest, write_digest
    if st.button("Build digest of new documents"):
        with st.spinner("Summarising new documents"):
            text = build_digest(app)
            path = write_digest(app, text)
        st.caption(str(path))
        st.markdown(text)
    past = sorted(app.settings.digests_dir.glob("*.md"), reverse=True)
    if past:
        choice = st.selectbox("Past digests", past, format_func=lambda p: p.stem)
        st.markdown(choice.read_text())
