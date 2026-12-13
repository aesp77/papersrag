"""Discover: new arXiv papers ranked against the library; export to Papers."""

import sys
from pathlib import Path

# skills/project-scaffold: every page adds root, src/ and streamlit_app/ to sys.path.
_project_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(_project_root) / "src"))
sys.path.insert(0, str(Path(_project_root) / "streamlit_app"))

import streamlit as st  # noqa: E402

import pandas as pd  # noqa: E402

from papersrag.discovery import arxiv  # noqa: E402
from papersrag.personal.docvectors import document_vectors  # noqa: E402
from utils.state import setup_page  # noqa: E402

app = setup_page("Discover", "New arXiv papers close to what you keep")
cats = st.sidebar.multiselect("Categories", sorted(set(app.settings.arxiv_categories) |
                              {"q-fin.MF", "q-fin.PR", "q-fin.TR", "stat.ML", "cs.AI"}),
                              default=app.settings.arxiv_categories)
query = st.sidebar.text_input("Extra query", placeholder="abs:volatility")
n_fetch = st.sidebar.slider("Fetch", 50, 500, app.settings.arxiv_max_results, 50)

if st.button("Scan arXiv", type="primary", disabled=not cats):
    with st.spinner("Fetching and scoring (arXiv asks for 3 s between pages)"):
        found = arxiv.filter_new(arxiv.fetch_recent(cats, n_fetch, query), app.catalog)
        vecs = document_vectors(app.qdrant, app.index_config.collection_name)
        st.session_state.scan = arxiv.score_papers(found, app.embeddings, vecs, app.catalog)

ranked = st.session_state.get("scan", [])
if ranked:
    df = pd.DataFrame([{"pick": i < 5, "score": round(p.score, 3), "id": p.arxiv_id,
                        "title": p.title, "nearest in library": (p.nearest or [""])[0],
                        "published": p.published, "url": p.abs_url}
                       for i, p in enumerate(ranked[:50])])
    picked = st.data_editor(df, hide_index=True, use_container_width=True,
                            disabled=[c for c in df.columns if c != "pick"],
                            column_config={"url": st.column_config.LinkColumn("url"),
                                           "score": st.column_config.NumberColumn(format="%.3f")})
    chosen = [p for p, keep in zip(ranked[:50], picked["pick"]) if keep]
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download .bib for Papers", arxiv.to_bibtex(chosen),
                       file_name="arxiv-picks.bib", disabled=not chosen)
    if c2.button("Add picks to library", disabled=not chosen):
        with st.spinner("Downloading PDFs and indexing"):
            for p in chosen:
                try:
                    app.add(p.abs_url, tags=["arxiv-scan"], overrides=arxiv.overrides(p))
                except Exception as exc:
                    st.error(f"{p.arxiv_id}: {exc}")
        st.success(f"Added {len(chosen)}.")
    if c3.button("Mark shown as seen"):
        arxiv.remember(ranked[:50], app.catalog)
        st.session_state.scan = []
        st.rerun()
    with st.expander("Abstracts"):
        for p in chosen:
            st.markdown(f"**{p.title}**  \n{', '.join(p.authors[:5])}")
            st.text(p.abstract)
