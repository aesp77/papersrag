"""Shared App instance and sidebar.

``st.cache_resource`` builds one ``App`` per server process, so the embedded
Qdrant file lock is taken once and shared by every page and browser tab.
Do not run the CLI against the same data dir while the UI is up (or switch
to the Qdrant server: PAPERSRAG_QDRANT_URL).
"""

from __future__ import annotations

import html

import streamlit as st

from papersrag.app import App
from papersrag.ingestion.catalog import DocFilter
from utils.style import inject_house_style, page_header


@st.cache_resource(show_spinner="Loading library and models")
def get_app() -> App:
    return App()


def setup_page(view: str, subtitle: str = "") -> App:
    """First call on every page: config, house style, header."""
    st.set_page_config(page_title=f"papersrag — {view}", layout="wide",
                       initial_sidebar_state="expanded")
    inject_house_style()
    # Project override: with current Streamlit the 1.2rem top padding from the
    # skill puts the page_header status strip under the fixed header bar.
    # Also enforce the skill's zero-radius rule on widgets its CSS doesn't reach.
    st.markdown("<style>.block-container{padding-top:3.6rem;}"
                "[data-baseweb] *,[data-baseweb],textarea,[data-testid='stExpander'] details,"
                "[data-testid='stAlert'] *,[data-testid='stFileUploaderDropzone']"
                "{border-radius:0 !important;}</style>", unsafe_allow_html=True)
    app = get_app()
    try:
        n = app.catalog.count()
        status = "live" if n else "stale"
    except Exception:
        n, status = 0, "down"
    page_header(view, subtitle or f"{n} documents · {app.index_config.collection_name}",
                status=status)
    return app


def section(text: str) -> None:
    """House label style: 11px uppercase dim, for in-page section titles."""
    st.markdown(f'<div style="font-size:11px;text-transform:uppercase;letter-spacing:0.08em;'
                f'color:var(--text-dim);margin:14px 0 6px;">{esc(text)}</div>',
                unsafe_allow_html=True)


def esc(text: object) -> str:
    """Escape document-derived text before it goes into unsafe_allow_html."""
    return html.escape(str(text))


def sidebar_filter(app: App, key: str) -> DocFilter | None:
    from papersrag.ui.services import all_tags

    with st.sidebar:
        section("Filters")
        tags = st.multiselect("Tags", all_tags(app), key=f"{key}-tags")
        unread = st.checkbox("Unread only", key=f"{key}-unread")
        author = st.text_input("Author contains", key=f"{key}-author")
        c1, c2 = st.columns(2)
        y_from = c1.number_input("From year", 1900, 2100, value=None, step=1,
                                 key=f"{key}-from")
        y_to = c2.number_input("To year", 1900, 2100, value=None, step=1, key=f"{key}-to")
    f = DocFilter(tags=tags or None, read=False if unread else None, author=author or None,
                  year_from=int(y_from) if y_from else None,
                  year_to=int(y_to) if y_to else None)
    return None if f.is_empty() else f
