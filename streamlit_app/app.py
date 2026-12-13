"""papersrag UI. Launch from the project root:  streamlit run streamlit_app/app.py

Landing page: ask the library. Other views live in pages/.
House style: skills/streamlit-polish. Logic: src/papersrag (never re-implemented here).
"""

import sys
from pathlib import Path

_project_root = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(_project_root) / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st  # noqa: E402

from papersrag.ui.services import answer_payload  # noqa: E402
from utils.state import section, esc, setup_page, sidebar_filter  # noqa: E402
from utils.style import status_pill  # noqa: E402

app = setup_page("Ask the library", "Cited answers from your papers and articles")
doc_filter = sidebar_filter(app, "ask")

mode = st.segmented_control("Mode", ["Pipeline", "Agent"], default="Pipeline",
                            help="Pipeline: fixed retrieve-then-answer graph. "
                                 "Agent: multi-step search with filters (create_agent).")
question = st.text_area("Question", placeholder="What Hurst exponent does log-volatility have?",
                        height=90)

if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Searching and answering"):
        if mode == "Agent":
            from papersrag.agent.agent import ask_agent

            if "agent" not in st.session_state:
                st.session_state.agent = app.agent()
            ans = ask_agent(st.session_state.agent, question)
        else:
            ans = app.ask(question, filter=doc_filter)
    st.session_state.last = answer_payload(ans)

if last := st.session_state.get("last"):
    state = "ok" if last["grounded"] else ("warn" if last["found"] else "err")
    label = "grounded" if last["grounded"] else ("unverified" if last["found"] else "not found")
    st.markdown(status_pill(label, state), unsafe_allow_html=True)
    st.markdown(last["answer"])  # markdown (not HTML): raw tags in model output are not rendered
    if last["invalid"]:
        st.warning(f"Cited unknown sources {last['invalid']}: treat those sentences as unsupported.")
    if last["sources"]:
        section("Sources")
        for s in last["sources"]:
            page = f", p. {s['page']}" if s["page"] else ""
            with st.expander(f"[{s['key']}] {s['title']}{page}"):
                st.caption(s["source"])
                st.text(s["snippet"])
