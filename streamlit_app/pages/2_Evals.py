"""Evals: score over time, run retrieval or full evals, inspect failures."""

import sys
from pathlib import Path

# skills/project-scaffold: every page adds root, src/ and streamlit_app/ to sys.path.
_project_root = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, _project_root)
sys.path.insert(0, str(Path(_project_root) / "src"))
sys.path.insert(0, str(Path(_project_root) / "streamlit_app"))

import streamlit as st  # noqa: E402

import plotly.express as px  # noqa: E402

from papersrag.ui.services import history_frame  # noqa: E402
from utils.state import section, setup_page  # noqa: E402
from utils.style import kpi_strip  # noqa: E402

app = setup_page("Evals", "Retrieval and answer quality, tracked per index config and commit")
target = st.sidebar.radio("Target", ["retrieval", "rag", "agent"], index=0)
hist = history_frame(app, target)

if hist.empty:
    st.info("No runs yet for this target. Run one below (seed papers first: `rag eval seed`).")
else:
    last = hist.iloc[-1]
    prev = hist.iloc[-2] if len(hist) > 1 else None
    metrics = [m for m in ["hit@1", "hit@5", "mrr", "recall@5", "correct", "grounded"]
               if m in hist.columns and last.notna().get(m, False)]

    def delta(m):
        if prev is None or m not in prev or prev[m] != prev[m]:
            return ""
        return f"{last[m] - prev[m]:+.3f}"
    kpi_strip([(m.upper(), f"{last[m]:.3f}", delta(m)) for m in metrics])
    long = hist.melt(id_vars=["timestamp", "collection", "git"], value_vars=metrics,
                     var_name="metric", value_name="score")
    fig = px.line(long, x="timestamp", y="score", color="metric", markers=True,
                  hover_data=["collection", "git"])
    fig.update_layout(template="house_dark", yaxis_range=[0, 1.02], height=360,
                      xaxis_showgrid=False, legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Run history"):
        st.dataframe(hist.sort_values("timestamp", ascending=False), hide_index=True,
                     use_container_width=True)

section("Run")
c1, c2 = st.columns([1, 3])
k = c1.number_input("k", 1, 50, 10)
if c2.button(f"Run {target} eval", type="primary"):
    from papersrag.evals.dataset import load_evalset
    from papersrag.evals.runner import run_eval, save_run

    with st.spinner("Running eval set" + (" (judged answers: slow)" if target != "retrieval" else "")):
        run = run_eval(app, load_evalset("evals/questions.yaml"), target=target, k=int(k))
        save_run(run, app.settings.evals_dir)
    import pandas as pd
    rows = [{"id": i.id, "kind": i.kind, **i.metrics, "judge": i.judge_reason} for i in run.items]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if run.meta["missing_sources"]:
        st.warning(f"{run.meta['missing_sources']} expected sources are not in the library.")

