"""UI-facing helpers: plain functions over ``App`` that return data frames
and dicts. Keeping them out of the Streamlit scripts makes them testable
without a browser (tests/test_ui.py) and keeps the pages thin."""

from __future__ import annotations

import pandas as pd

from papersrag.ingestion.catalog import DocFilter


def library_frame(app, f: DocFilter | None = None) -> pd.DataFrame:
    rows = [{
        "id": r.doc_id[:10], "title": r.title, "authors": ", ".join(r.authors[:3]),
        "year": r.year, "read": r.read, "tags": ", ".join(r.tags), "source": r.source,
        "added": r.added_at[:10], "doc_id": r.doc_id,
    } for r in app.catalog.list(f)]
    return pd.DataFrame(rows, columns=["id", "title", "authors", "year", "read", "tags",
                                       "source", "added", "doc_id"])


def all_tags(app) -> list[str]:
    return sorted({t for r in app.catalog.list() for t in r.tags})


def history_frame(app, target: str | None = None) -> pd.DataFrame:
    from papersrag.evals.runner import load_history

    df = pd.DataFrame(load_history(app.settings.evals_dir, target))
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def answer_payload(ans) -> dict:
    return {
        "answer": ans.answer,
        "found": ans.found,
        "grounded": ans.grounded,
        "invalid": ans.invalid_keys,
        "sources": [{"key": c.key, "title": c.title, "page": c.page, "source": c.source,
                     "snippet": c.snippet} for c in {c.key: c for c in ans.citations}.values()],
    }
