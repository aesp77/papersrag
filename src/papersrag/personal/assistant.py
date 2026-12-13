"""Reading assistant built with Deep Agents.

``create_agent`` (papersrag.agent) is a single tool-calling loop: right for
"answer this question from my library". Deep Agents (``create_deep_agent``)
adds planning (a todo list), a virtual filesystem for notes and drafts, and
subagents with their own context. That suits longer jobs: "compare the three
rough-volatility papers and draft a reading note", "plan my reading for the
week". It is built on the same LangGraph runtime and middleware.

The filesystem here is the default in-state backend: notes live in the graph
state (and in the checkpointer if you pass one), not on disk.
"""

from __future__ import annotations

from langchain_core.tools import tool

from papersrag.generation.prompts import AGENT_SYSTEM
from papersrag.personal.docvectors import document_vectors
from papersrag.personal.recommend import read_next, related
from papersrag.personal.themes import answer_global, load_themes

ASSISTANT_EXTRA = """

You can also plan multi-step work with your todo list and keep notes in files.
For broad questions about the whole library (themes, gaps, what am I reading about) use library_themes.
For a literature comparison, delegate each paper to the paper-reader subagent, then synthesise."""


def make_personal_tools(app):
    collection = app.index_config.collection_name

    @tool
    def related_documents(doc_id: str, n: int = 5) -> str:
        """Documents in the library most similar to the given document id (or prefix)."""
        rec = app.catalog.get(doc_id) or app.catalog.find_by_prefix(doc_id)
        if rec is None:
            return f"No document {doc_id}."
        vecs = document_vectors(app.qdrant, collection)
        out = related(rec.doc_id, vecs, app.catalog, n=n)
        return "\n".join(f"- {s.record.doc_id[:10]} | {s.record.title} | {s.reason}"
                         for s in out) or "No related documents."

    @tool
    def reading_queue(n: int = 5) -> str:
        """Suggest unread documents to read next, based on recent reading."""
        vecs = document_vectors(app.qdrant, collection)
        out = read_next(vecs, app.catalog, n=n)
        return "\n".join(f"- {s.record.doc_id[:10]} | {s.record.title} | {s.reason}"
                         for s in out) or "Nothing unread."

    @tool
    def library_themes(question: str) -> str:
        """Answer a broad question about the whole library from its theme summaries."""
        return answer_global(question, load_themes(app.catalog, collection), app.catalog, app.llm)

    return [related_documents, reading_queue, library_themes]


def build_assistant(app, checkpointer=None):
    from deepagents import create_deep_agent

    tools = [*app.tools, *make_personal_tools(app)]
    reader = {
        "name": "paper-reader",
        "description": "Reads one paper in depth via search_library and returns a cited "
                       "summary of its method, results and limitations.",
        "system_prompt": AGENT_SYSTEM + "\nFocus on the single paper you are given.",
        "tools": app.tools,
    }
    return create_deep_agent(
        model=app.llm,
        tools=tools,
        system_prompt=AGENT_SYSTEM + ASSISTANT_EXTRA,
        subagents=[reader],
        checkpointer=checkpointer,
        name="reading_assistant",
    )
