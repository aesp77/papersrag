r"""Basic cited RAG as a small LangGraph ``StateGraph``.

    START -> retrieve --(passages)--> generate -> verify -> END
                 \--(none, first try)--> rewrite -> retrieve
                 \--(none after rewrite)--> not_found -> END

Why a graph and not a single chain? The control flow (retry with a rewritten
query, skip the LLM when nothing was retrieved, verify citations) is explicit
and each step shows up as its own span in LangSmith. It is also the same
runtime that ``create_agent`` builds on, so this is the stepping stone to the
agent in ``papersrag.agent``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from papersrag.generation.citations import Citation, format_passages, resolve
from papersrag.generation.prompts import NOT_FOUND, RAG_HUMAN, RAG_SYSTEM, REWRITE_PROMPT
from papersrag.ingestion.catalog import DocFilter
from papersrag.retrieval.retriever import LibraryRetriever


@dataclass
class RagAnswer:
    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    invalid_keys: list[str] = field(default_factory=list)
    passages: list[Document] = field(default_factory=list)
    query_used: str = ""

    @property
    def found(self) -> bool:
        return _NOT_FOUND_CORE not in " ".join(self.answer.lower().split())

    @property
    def grounded(self) -> bool:
        """Answered with at least one valid citation and no invalid ones."""
        return self.found and bool(self.citations) and not self.invalid_keys

    def sources_markdown(self) -> str:
        seen, lines = set(), []
        for c in self.citations:
            if c.key in seen:
                continue
            seen.add(c.key)
            lines.append(f"- {c.label()} — {c.source}")
        return "\n".join(lines)


class RagState(TypedDict, total=False):
    question: str
    filter: DocFilter | None
    k: int | None
    query: str
    rewrites: int
    passages: list[Document]
    answer: str
    citations: list[Citation]
    invalid_keys: list[str]


_NOT_FOUND_CORE = NOT_FOUND.lower().rstrip(".")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def message_text(msg) -> str:
    text = msg.text if isinstance(getattr(msg, "text", None), str) else str(msg.content)
    return _THINK.sub("", text).strip()


def build_rag_graph(retriever: LibraryRetriever, llm: BaseChatModel, rewrite: bool = True):
    prompt = ChatPromptTemplate.from_messages([("system", RAG_SYSTEM), ("human", RAG_HUMAN)])
    rewrite_prompt = ChatPromptTemplate.from_template(REWRITE_PROMPT)

    def retrieve(state: RagState) -> RagState:
        query = state.get("query") or state["question"]
        docs = retriever.search(query, k=state.get("k"), filter=state.get("filter"))
        return {"query": query, "passages": docs}

    def route_after_retrieve(state: RagState) -> str:
        if not state["question"].strip():
            return "not_found"
        if state["passages"]:
            return "generate"
        if rewrite and state.get("rewrites", 0) == 0 and not _filter_excludes_all(state):
            return "rewrite"
        return "not_found"

    def _filter_excludes_all(state: RagState) -> bool:
        f = state.get("filter")
        return bool(f and not f.is_empty() and not retriever.catalog.matching_doc_ids(f))

    def do_rewrite(state: RagState) -> RagState:
        q = message_text(llm.invoke(rewrite_prompt.format_messages(question=state["question"])))
        return {"query": q.splitlines()[0] if q else state["question"],
                "rewrites": state.get("rewrites", 0) + 1}

    def generate(state: RagState) -> RagState:
        msgs = prompt.format_messages(passages=format_passages(state["passages"]),
                                      question=state["question"])
        return {"answer": message_text(llm.invoke(msgs))}

    def verify(state: RagState) -> RagState:
        cites, invalid = resolve(state["answer"], state["passages"])
        return {"citations": cites, "invalid_keys": invalid}

    def not_found(state: RagState) -> RagState:
        return {"answer": NOT_FOUND, "citations": [], "invalid_keys": [],
                "passages": state.get("passages", [])}

    g = StateGraph(RagState)
    g.add_node("retrieve", retrieve)
    g.add_node("rewrite", do_rewrite)
    g.add_node("generate", generate)
    g.add_node("verify", verify)
    g.add_node("not_found", not_found)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", route_after_retrieve,
                            ["generate", "rewrite", "not_found"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "verify")
    g.add_edge("verify", END)
    g.add_edge("not_found", END)
    return g.compile(name="cited_rag")


def answer_question(graph, question: str, filter: DocFilter | None = None,
                    k: int | None = None) -> RagAnswer:
    s = graph.invoke({"question": question, "filter": filter, "k": k})
    return RagAnswer(question=question, answer=s["answer"], citations=s.get("citations", []),
                     invalid_keys=s.get("invalid_keys", []), passages=s.get("passages", []),
                     query_used=s.get("query", question))
