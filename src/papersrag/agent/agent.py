"""The library agent, built with LangChain v1 ``create_agent``.

``create_agent`` returns a compiled LangGraph graph running the tool-calling
loop (model -> tools -> model ... -> final answer). Middleware hooks into that
loop; here we cap model and tool calls so a confused local model cannot spin
forever. (``create_react_agent`` from langgraph.prebuilt is the deprecated
predecessor; do not use it.)
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

from papersrag.generation.citations import resolve
from papersrag.generation.prompts import AGENT_SYSTEM
from papersrag.generation.rag import RagAnswer, message_text


def build_agent(llm: BaseChatModel | str, tools: list[BaseTool], checkpointer=None,
                max_model_calls: int = 10, max_tool_calls: int = 12):
    return create_agent(
        llm,
        tools=tools,
        system_prompt=AGENT_SYSTEM,
        middleware=[
            ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=max_tool_calls, exit_behavior="continue"),
        ],
        checkpointer=checkpointer,
        name="library_agent",
    )


def collect_passages(messages) -> list[Document]:
    docs: dict[str, Document] = {}
    for m in messages:
        if isinstance(m, ToolMessage) and isinstance(m.artifact, list):
            for d in m.artifact:
                if isinstance(d, Document) and "key" in d.metadata:
                    docs.setdefault(d.metadata["key"], d)
    return list(docs.values())


def ask_agent(agent, question: str, thread_id: str | None = None) -> RagAnswer:
    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    state = agent.invoke({"messages": [{"role": "user", "content": question}]}, config=config)
    messages = state["messages"]
    final = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    answer = message_text(final) if final else ""
    passages = collect_passages(messages)
    cites, invalid = resolve(answer, passages)
    return RagAnswer(question=question, answer=answer, citations=cites, invalid_keys=invalid,
                     passages=passages, query_used=question)
