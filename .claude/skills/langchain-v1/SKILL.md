---
name: langchain-v1
description: Rules and verified API patterns for LangChain v1, LangGraph, Deep Agents and LangSmith in this repo. Use before writing or reviewing any agent, chain, tool, retriever or eval code.
---

# LangChain v1 in papersrag

1. Verify, don't recall. Run `pip show langchain langgraph deepagents` and
   `python -c "import inspect; from langchain.agents import create_agent; print(inspect.signature(create_agent))"`
   before using an API you have not used in this session.
2. Allowed: `langchain.agents.create_agent`, `langchain.agents.middleware.*`,
   `langchain.chat_models.init_chat_model`, `langchain.tools.tool`,
   `langgraph.graph.StateGraph`, `deepagents.create_deep_agent`,
   `langsmith.evaluate`.
3. Forbidden: `create_react_agent`, `AgentExecutor`, `initialize_agent`,
   `RetrievalQA`, `LLMChain`, anything imported from `langchain_classic` or
   `langchain_community` when a partner package exists.
4. Patterns used here (copy them):
   - Tools returning documents: `@tool(response_format="content_and_artifact")`,
     see `src/papersrag/agent/tools.py`.
   - Pipelines with branches: `StateGraph`, see `src/papersrag/generation/rag.py`.
   - Fake models for tests: `tests/fakes.py::ScriptedChat` (supports bind_tools).
5. Any new prompt that includes document text must say the text is untrusted,
   and pass document text through `citations.format_passages` (neutralises tags).
6. See `docs/langchain-v1-notes.md` for the checked version list; update it
   when you upgrade.
