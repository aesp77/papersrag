# LangChain v1 notes (checked against installed versions, Dec 2026)

Versions this repo was built with: langchain 1.6, langchain-core 1.9,
langgraph 1.3, deepagents 0.7, langchain-qdrant 1.2, langchain-ollama 1.2,
langsmith 0.16.

- Agents: `from langchain.agents import create_agent`. Not
  `create_react_agent`, not `AgentExecutor`.
- Middleware: `from langchain.agents.middleware import ...` (call limits,
  summarisation, HITL, retries, PII, fallback, todo list, context editing).
- Chat models: `from langchain.chat_models import init_chat_model`;
  `init_chat_model("ollama:gemma4:26b")` picks the provider from the prefix.
- Messages: `msg.text` gives text across content-block formats.
- Tools: `from langchain.tools import tool, ToolRuntime`;
  `@tool(response_format="content_and_artifact")` returns `(content, artifact)`.
- Legacy chains, `RetrievalQA`, `SQLRecordManager`, etc. moved to
  `langchain-classic`. Avoid in new code.
- LangGraph: `StateGraph(State)`, `add_node`, `add_edge`,
  `add_conditional_edges`, `START`/`END`, `compile(checkpointer=...)`.
- Deep Agents: `from deepagents import create_deep_agent`; subagents are dicts
  with `name`, `description`, `system_prompt`, `tools`.
- LangSmith: tracing via env vars; `langsmith.evaluate(target, data=,
  evaluators=)` with evaluators `(inputs, outputs, reference_outputs) -> dict`.
