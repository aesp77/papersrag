# Stage 4: agent

`agent/agent.py` uses LangChain v1 `create_agent(model, tools, system_prompt,
middleware)`. It returns a compiled LangGraph graph: model → tool calls →
tools → model … until the model answers without tool calls.

- **Tools** (`agent/tools.py`): `search_library` (query + tags, unread_only,
  author, year range, k), `list_library`, `get_document`. Docstrings and type
  hints become the tool schema the model sees, so they are written for the
  model.
- **`response_format="content_and_artifact"`**: the model reads formatted
  passages; the `Document` objects ride along in `ToolMessage.artifact`, and
  `collect_passages` uses them to resolve citations after the run.
- **Middleware**: `ModelCallLimitMiddleware` and `ToolCallLimitMiddleware`
  stop loops. Other built-ins worth trying: `SummarizationMiddleware` (long
  chats), `HumanInTheLoopMiddleware` (approve tool calls),
  `ModelFallbackMiddleware` (fall back to another model).
- **Memory**: pass a checkpointer (`InMemorySaver`, or SQLite saver) and a
  `thread_id` for multi-turn conversations.

**Deprecated, do not use:** `langgraph.prebuilt.create_react_agent`,
`AgentExecutor`, `initialize_agent`.

**When agent vs pipeline?** The fixed pipeline is faster and more
predictable for single questions. The agent wins on questions that need
filters, several searches, or library metadata ("what unread papers do I have
on X, and what do they conclude?"). The eval runner can score both
(`--target rag` vs `--target agent`).
