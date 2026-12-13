import itertools

from langchain_core.messages import AIMessage, ToolMessage

from papersrag.agent.agent import ask_agent, collect_passages
from fakes import KEY


def agent_script():
    """Turn 1: call search_library with a tag filter. Turn 2: cite a key it got back."""
    step = itertools.count()

    def respond(messages):
        if next(step) == 0:
            return AIMessage("", tool_calls=[{
                "name": "search_library", "id": "call1",
                "args": {"query": "Hurst exponent volatility", "tags": ["finance"], "k": 3}}])
        tool_msg = next(m for m in reversed(messages) if isinstance(m, ToolMessage))
        key = KEY.search(tool_msg.content).group(1)
        return AIMessage(f"Log-volatility behaves like fBM with H around 0.1 [{key}].")
    return respond


def test_agent_searches_with_filter_and_cites(make_app, corpus_dir):
    app = make_app(respond=agent_script())
    for p in corpus_dir.glob("*.pdf"):
        app.add(str(p), tags=["finance"] if "volatility" in p.name else ["ml"])
    ans = ask_agent(app.agent(), "What is the Hurst exponent of volatility in my finance papers?")
    assert ans.grounded
    assert {c.title for c in ans.citations} == {"Rough Volatility Models"}
    assert all(p.metadata["title"] == "Rough Volatility Models" for p in ans.passages)


def test_list_library_tool(loaded_app):
    tools = {t.name: t for t in loaded_app.tools}
    out = tools["list_library"].invoke({"tags": ["ml"]})
    assert "Attention Is All You Need" in out and "Rough Volatility" not in out
    doc_id = loaded_app.catalog.list()[0].doc_id
    assert "Title:" in tools["get_document"].invoke({"doc_id": doc_id[:8]})
    assert "No document" in tools["get_document"].invoke({"doc_id": "zzzz"})


def test_model_call_limit_stops_a_looping_agent(make_app, corpus_dir):
    def loop(messages):
        return AIMessage("", tool_calls=[{"name": "search_library", "id": f"c{len(messages)}",
                                          "args": {"query": "volatility"}}])
    app = make_app(respond=loop)
    app.add(str(corpus_dir / "volatility.pdf"))
    from papersrag.agent.agent import build_agent
    agent = build_agent(app.llm, app.tools, max_model_calls=3)
    state = agent.invoke({"messages": [{"role": "user", "content": "loop"}]})
    assert sum(isinstance(m, AIMessage) for m in state["messages"]) <= 4
    assert collect_passages(state["messages"])
