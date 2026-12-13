from langchain_core.messages import AIMessage

from papersrag.personal.assistant import build_assistant, make_personal_tools


def test_personal_tools(loaded_app):
    tools = {t.name: t for t in make_personal_tools(loaded_app)}
    doc = loaded_app.catalog.list()[0]
    assert "|" in tools["related_documents"].invoke({"doc_id": doc.doc_id[:8]})
    assert "|" in tools["reading_queue"].invoke({"n": 2})
    assert "No themes" in tools["library_themes"].invoke({"question": "themes?"})


def test_deep_agent_builds_and_answers(make_app, corpus_dir):
    app = make_app(respond=lambda m: AIMessage("Nothing to do."))
    app.add(str(corpus_dir / "rag.pdf"))
    agent = build_assistant(app)
    state = agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    assert state["messages"][-1].content == "Nothing to do."
