from typer.testing import CliRunner

from papersrag import cli


def run(monkeypatch, app, *args):
    monkeypatch.setattr(cli, "get_app", lambda: app)
    res = CliRunner().invoke(cli.app, list(args))
    assert res.exit_code == 0, res.output
    return res.output


def test_add_ask_list_read_flow(monkeypatch, app, corpus_dir):
    out = run(monkeypatch, app, "add", str(corpus_dir / "transformer.pdf"), "-t", "ml")
    assert "added" in out and "chunks" in out
    out = run(monkeypatch, app, "ask", "What BLEU score does the big transformer get?")
    assert "Sources:" in out and "Attention Is All You Need" in out
    out = run(monkeypatch, app, "list", "--unread")
    assert "* " in out
    doc = app.catalog.list()[0].doc_id
    run(monkeypatch, app, "read", doc[:6])
    assert app.catalog.get(doc).read
    assert "ml, todo" in run(monkeypatch, app, "tag", doc[:6], "todo")
    assert "exists" in run(monkeypatch, app, "add", str(corpus_dir / "transformer.pdf"))


def test_eval_run_and_history(monkeypatch, loaded_app, tmp_path):
    q = tmp_path / "q.yaml"
    q.write_text("""questions:
  - id: bleu
    question: What BLEU score does the big transformer get on WMT 2014?
    answer: "28.4"
    sources: [{title: "attention is all"}]
""")
    out = run(monkeypatch, loaded_app, "eval", "run", "--target", "retrieval", "--path", str(q))
    assert "hit@1" in out
    out = run(monkeypatch, loaded_app, "eval", "run", "--target", "retrieval", "--path", str(q))
    assert "(+0.000)" in out
    out = run(monkeypatch, loaded_app, "eval", "history")
    assert out.count("retrieval") == 2


def test_remove(monkeypatch, loaded_app):
    doc = loaded_app.catalog.list()[0]
    before = loaded_app.indexer.count()
    run(monkeypatch, loaded_app, "remove", doc.doc_id)
    assert loaded_app.catalog.get(doc.doc_id) is None
    assert loaded_app.indexer.count() < before
