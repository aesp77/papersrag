import json

from langchain_core.messages import AIMessage

from papersrag.evals.dataset import EvalItem, EvalSet, SourceRef, load_evalset, resolve_sources
from papersrag.evals.metrics import judge_correctness, retrieval_metrics
from papersrag.evals.runner import load_history, run_eval, save_run
from fakes import ScriptedChat, cite_first_passage


def test_retrieval_metrics_rank_documents_not_chunks():
    m = retrieval_metrics(["a", "a", "b", "c"], {"b"})
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["mrr"] == 0.5
    assert retrieval_metrics(["x"], {"b"})["mrr"] == 0.0
    assert retrieval_metrics(["a", "b"], {"a", "b", "z"})["recall@5"] == 2 / 3


def test_judge_parses_json_and_survives_garbage():
    ok = ScriptedChat(respond=lambda m: AIMessage('Sure! {"score": 1, "reason": "matches"}'),
                      calls=[])
    bad = ScriptedChat(respond=lambda m: AIMessage("I think it's right"), calls=[])
    assert judge_correctness(ok, "q", "r", "a") == (1.0, "matches")
    assert judge_correctness(bad, "q", "r", "a")[0] == 0.0


def test_shipped_eval_set_is_valid():
    from pathlib import Path
    es = load_evalset(Path(__file__).parents[1] / "evals/questions.yaml")
    assert 15 <= len(es.questions) <= 25
    assert len({q.id for q in es.questions}) == len(es.questions)
    assert any(q.kind == "unanswerable" for q in es.questions)
    assert all(q.sources for q in es.questions if q.kind != "unanswerable")


EVALSET = EvalSet(questions=[
    EvalItem(id="bleu", question="What BLEU score does the big transformer get on WMT 2014?",
             answer="28.4", sources=[SourceRef(title="attention is all")]),
    EvalItem(id="hurst", question="What is the Hurst exponent of log volatility?",
             answer="about 0.1", sources=[SourceRef(title="rough volatility")]),
    EvalItem(id="none", question="What is the Sharpe ratio of the momentum strategy?",
             answer="NOT_FOUND", kind="unanswerable"),
    EvalItem(id="missing", question="Who wrote BERT?", answer="Devlin",
             sources=[SourceRef(arxiv="1810.04805")]),
])


def test_resolve_sources(loaded_app):
    ids = resolve_sources([SourceRef(title="ROUGH volatility"), SourceRef(arxiv="nope")],
                          loaded_app.catalog)
    assert ids[0] is not None and ids[1] is None


def test_retrieval_eval_needs_no_llm_and_tracks_history(loaded_app):
    loaded_app.llm.calls.clear()
    run = run_eval(loaded_app, EVALSET, target="retrieval")
    assert loaded_app.llm.calls == []
    assert run.summary["hit@1"] == 1.0 and run.meta["missing_sources"] == 1
    path = save_run(run, loaded_app.settings.evals_dir)
    assert json.loads(path.read_text())["items"][0]["id"] == "bleu"
    save_run(run, loaded_app.settings.evals_dir)
    hist = load_history(loaded_app.settings.evals_dir, "retrieval")
    assert len(hist) == 2 and hist[0]["collection"] == loaded_app.index_config.collection_name


def test_full_rag_eval_with_judge(make_app, corpus_dir):
    judge = ScriptedChat(respond=lambda m: AIMessage('{"score": 1, "reason": "ok"}'), calls=[])

    def respond(msgs):  # refuse when the question is about Sharpe ratios
        if "Sharpe" in msgs[-1].content:
            return AIMessage("I could not find this in your library.")
        return cite_first_passage(msgs)
    app = make_app(respond=respond, judge_llm=judge)
    for p in corpus_dir.glob("*.pdf"):
        app.add(str(p))
    run = run_eval(app, EVALSET, target="rag")
    by_id = {i.id: i for i in run.items}
    assert by_id["none"].metrics == {"correct": 1.0, "no_false_citation": 1.0}
    assert by_id["bleu"].metrics["grounded"] == 1.0 and by_id["bleu"].metrics["cited_expected"] == 1.0
    assert run.summary["correct"] == 1.0
