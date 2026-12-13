"""Optional LangSmith integration.

Tracing: set ``LANGSMITH_TRACING=true`` and ``LANGSMITH_API_KEY``; every
LangChain/LangGraph call (retriever, graph nodes, LLM, tools) is then traced
with no code change. Note the trade-off: traces include retrieved passages
and answers, so document text leaves the machine. Keep tracing off for
private material, or self-host LangSmith.

Experiments: ``run_langsmith_experiment`` uploads the eval set as a LangSmith
dataset (once) and runs ``langsmith.evaluate`` with the same metrics as the
local runner, so scores can be compared in the LangSmith UI side by side.
"""

from __future__ import annotations

from papersrag.evals.dataset import EvalSet, resolve_sources
from papersrag.evals.metrics import citation_metrics, judge_correctness, retrieval_metrics


def upload_dataset(evalset: EvalSet, name: str, client=None):
    from langsmith import Client

    client = client or Client()
    if client.has_dataset(dataset_name=name):
        return client.read_dataset(dataset_name=name)
    ds = client.create_dataset(name, description="papersrag eval questions")
    client.create_examples(
        dataset_id=ds.id,
        examples=[{"inputs": {"question": q.question},
                   "outputs": {"answer": q.answer, "kind": q.kind,
                               "sources": [s.model_dump() for s in q.sources]},
                   "metadata": {"id": q.id}} for q in evalset.questions],
    )
    return ds


def make_evaluators(app):
    """LangSmith evaluators take (inputs, outputs, reference_outputs)."""
    from papersrag.evals.dataset import SourceRef

    def _expected(ref):
        refs = [SourceRef(**s) for s in ref.get("sources", [])]
        return {d for d in resolve_sources(refs, app.catalog) if d}

    def retrieval(inputs, outputs, reference_outputs):
        exp = _expected(reference_outputs)
        if not exp:  # unanswerable: langsmith rejects an empty result list
            return {"key": "hit@5", "score": None, "comment": "no expected sources"}
        return [{"key": k, "score": v}
                for k, v in retrieval_metrics(outputs["retrieved"], exp).items()]

    def correctness(inputs, outputs, reference_outputs):
        if reference_outputs.get("kind") == "unanswerable":
            return {"key": "correct", "score": float(not outputs["found"])}
        score, reason = judge_correctness(app.judge_llm, inputs["question"],
                                          reference_outputs["answer"], outputs["answer"])
        return {"key": "correct", "score": score, "comment": reason}

    def citations(inputs, outputs, reference_outputs):
        return [{"key": k, "score": v} for k, v in outputs["citation_metrics"].items()]

    return [retrieval, correctness, citations]


def run_langsmith_experiment(app, evalset: EvalSet, dataset_name: str = "papersrag-evals"):
    from langsmith import evaluate

    upload_dataset(evalset, dataset_name)
    by_question = {q.question: q for q in evalset.questions}

    def target(inputs: dict) -> dict:
        q = by_question.get(inputs["question"])
        ans = app.ask(inputs["question"], filter=q.filter if q else None)
        docs = app.retriever.search(inputs["question"], k=10, filter=q.filter if q else None)
        exp = {d for d in resolve_sources(q.sources, app.catalog) if d} if q else set()
        return {"answer": ans.answer, "found": ans.found,
                "retrieved": [d.metadata["doc_id"] for d in docs],
                "citation_metrics": citation_metrics(ans, exp)}

    return evaluate(target, data=dataset_name, evaluators=make_evaluators(app),
                    experiment_prefix=app.index_config.collection_name,
                    metadata={"chat_model": app.settings.chat_model,
                              "reranker": app.settings.reranker_model})
