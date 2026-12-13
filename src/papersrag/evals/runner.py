"""Run the eval set and track the score over time.

Every run writes ``data/evals/runs/<timestamp>.json`` (per-question detail)
and appends one summary line to ``data/evals/history.jsonl`` with everything
needed to explain a change in score: index collection (chunk + embedding
config), chat model, reranker, prompt hash and git commit.

Two levels, on purpose:
* ``retrieval`` only: no LLM, seconds to run. Use it while tuning chunking,
  embeddings, hybrid and reranking.
* ``rag`` / ``agent``: full answers, judged by an LLM. Slower; run it before
  merging a change.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Literal

from papersrag.evals.dataset import EvalSet, resolve_sources
from papersrag.evals.metrics import (
    citation_metrics,
    judge_correctness,
    retrieval_metrics,
)
from papersrag.generation import prompts

Target = Literal["retrieval", "rag", "agent"]


@dataclass
class ItemResult:
    id: str
    kind: str
    question: str
    metrics: dict[str, float]
    answer: str = ""
    retrieved: list[str] = field(default_factory=list)
    missing_sources: int = 0
    judge_reason: str = ""


@dataclass
class EvalRun:
    timestamp: str
    target: str
    meta: dict
    summary: dict[str, float]
    items: list[ItemResult]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _prompt_hash() -> str:
    raw = "".join([prompts.RAG_SYSTEM, prompts.RAG_HUMAN, prompts.AGENT_SYSTEM])
    return hashlib.sha256(raw.encode()).hexdigest()[:8]


def run_eval(app, evalset: EvalSet, target: Target = "rag", k: int = 10,
             only: list[str] | None = None) -> EvalRun:
    agent = None
    if target == "agent":
        from papersrag.agent.agent import ask_agent

        agent = app.agent()
    items: list[ItemResult] = []
    for q in evalset.questions:
        if only and q.id not in only:
            continue
        resolved = resolve_sources(q.sources, app.catalog)
        expected = {d for d in resolved if d}
        m: dict[str, float] = {}
        res = ItemResult(id=q.id, kind=q.kind, question=q.question, metrics=m,
                         missing_sources=sum(d is None for d in resolved))

        if q.kind != "unanswerable":
            docs = app.retriever.search(q.question, k=k, filter=q.filter)
            res.retrieved = [d.metadata["doc_id"] for d in docs]
            if expected:
                m.update(retrieval_metrics(res.retrieved, expected))

        if target != "retrieval":
            if agent is not None:
                ans = ask_agent(agent, q.question)
            else:
                ans = app.ask(q.question, filter=q.filter)
            res.answer = ans.answer
            if q.kind == "unanswerable":
                m["correct"] = float(not ans.found)
                m["no_false_citation"] = float(not ans.citations)
            else:
                m.update(citation_metrics(ans, expected))
                score, reason = judge_correctness(app.judge_llm, q.question, q.answer, ans.answer)
                m["correct"], res.judge_reason = score, reason
        items.append(res)

    keys = sorted({key for it in items for key in it.metrics})
    summary = {key: round(mean(it.metrics[key] for it in items if key in it.metrics), 4)
               for key in keys}
    summary["n"] = len(items)
    meta = {
        "collection": app.index_config.collection_name,
        "chat_model": app.settings.chat_model,
        "reranker": app.settings.reranker_model or "none",
        "k": k,
        "prompt_hash": _prompt_hash(),
        "git": _git_sha(),
        "missing_sources": sum(it.missing_sources for it in items),
    }
    return EvalRun(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   target=target, meta=meta, summary=summary, items=items)


def save_run(run: EvalRun, evals_dir: Path) -> Path:
    runs = evals_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{run.timestamp.replace(':', '')}_{run.target}.json"
    path.write_text(run.to_json())
    with open(evals_dir / "history.jsonl", "a") as f:
        f.write(json.dumps({"timestamp": run.timestamp, "target": run.target, **run.meta,
                            **run.summary}) + "\n")
    return path


def load_history(evals_dir: Path, target: str | None = None) -> list[dict]:
    path = evals_dir / "history.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if target is None or r["target"] == target]
