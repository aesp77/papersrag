"""Scoring functions. Retrieval metrics are pure functions of ranked doc ids,
so they are cheap, deterministic and need no LLM; run them after every
chunking/embedding change. Answer metrics need a judge LLM.
"""

from __future__ import annotations

import json
import re

from langchain_core.language_models import BaseChatModel

from papersrag.generation.rag import RagAnswer, message_text


def first_hit_rank(ranked_doc_ids: list[str], expected: set[str]) -> int | None:
    seen: list[str] = []
    for d in ranked_doc_ids:  # rank over *documents*, not chunks
        if d not in seen:
            seen.append(d)
            if d in expected:
                return len(seen)
    return None


def unique(seq: list[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def retrieval_metrics(ranked_doc_ids: list[str], expected: set[str]) -> dict[str, float]:
    docs = unique(ranked_doc_ids)
    rank = first_hit_rank(docs, expected)
    return {
        "hit@1": float(rank == 1),
        "hit@3": float(rank is not None and rank <= 3),
        "hit@5": float(rank is not None and rank <= 5),
        "mrr": 1.0 / rank if rank else 0.0,
        "recall@5": len(expected & set(docs[:5])) / len(expected) if expected else 0.0,
    }


def citation_metrics(ans: RagAnswer, expected: set[str]) -> dict[str, float]:
    cited = {c.doc_id for c in ans.citations}
    out = {"citation_valid": float(not ans.invalid_keys), "grounded": float(ans.grounded)}
    if expected:  # no expected sources (not in library): don't score as a miss
        out["cited_expected"] = float(bool(cited & expected))
        out["citation_precision"] = len(cited & expected) / len(cited) if cited else 0.0
    return out


JUDGE_PROMPT = """You grade answers from a research assistant.

Question: {question}
Reference answer: {reference}
Assistant answer: {answer}

Is the assistant answer correct and consistent with the reference? Minor extra detail is fine; contradicting or missing the key fact is not. Ignore the citation markers in square brackets.
Reply with JSON only: {{"score": 1 or 0, "reason": "<one sentence>"}}"""


def judge_correctness(llm: BaseChatModel, question: str, reference: str,
                      answer: str) -> tuple[float, str]:
    raw = message_text(llm.invoke(JUDGE_PROMPT.format(question=question, reference=reference,
                                                      answer=answer)))
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        return float(int(data.get("score", 0)) == 1), str(data.get("reason", ""))
    except (ValueError, TypeError):
        return 0.0, f"unparseable judge output: {raw[:200]}"
