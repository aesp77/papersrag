# Stage 6: evals

`evals/questions.yaml`: 20 questions with reference answers and expected
source papers (by arXiv id, DOI or title), including 2 unanswerable ones.
`rag eval seed` adds the 10 seed papers.

| Metric | Needs LLM | Meaning |
|---|---|---|
| `hit@1/3/5`, `mrr`, `recall@5` | no | did retrieval surface the expected paper(s), ranked by document |
| `citation_valid` | no | no invented keys |
| `cited_expected` / `citation_precision` | no | cited the right paper(s) |
| `grounded` | no | found + valid citations |
| `correct` | judge | answer matches reference; for unanswerables: refused |

Each run → `data/evals/runs/*.json` + one line in `history.jsonl` with the
collection, chat model, reranker, prompt hash and git commit. That is "score
tracked over time": `rag eval history`.

**LangSmith.** `LANGSMITH_TRACING=true` traces every run (graph nodes,
retriever, LLM, tools). `rag eval run --langsmith` also uploads the dataset
and runs `langsmith.evaluate` with the same metrics for side-by-side
experiment comparison. Traces contain passage text: keep it off for private
material or self-host.

**Judge bias.** Using the same model to answer and judge inflates scores.
Set `PAPERSRAG_JUDGE_MODEL` to a different (ideally stronger) model.

**Grow the set with your own papers.** The starter set tests the plumbing;
the questions that matter are the ones you actually ask. Aim for 15-20 you
know the answers to, a few multi-paper ones, and 2-3 unanswerable.
