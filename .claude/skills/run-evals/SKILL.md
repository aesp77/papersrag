---
name: run-evals
description: Run papersrag evals after a change and report the score delta. Use after changing chunking, embeddings, retrieval, prompts or models.
---

1. `pytest -q` must pass first.
2. If the change touches vectors (chunking/embedding), create
   `configs/index/vN.toml`, set `PAPERSRAG_INDEX_CONFIG_PATH`, run `rag index`.
3. `rag eval run --target retrieval` (fast, no LLM). Then, if retrieval is not
   worse, `rag eval run` (judged answers). Optionally `--target agent`.
4. `rag eval history` and report: metric, before, after, delta, plus the
   FAIL lines. Call out any drop > 0.05 in hit@5, mrr or correct.
5. Open the run JSON in `data/evals/runs/` for failing ids; say whether the
   failure is retrieval (expected doc not in top 5) or generation.
