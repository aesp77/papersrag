---
name: extend-pipeline
description: Checklist for adding a feature to papersrag (new loader, retriever change, tool, node or command) without breaking the module boundaries.
---

1. Put logic in the stage module (`ingestion/`, `indexing/`, `retrieval/`,
   `generation/`, `agent/`, `personal/`, `discovery/`); wire it in `app.py`;
   expose it in `cli.py`.
2. Dependencies come in as arguments; no module builds models itself.
3. Write the test first with fakes from `tests/fakes.py`; add an adversarial
   case if document text reaches a model.
4. Update the stage page in `docs/` with the design decision and trade-off.
5. Run the `run-evals` skill if retrieval or generation changed.
