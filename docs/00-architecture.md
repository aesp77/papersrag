# Architecture

```
            add / import-papers / arxiv-scan
                        │
              ┌─────────▼─────────┐     data/raw/*.pdf, data/parsed/*.json
              │ ingestion.Library │──── catalog.sqlite  (source of truth: metadata,
              └─────────┬─────────┘                      tags, read, summaries, state)
                        │ pages
              ┌─────────▼─────────┐
              │ indexing.Indexer  │──── Qdrant collection papers_<version>_<hash>
              └─────────┬─────────┘     dense (Ollama) + sparse (BM25) vectors
                        │
              ┌─────────▼──────────┐   DocFilter ─► catalog ─► doc_id IN (...)
              │ LibraryRetriever   │   hybrid search (RRF) ─► cross-encoder rerank
              └──┬──────────┬──────┘
                 │          │
     ┌───────────▼──┐  ┌────▼────────────────┐  ┌─────────────────────────────┐
     │ cited RAG    │  │ create_agent agent  │  │ Deep Agents assistant       │
     │ (StateGraph) │  │ tools: search/list/ │  │ + planning, files, subagent │
     └──────┬───────┘  │ get_document        │  │ + related/next/themes tools │
            │          └─────────────────────┘  └─────────────────────────────┘
            ▼
   citations.resolve: keys ─► (doc, page); unknown keys flagged

   evals.runner: retrieval metrics (no LLM) + judged answers ─► history.jsonl
   personal: doc vectors ─► related, read next, themes; digest (scheduled)
```

## Decisions worth knowing

1. **Catalog vs vector store.** SQLite holds metadata; Qdrant holds only
   immutable chunk metadata. Filters are resolved in SQL to doc ids, then
   applied in Qdrant. Marking a paper read never touches vectors.
2. **Versioned index config.** `configs/index/v1.toml` → collection name
   `papers_v1_<hash>`. A config change can never mix old and new vectors, and
   every eval run records which collection it used.
3. **Citations as short keys in text**, verified after generation, rather than
   structured output. Works with small local models; unverifiable keys are
   surfaced as warnings, never as sources.
4. **Composition root (`app.py`).** Modules take their dependencies as
   arguments. Tests build the same `App` with fake models, so the whole
   pipeline is tested offline.
5. **Graphs over chains.** The RAG pipeline is a LangGraph `StateGraph`,
   the agent is `create_agent` (itself a LangGraph graph), the assistant is a
   Deep Agent (also a graph). Same runtime, increasing autonomy.

## Module map

| Stage | Module | Doc |
|---|---|---|
| 1 Ingestion | `ingestion/` | [01](01-ingestion.md) |
| 2 Indexing | `indexing/` | [02](02-indexing.md) |
| 3 Basic RAG | `generation/` | [03](03-rag.md) |
| 4 Agent | `agent/` | [04](04-agent.md) |
| 5 Retrieval quality | `retrieval/`, `indexing/store.py` | [05](05-retrieval-quality.md) |
| 6 Evals | `evals/` | [06](06-evals.md) |
| 7 Personal layer | `personal/`, `discovery/` | [07](07-personal-agent.md) |
| Robustness | `tests/test_adversarial.py` | [08](08-adversarial-testing.md) |
