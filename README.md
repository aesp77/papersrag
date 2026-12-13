# papersrag

A personal reading RAG: add papers and articles with one command, ask questions
across the library, get answers cited to the exact passage and page, and track
an eval score over time. Everything runs locally (Ollama + embedded Qdrant +
SQLite). Built to learn LangChain v1, LangGraph, Deep Agents and LangSmith, so
the code and the `docs/` folder explain the *why* as well as the *what*.

## Quick start

```bash
# 1. models (Ollama on the DGX)
ollama pull qwen3-embedding:0.6b
ollama pull gemma4:26b            # or any chat model; set PAPERSRAG_CHAT_MODEL

# 2. install (Poetry 2; or: pip install -e ".[dev]")
poetry install --all-extras
eval $(poetry env activate)        # or prefix commands with `poetry run`
cp .env.example .env               # edit model names / paths if needed

# 3. use
rag add https://arxiv.org/abs/1410.3394 -t finance     # URL or PDF path
rag add ~/Downloads/paper.pdf
rag ask "What Hurst exponent does log-volatility have?"
rag agent "Compare what my unread finance papers say about volatility skew"

# 4. UI (house style from skills/streamlit-polish)
poetry run streamlit run streamlit_app/app.py      # Ask · Library · Evals · Discover · Reading

# 5. evals
rag eval seed                      # adds the 10 starter papers in evals/questions.yaml
rag eval run --target retrieval    # seconds, no LLM
rag eval run                       # full cited answers, LLM-judged
rag eval history
```

## Commands

| Command | What it does |
|---|---|
| `rag add <pdf-or-url>... [-t tag]` | Add and index. Idempotent: re-adding merges tags. arXiv abs links fetch the PDF. |
| `rag import-readcube <dir>` | Import the whole ReadCube library via papers-classifier output (lists, topics, summaries). |
| `rag readcube-login` / `rag sync-readcube` | Save your ReadCube session once, then pull new Papers items directly (read only). |
| `rag topics [--apply]` | Topic tags for untagged papers from their labelled neighbours. |
| `rag import-papers export.bib [pdf_dir]` | Import a BibTeX + PDFs export. |
| `rag list [--unread] [-t tag] [--author x] [--from 2020]` | Browse the catalog. |
| `rag read <id>` / `rag tag <id> t1 t2` / `rag remove <id>` | Manage documents (id prefixes work, like git). |
| `rag ask "<question>" [filters] [--passages]` | Cited RAG answer (LangGraph pipeline). |
| `rag agent "<question>"` | `create_agent` tool-calling agent: multi-step search with filters. |
| `rag chat` | Deep Agents reading assistant (planning, notes, subagent). |
| `rag summarize <id>` / `rag related <id>` / `rag next` | Personal layer. |
| `rag themes ["question"] [--rebuild]` | Library themes and global questions (GraphRAG-lite). |
| `rag arxiv-scan [--add N] [--query 'abs:volatility']` | New arXiv papers ranked against your library; writes a `.bib` for Papers. |
| `rag digest [--arxiv]` | Markdown digest: new docs, summaries, related, read next, arXiv. Schedule it. |
| `rag index [--rebuild]` | Index pending docs into the collection for the current config. |
| `rag eval seed / run / history` | Evals. |

## Layout

```
configs/index/v1.toml     versioned chunking + embedding config (-> collection name)
evals/questions.yaml      eval set (grow it with questions about YOUR papers)
src/papersrag/
  config.py               Settings (env) vs IndexConfig (versioned file)
  app.py                  composition root: builds every component
  ingestion/              ids, catalog (SQLite), loaders, library, Papers import
  indexing/               chunking, embeddings, Qdrant store, indexer
  retrieval/              LibraryRetriever (filters + hybrid + rerank), reranker
  generation/             prompts, citations, cited-RAG LangGraph graph
  agent/                  tools + create_agent agent
  evals/                  dataset, metrics, runner (history), LangSmith sync
  personal/               doc vectors, summaries, related/next, themes, digest, Deep Agent
  discovery/arxiv.py      arXiv scanner
  cli.py                  `rag` command
  ui/services.py          data helpers for the UI (tested without a browser)
streamlit_app/            Streamlit UI: app.py (Ask) + pages/ (Library, Evals, Discover, Reading)
tests/                    offline tests with fake models (94, incl. Streamlit AppTest), incl. adversarial; `-m integration` runs the real stack
docs/                     one page per stage: concepts, trade-offs, what to try next
.claude/                  Claude Code skills and subagents for this repo
```

## Where to start reading

`docs/00-architecture.md`, then the stage pages in order. Each module's
docstring states the design decision it embodies. The tests double as usage
examples: `tests/test_rag.py` and `tests/test_agent.py` show the whole
pipeline end to end with fake models.

## Privacy

Documents, vectors and the catalog stay in `data/` on your machine. Two
things can send text out, both off by default: LangSmith tracing
(`LANGSMITH_TRACING=true`) and a non-local chat model string such as
`anthropic:...`. The arXiv scanner only sends your category/query to arXiv.
