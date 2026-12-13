# Stage 7: personal-agent layer

- **Document vectors** (`personal/docvectors.py`): mean of a document's chunk
  vectors, read straight from Qdrant. No extra model calls.
- **Related** = nearest document vectors. **Read next** = unread docs scored
  `0.7·sim(centroid of last 10 read) + 0.3·recency`.
- **Summaries**: one LLM call per paper over its first ~12k characters,
  cached in the catalog.
- **Digest** (`rag digest [--arxiv]`): new docs since last digest with
  summary and related links, read-next list, optional arXiv matches. Written
  to `data/digests/YYYY-MM-DD.md`. Schedule via `scripts/cron.example`.
- **arXiv scan** (`discovery/arxiv.py`, `rag arxiv-scan`): arXiv API by
  category (+ optional query), embed title+abstract with the index model,
  relevance = mean top-3 cosine to your documents, skip seen/present, write
  `data/exports/arxiv-DATE.bib`. Import that file into ReadCube Papers
  (File → Import, or drag it in); Papers has no public write API.
  `--add N` also adds the top N to this library.
- **Topic tags** (`personal/topics.py`, `rag topics [--apply]`): papers
  without a `topic:*` tag get the topics of their k=8 most similar labelled
  papers, weighted by cosine similarity; a topic is kept when it has at least
  45% of the vote (max 3; tuned on the real library, where 0.3 let Adam into a finance topic). Seeds come from papers-classifier's buckets.
  `sync-readcube` applies it to newly synced papers automatically.
- **Themes / GraphRAG-lite** (`personal/themes.py`, `rag themes`): kNN graph
  over documents → Louvain communities → one LLM summary per community →
  global questions answered from those summaries. Full GraphRAG (entity graph
  extracted by LLM, Leiden, hierarchical summaries) costs LLM calls per chunk;
  consider it if evals show global/multi-hop questions failing while
  single-paper ones pass.
- **Deep Agents assistant** (`personal/assistant.py`, `rag chat`):
  `create_deep_agent` adds a todo planner, a virtual filesystem for notes and
  a `paper-reader` subagent on top of the same tools. Use it for multi-step
  jobs (compare papers, draft a reading note, plan the week's reading).
