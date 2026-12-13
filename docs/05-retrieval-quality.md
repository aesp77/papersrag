# Stage 5: retrieval quality

1. **Hybrid search.** Dense vectors catch paraphrase; BM25 catches exact
   tokens (tickers, acronyms, "RFSV", equation names). Qdrant runs both and
   fuses with Reciprocal Rank Fusion (`RetrievalMode.HYBRID`). Disable by
   setting `sparse_model = ""` in a new config version to measure the gain.
2. **Reranking.** Retrieve `fetch_k=30`, rerank with a cross-encoder
   (`BAAI/bge-reranker-base` via fastembed/ONNX), keep `k=6`. Costs ~100 ms
   on CPU per query, usually the biggest single quality gain. Set
   `PAPERSRAG_RERANKER_MODEL=` to disable.
3. **Query rewriting** happens in the RAG graph when the first retrieval
   returns nothing.
4. **PDF parsing.** pymupdf4llm keeps layout and tables but renders maths as
   text. If maths-heavy questions fail in evals, options are Docling (better
   tables/formulas, slower), Marker, or Nougat (LaTeX output, GPU). Swap
   `loaders.load_pdf`; the parsed cache means you re-parse once, then
   re-index under a new config version.

**Method:** change one thing, `rag eval run --target retrieval`, compare
`hit@5` and `mrr` in `rag eval history`. Retrieval evals need no LLM, so
this loop takes seconds.
