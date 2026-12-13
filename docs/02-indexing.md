# Stage 2: indexing

- **Chunking** (`chunking.py`): `RecursiveCharacterTextSplitter` with
  Markdown-aware separators, *per page* so each chunk has one page to cite.
  `prepend_title` adds `Title: ...` to each chunk: a cheap "contextual
  chunk header" that helps short chunks match paper-level terms.
- **Ids**: `uuid5(doc_id:collection:index)`. Re-indexing overwrites;
  `index_document` deletes the doc's points first so a shorter new version
  leaves no stale tail.
- **Embeddings** (`embeddings.py`): `OllamaEmbeddings` wrapped in
  `InstructQueryEmbeddings` because Qwen3-Embedding is asymmetric (queries
  need `Instruct: ...\nQuery: ...`, documents don't).
- **Store** (`store.py`): Qdrant embedded (`QdrantClient(path=...)`), named
  vectors `dense` + `sparse` (BM25 with IDF modifier).

**Why not `langchain_core.indexing.index()` + `SQLRecordManager`?** It does
per-chunk hashing and cleanup modes; the record manager now lives in
`langchain-classic`. We already track content hashes per document in the
catalog, so document-level delete-and-replace is simpler with one database
fewer. Worth reading its source anyway: same idea, chunk granularity.

**Changing config:** copy `v1.toml` to `v2.toml`, edit, set
`PAPERSRAG_INDEX_CONFIG_PATH`, run `rag index`, then `rag eval run` and
compare in `rag eval history`. Old collection stays until you drop it.
