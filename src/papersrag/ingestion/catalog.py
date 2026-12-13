"""SQLite catalog: the source of truth for document metadata.

Why SQLite and not only vector-store payloads?
* Metadata filters (tags, read/unread, year, author) are relational queries.
  We resolve them here to a set of doc_ids, then pass ``doc_id IN (...)`` to
  Qdrant. The vector store stays a pure similarity index.
* Mutable fields change without touching the vectors.
* It records which collection (index config version) each doc is indexed in,
  so re-indexing under a new config is a simple query.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from papersrag.ingestion.models import DocumentRecord, utcnow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    authors TEXT NOT NULL DEFAULT '[]',
    date TEXT,
    doi TEXT,
    arxiv_id TEXT,
    external_id TEXT,
    read INTEGER NOT NULL DEFAULT 0,
    added_at TEXT NOT NULL,
    read_at TEXT,
    content_hash TEXT NOT NULL DEFAULT '',
    summary TEXT
);
CREATE TABLE IF NOT EXISTS tags (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    PRIMARY KEY (doc_id, tag)
);
CREATE TABLE IF NOT EXISTS indexed (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    collection TEXT NOT NULL,
    n_chunks INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    indexed_at TEXT NOT NULL,
    PRIMARY KEY (doc_id, collection)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_doi ON documents(doi);
CREATE INDEX IF NOT EXISTS idx_arxiv ON documents(arxiv_id);
"""


class DocFilter(BaseModel):
    """Metadata filter. All set fields are ANDed; ``tags`` matches any tag."""

    tags: list[str] | None = None
    read: bool | None = None
    author: str | None = None  # case-insensitive substring
    year_from: int | None = None
    year_to: int | None = None
    source_type: str | None = None
    doc_ids: list[str] | None = None

    def is_empty(self) -> bool:
        return all(v is None for v in self.model_dump().values())


class Catalog:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # LangGraph runs tools in worker threads, so allow cross-thread use.
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        # SQLite lower() is ASCII-only; casefold in Python so "Gödel" matches "gödel".
        self.conn.create_function("fold", 1, lambda s: s.casefold() if s else s,
                                  deterministic=True)
        self.conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after a catalog was created (no data loss)."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(documents)")}
        if "external_id" not in cols:
            with self.conn:
                self.conn.execute("ALTER TABLE documents ADD COLUMN external_id TEXT")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_ext ON documents(external_id)")

    def close(self) -> None:
        self.conn.close()

    # ---- writes -----------------------------------------------------------
    def upsert(self, rec: DocumentRecord) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT INTO documents (doc_id, source_type, source, title, authors, date, doi,
                       arxiv_id, read, added_at, read_at, content_hash, summary, external_id)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(doc_id) DO UPDATE SET
                       source=excluded.source, title=excluded.title, authors=excluded.authors,
                       date=excluded.date, doi=excluded.doi, arxiv_id=excluded.arxiv_id,
                       external_id=excluded.external_id,
                       read=excluded.read, read_at=excluded.read_at,
                       content_hash=excluded.content_hash, summary=excluded.summary""",
                (rec.doc_id, rec.source_type, rec.source, rec.title, json.dumps(rec.authors, ensure_ascii=False),
                 rec.date, rec.doi, rec.arxiv_id, int(rec.read), rec.added_at, rec.read_at,
                 rec.content_hash, rec.summary, rec.external_id),
            )
            self.conn.execute("DELETE FROM tags WHERE doc_id = ?", (rec.doc_id,))
            self.conn.executemany(
                "INSERT INTO tags (doc_id, tag) VALUES (?, ?)",
                [(rec.doc_id, t) for t in sorted(set(rec.tags))],
            )

    def delete(self, doc_id: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def add_tags(self, doc_id: str, tags: Iterable[str]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO tags (doc_id, tag) VALUES (?, ?)",
                [(doc_id, t.strip().lower()) for t in tags if t.strip()],
            )

    def remove_tags(self, doc_id: str, tags: Iterable[str]) -> None:
        with self.conn:
            self.conn.executemany(
                "DELETE FROM tags WHERE doc_id = ? AND tag = ?",
                [(doc_id, t.strip().lower()) for t in tags],
            )

    def set_read(self, doc_id: str, read: bool = True) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE documents SET read = ?, read_at = ? WHERE doc_id = ?",
                (int(read), utcnow() if read else None, doc_id),
            )

    def set_summary(self, doc_id: str, summary: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE documents SET summary = ? WHERE doc_id = ?",
                              (summary, doc_id))

    def mark_indexed(self, doc_id: str, collection: str, n_chunks: int, content_hash: str) -> None:
        with self.conn:
            self.conn.execute(
                """INSERT INTO indexed VALUES (?,?,?,?,?)
                   ON CONFLICT(doc_id, collection) DO UPDATE SET n_chunks=excluded.n_chunks,
                   content_hash=excluded.content_hash, indexed_at=excluded.indexed_at""",
                (doc_id, collection, n_chunks, content_hash, utcnow()),
            )

    def unmark_indexed(self, doc_id: str, collection: str | None = None) -> None:
        with self.conn:
            if collection is None:
                self.conn.execute("DELETE FROM indexed WHERE doc_id = ?", (doc_id,))
            else:
                self.conn.execute("DELETE FROM indexed WHERE doc_id = ? AND collection = ?",
                                  (doc_id, collection))

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    # ---- reads ------------------------------------------------------------
    def _row_to_record(self, row: sqlite3.Row) -> DocumentRecord:
        tags = [r[0] for r in self.conn.execute(
            "SELECT tag FROM tags WHERE doc_id = ? ORDER BY tag", (row["doc_id"],))]
        d = dict(row)
        d["authors"] = json.loads(d["authors"])
        d["read"] = bool(d["read"])
        return DocumentRecord(**d, tags=tags)

    def get(self, doc_id: str) -> DocumentRecord | None:
        row = self.conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def find_by_prefix(self, prefix: str) -> DocumentRecord | None:
        """Lets the CLI accept short ids, like git."""
        if not prefix or not prefix.isalnum():  # ids are hex; also blocks LIKE wildcards
            return None
        rows = self.conn.execute(
            "SELECT * FROM documents WHERE doc_id LIKE ?", (prefix.lower() + "%",)).fetchall()
        return self._row_to_record(rows[0]) if len(rows) == 1 else None

    def find_by_doi(self, doi: str) -> DocumentRecord | None:
        row = self.conn.execute("SELECT * FROM documents WHERE lower(doi) = lower(?)",
                                (doi,)).fetchone()
        return self._row_to_record(row) if row else None

    def find_by_external(self, external_id: str) -> DocumentRecord | None:
        row = self.conn.execute("SELECT * FROM documents WHERE external_id = ?",
                                (external_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def find_by_arxiv(self, arxiv_id: str) -> DocumentRecord | None:
        row = self.conn.execute("SELECT * FROM documents WHERE arxiv_id = ?",
                                (arxiv_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def _where(self, f: DocFilter | None) -> tuple[str, list]:
        clauses, params = [], []
        if f is None:
            return "", []
        if f.tags:
            clauses.append(
                f"doc_id IN (SELECT doc_id FROM tags WHERE tag IN ({','.join('?' * len(f.tags))}))")
            params += [t.lower() for t in f.tags]
        if f.read is not None:
            clauses.append("read = ?")
            params.append(int(f.read))
        if f.author:
            clauses.append("instr(fold(authors), ?) > 0")
            params.append(f.author.casefold())
        if f.year_from is not None:
            clauses.append("CAST(substr(date, 1, 4) AS INTEGER) >= ?")
            params.append(f.year_from)
        if f.year_to is not None:
            clauses.append("CAST(substr(date, 1, 4) AS INTEGER) <= ?")
            params.append(f.year_to)
        if f.source_type:
            clauses.append("source_type = ?")
            params.append(f.source_type)
        if f.doc_ids is not None:
            clauses.append(f"doc_id IN ({','.join('?' * len(f.doc_ids)) or 'NULL'})")
            params += f.doc_ids
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def list(self, f: DocFilter | None = None, limit: int | None = None,
             order: str = "added_at DESC") -> list[DocumentRecord]:
        where, params = self._where(f)
        sql = f"SELECT * FROM documents{where} ORDER BY {order}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._row_to_record(r) for r in self.conn.execute(sql, params)]

    def matching_doc_ids(self, f: DocFilter) -> list[str]:
        where, params = self._where(f)
        return [r[0] for r in self.conn.execute(f"SELECT doc_id FROM documents{where}", params)]

    def added_since(self, iso_ts: str) -> list[DocumentRecord]:
        rows = self.conn.execute(
            "SELECT * FROM documents WHERE added_at > ? ORDER BY added_at", (iso_ts,))
        return [self._row_to_record(r) for r in rows]

    def needs_indexing(self, collection: str) -> list[str]:
        """Docs never indexed in this collection, or whose content changed since."""
        rows = self.conn.execute(
            """SELECT d.doc_id FROM documents d
               LEFT JOIN indexed i ON i.doc_id = d.doc_id AND i.collection = ?
               WHERE i.doc_id IS NULL OR i.content_hash != d.content_hash""",
            (collection,),
        )
        return [r[0] for r in rows]

    def is_indexed(self, doc_id: str, collection: str) -> bool:
        return self.conn.execute("SELECT 1 FROM indexed WHERE doc_id = ? AND collection = ?",
                                 (doc_id, collection)).fetchone() is not None

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
