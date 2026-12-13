"""Related papers and "what to read next".

Read-next score for an unread doc d:
    0.7 * cos(d, centroid of recently read docs) + 0.3 * recency(d)
Recently read = the last N docs marked read. Before anything is read, it
falls back to the centroid of the whole library. Simple, transparent, and
easy to evaluate against what you actually choose to read.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from papersrag.ingestion.catalog import Catalog, DocFilter
from papersrag.ingestion.models import DocumentRecord
from papersrag.personal.docvectors import centroid, cosine, nearest


@dataclass
class Suggestion:
    record: DocumentRecord
    score: float
    reason: str


def related(doc_id: str, vectors: dict[str, list[float]], catalog: Catalog,
            n: int = 5) -> list[Suggestion]:
    if doc_id not in vectors:
        return []
    out = []
    for d, s in nearest(vectors[doc_id], vectors, n, exclude={doc_id}):
        if rec := catalog.get(d):
            out.append(Suggestion(rec, s, f"similarity {s:.2f}"))
    return out


def _recency(rec: DocumentRecord, now: datetime) -> float:
    try:
        added = datetime.fromisoformat(rec.added_at)
    except ValueError:
        return 0.0
    days = max((now - added).days, 0)
    return 1.0 / (1.0 + days / 30.0)


def read_next(vectors: dict[str, list[float]], catalog: Catalog, n: int = 5,
              recent_read: int = 10) -> list[Suggestion]:
    read = catalog.list(DocFilter(read=True), limit=recent_read, order="read_at DESC")
    anchors = [vectors[r.doc_id] for r in read if r.doc_id in vectors]
    basis = "your recent reading" if anchors else "your library as a whole"
    target = centroid(anchors or list(vectors.values()))
    if not target:
        return []
    now = datetime.now(timezone.utc)
    out = []
    for rec in catalog.list(DocFilter(read=False)):
        if rec.doc_id not in vectors:
            continue
        sim = cosine(vectors[rec.doc_id], target)
        score = 0.7 * sim + 0.3 * _recency(rec, now)
        out.append(Suggestion(rec, score, f"close to {basis} ({sim:.2f})"))
    return sorted(out, key=lambda s: s.score, reverse=True)[:n]
