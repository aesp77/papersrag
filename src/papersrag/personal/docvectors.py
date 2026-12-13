"""Document-level vectors: the mean of a document's chunk vectors.

Cheap (no extra model calls: the vectors are already in Qdrant) and good
enough for "related papers" and "what to read next". Used by related.py,
recommend.py, themes.py and the arXiv scanner.
"""

from __future__ import annotations

import math

from qdrant_client import QdrantClient

from papersrag.indexing.store import DENSE


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def document_vectors(client: QdrantClient, collection: str) -> dict[str, list[float]]:
    sums: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=512, offset=offset,
                                       with_payload=["metadata.doc_id"], with_vectors=[DENSE])
        for p in points:
            doc_id = p.payload["metadata"]["doc_id"]
            vec = p.vector[DENSE] if isinstance(p.vector, dict) else p.vector
            if doc_id not in sums:
                sums[doc_id], counts[doc_id] = list(vec), 1
            else:
                s = sums[doc_id]
                for i, x in enumerate(vec):
                    s[i] += x
                counts[doc_id] += 1
        if offset is None:
            break
    return {d: _norm([x / counts[d] for x in s]) for d, s in sums.items()}


def nearest(target: list[float], vectors: dict[str, list[float]], n: int,
            exclude: set[str] = frozenset()) -> list[tuple[str, float]]:
    scored = [(d, cosine(target, v)) for d, v in vectors.items() if d not in exclude]
    return sorted(scored, key=lambda x: x[1], reverse=True)[:n]


def centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    return _norm([sum(col) / len(vectors) for col in zip(*vectors)])
