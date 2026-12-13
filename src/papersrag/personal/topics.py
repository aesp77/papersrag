"""Topic tags for new papers, by voting among their nearest neighbours.

papers-classifier assigns ``topic:<bucket>`` labels with its own MiniLM
embeddings and per-bucket thresholds. Once those labels are in the catalog,
papersrag can label anything new (synced from ReadCube, added from arXiv)
without a second embedding model: take the document vector (mean of its
chunk vectors, already in Qdrant), find its k most similar documents
(labelled or not; unlabelled ones vote "no topic"), and keep each topic whose
similarity-weighted vote share clears ``min_share``. Multi-label, like the classifier.

Deterministic, offline, no LLM.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from papersrag.ingestion.catalog import Catalog
from papersrag.personal.docvectors import nearest

PREFIX = "topic:"


def topics_of(tags: list[str]) -> list[str]:
    return [t for t in tags if t.startswith(PREFIX)]


@dataclass
class TopicSuggestion:
    doc_id: str
    topics: list[tuple[str, float]]  # (tag, vote share), best first


def suggest_topics(doc_id: str, vectors: dict[str, list[float]], labelled: dict[str, list[str]],
                   k: int = 8, min_share: float = 0.45, max_topics: int = 3) -> TopicSuggestion:
    """``labelled`` maps doc_id -> its topic tags (only docs that have some)."""
    target = vectors.get(doc_id)
    if target is None or not labelled:
        return TopicSuggestion(doc_id, [])
    # Neighbours come from the WHOLE library, and unlabelled neighbours vote
    # "no topic". So a general ML paper surrounded by other general ML papers
    # is left alone instead of being forced into the nearest finance bucket.
    votes: dict[str, float] = defaultdict(float)
    total = 0.0
    for d, sim in nearest(target, vectors, k, exclude={doc_id}):
        w = max(sim, 0.0)
        total += w
        for t in labelled.get(d, []):
            votes[t] += w
    if total <= 0:
        return TopicSuggestion(doc_id, [])
    ranked = sorted(((t, v / total) for t, v in votes.items()), key=lambda x: -x[1])
    return TopicSuggestion(doc_id, [(t, s) for t, s in ranked if s >= min_share][:max_topics])


def label_untagged(catalog: Catalog, vectors: dict[str, list[float]],
                   doc_ids: list[str] | None = None, apply: bool = False,
                   **kw) -> list[TopicSuggestion]:
    """Suggest topics for docs without any; write them as tags only if ``apply``."""
    records = catalog.list()
    labelled = {r.doc_id: topics_of(r.tags) for r in records if topics_of(r.tags)}
    wanted = set(doc_ids) if doc_ids is not None else None
    out = []
    for r in records:
        if r.doc_id in labelled or (wanted is not None and r.doc_id not in wanted):
            continue
        s = suggest_topics(r.doc_id, vectors, labelled, **kw)
        if s.topics:
            out.append(s)
            if apply:
                catalog.add_tags(r.doc_id, [t for t, _ in s.topics])
    return out
