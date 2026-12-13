"""Eval dataset: hand-written questions with reference answers and the
documents that should be retrieved."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from papersrag.ingestion.catalog import Catalog, DocFilter

Kind = Literal["fact", "multi", "unanswerable", "filter", "injection"]


class SourceRef(BaseModel):
    arxiv: str | None = None
    doi: str | None = None
    title: str | None = None  # case-insensitive substring


class EvalItem(BaseModel):
    id: str
    question: str
    answer: str
    sources: list[SourceRef] = Field(default_factory=list)
    kind: Kind = "fact"
    filter: DocFilter | None = None


class EvalSet(BaseModel):
    seed: list[str] = Field(default_factory=list)
    questions: list[EvalItem]


def load_evalset(path: str | Path) -> EvalSet:
    return EvalSet.model_validate(yaml.safe_load(Path(path).read_text()))


def resolve_sources(refs: list[SourceRef], catalog: Catalog) -> list[str | None]:
    """Map each reference to a doc_id in the library (None = not in library)."""
    out: list[str | None] = []
    all_docs = None
    for r in refs:
        rec = None
        if r.arxiv:
            rec = catalog.find_by_arxiv(r.arxiv)
        if rec is None and r.doi:
            rec = catalog.find_by_doi(r.doi)
        if rec is None and r.title:
            all_docs = all_docs or catalog.list()
            rec = next((d for d in all_docs if r.title.lower() in d.title.lower()), None)
        out.append(rec.doc_id if rec else None)
    return out
