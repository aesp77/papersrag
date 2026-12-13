"""Scheduled digest: what is new, how it connects, what to read next.

Run ``rag digest`` from cron or a systemd timer (see docs/stage7-personal-agent.md).
State (the time of the last digest) lives in the catalog meta table, so each
run covers only what arrived since the previous one.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from papersrag.ingestion.models import utcnow
from papersrag.personal.docvectors import document_vectors
from papersrag.personal.recommend import read_next, related
from papersrag.personal.summaries import summarize

LAST_KEY = "digest:last"


def build_digest(app, arxiv_papers=None, n_next: int = 5) -> str:
    catalog = app.catalog
    since = catalog.get_meta(LAST_KEY) or "1970-01-01"
    new = catalog.added_since(since)
    vectors = document_vectors(app.qdrant, app.index_config.collection_name)

    lines = [f"# Reading digest, {date.today().isoformat()}", ""]
    lines.append(f"## New in your library ({len(new)})")
    if not new:
        lines.append("Nothing new since the last digest.")
    for rec in new:
        summary = summarize(app.library, app.llm, rec.doc_id)
        lines += ["", f"### {rec.title}", f"{', '.join(rec.authors[:4])} · {rec.year or 'n.d.'}"
                  f" · `{rec.doc_id[:10]}` · {rec.source}", "", summary]
        rel = related(rec.doc_id, vectors, catalog, n=3)
        if rel:
            lines.append("")
            lines.append("Related: " + "; ".join(f"{s.record.title} ({s.score:.2f})" for s in rel))

    lines += ["", "## Read next"]
    for s in read_next(vectors, catalog, n=n_next):
        lines.append(f"- **{s.record.title}** `{s.record.doc_id[:10]}`: {s.reason}")

    if arxiv_papers:
        lines += ["", "## New on arXiv that matches your library"]
        for p in arxiv_papers:
            near = f" (near: {p.nearest[0]})" if p.nearest else ""
            lines.append(f"- [{p.title}]({p.abs_url}) · {p.score:.2f}{near}")
    return "\n".join(lines) + "\n"


def write_digest(app, text: str) -> Path:
    path = app.settings.digests_dir / f"{date.today().isoformat()}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    app.catalog.set_meta(LAST_KEY, utcnow())
    return path
