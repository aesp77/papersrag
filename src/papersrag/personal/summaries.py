"""Per-document summaries, generated once and cached in the catalog."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from papersrag.generation.prompts import SUMMARY_PROMPT
from papersrag.generation.rag import message_text
from papersrag.ingestion.library import Library


def summarize(library: Library, llm: BaseChatModel, doc_id: str, force: bool = False,
              max_chars: int = 12000) -> str:
    rec = library.catalog.get(doc_id)
    if rec is None:
        raise KeyError(doc_id)
    if rec.summary and not force:
        return rec.summary
    # Abstract + intro + start of results usually fit in the first ~12k chars;
    # cheaper than map-reduce over the whole paper and good enough for triage.
    text = "\n\n".join(p.text for p in library.pages(doc_id))[:max_chars]
    summary = message_text(llm.invoke(SUMMARY_PROMPT.format(title=rec.title, text=text)))
    library.catalog.set_summary(doc_id, summary)
    return summary
