"""Citation formatting and checking.

The LLM sees each passage labelled with a short key like ``[3f2a9c1b]`` and
must cite those keys inline. We then parse the keys out of the answer and
resolve them against the passages we actually supplied. A key that was not
supplied (hallucinated, or planted by a malicious document) is reported as
invalid instead of being shown as a source.

Why inline text keys instead of structured output? It works with any chat
model, small local ones included, streams naturally, and keeps the claim and
its source next to each other, which makes grounding checks easy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document

_KEY = re.compile(r"\[([0-9a-f]{8}(?:\s*[,;]\s*[0-9a-f]{8})*)\]")


@dataclass
class Citation:
    key: str
    doc_id: str
    title: str
    page: int | None
    source: str
    snippet: str

    def label(self) -> str:
        page = f", p. {self.page}" if self.page else ""
        return f"[{self.key}] {self.title}{page}"


def _strip_title_header(text: str) -> str:
    return text.split("\n\n", 1)[1] if text.startswith("Title: ") and "\n\n" in text else text


_TAG = re.compile(r"</?\s*passage[^>]*>", re.I)


def neutralise(text: str) -> str:
    """A document must not be able to close its own <passage> wrapper and
    smuggle text that looks like it comes from outside the passage."""
    return _TAG.sub("[tag removed]", text)


def format_passages(docs: list[Document]) -> str:
    blocks = []
    for d in docs:
        m = d.metadata
        authors = neutralise(", ".join(m.get("authors") or [])[:120])
        page = f", page {m['page']}" if m.get("page") else ""
        head = f"[{m['key']}] {neutralise(m.get('title', ''))} ({authors}; {neutralise(str(m.get('year') or 'n.d.'))}){page}"
        body = neutralise(_strip_title_header(d.page_content))
        blocks.append(f"<passage key=\"{m['key']}\">\n{head}\n{body}\n</passage>")
    return "\n\n".join(blocks)


def extract_keys(text: str) -> list[str]:
    keys: list[str] = []
    for group in _KEY.findall(text):
        for k in re.split(r"\s*[,;]\s*", group):
            if k not in keys:
                keys.append(k)
    return keys


def resolve(answer: str, docs: list[Document]) -> tuple[list[Citation], list[str]]:
    by_key = {d.metadata["key"]: d for d in docs}
    cites, invalid = [], []
    for k in extract_keys(answer):
        d = by_key.get(k)
        if d is None:
            invalid.append(k)
            continue
        m = d.metadata
        cites.append(Citation(key=k, doc_id=m["doc_id"], title=m.get("title", ""),
                              page=m.get("page"), source=m.get("source", ""),
                              snippet=_strip_title_header(d.page_content)[:300]))
    return cites, invalid
