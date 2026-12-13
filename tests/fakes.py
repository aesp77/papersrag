"""Offline stand-ins for Ollama models, so the whole pipeline runs in tests.

* ``BowEmbeddings``: hashing-trick bag of words. Not semantic, but lexical
  overlap gives meaningful rankings, which is all retrieval tests need.
* ``FakeSparse``: same idea as sparse vectors (the BM25 side of hybrid).
* ``ScriptedChat``: a chat model whose reply is computed by a Python function
  of the incoming messages; supports ``bind_tools`` so ``create_agent`` works.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_qdrant import SparseEmbeddings, SparseVector

_TOK = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or to in on for is are was were be by with as at from this that "
           "what which how does do did it its query instruct given".split())


def tokens(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in STOP]


def _h(tok: str, dim: int) -> int:
    return int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim


class BowEmbeddings(Embeddings):
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _e(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in tokens(text.split("Query:", 1)[-1]):
            v[_h(t, self.dim)] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v] if any(v) else [1.0 / math.sqrt(self.dim)] * self.dim

    def embed_documents(self, texts):
        return [self._e(t) for t in texts]

    def embed_query(self, text):
        return self._e(text)


class FakeSparse(SparseEmbeddings):
    def _v(self, text: str) -> SparseVector:
        c = Counter(_h(t, 100_000) for t in tokens(text))
        idx = sorted(c)
        return SparseVector(indices=idx, values=[float(c[i]) for i in idx])

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)


class ScriptedChat(BaseChatModel):
    respond: Callable[[list[BaseMessage]], AIMessage]
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(messages)
        msg = self.respond(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools, **kwargs):
        return self


KEY = re.compile(r'<passage key="([0-9a-f]{8})">')


def cite_first_passage(messages: list[BaseMessage]) -> AIMessage:
    """Answer with the first sentence of the first passage, citing its key."""
    text = messages[-1].content if isinstance(messages[-1].content, str) else ""
    m = KEY.search(text)
    if not m:
        return AIMessage(content="I could not find this in your library.")
    body = text[m.end():].split("\n", 2)[2] if text[m.end():].count("\n") >= 2 else ""
    first = body.split("\n")[0].split(". ")[0].rstrip(".").strip()
    return AIMessage(content=f"{first} [{m.group(1)}].")
