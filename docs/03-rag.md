# Stage 3: basic cited RAG

`generation/rag.py` is a LangGraph `StateGraph`:

```
START → retrieve ─(passages)→ generate → verify → END
            ├─(none, 1st try)→ rewrite → retrieve
            └─(none after rewrite / filter excludes all / blank)→ not_found → END
```

- **State** is a `TypedDict`; each node returns a partial update.
- **Conditional edges** route on state; no LLM call happens when nothing was
  retrieved (cheaper and cannot hallucinate).
- **Prompt** (`prompts.py`): answer only from passages, cite keys, exact
  refusal string, passages are untrusted.
- **Verification** (`citations.py`): keys parsed from the answer are resolved
  against the passages supplied *in this run*. `RagAnswer.grounded` = found +
  ≥1 valid citation + no invalid ones.

**Why a graph?** LCEL (`prompt | llm | parser`) is fine for straight lines.
Branching, retries and per-step traces are clearer as a graph, and it is the
same runtime agents use.

**Try next:** a grounding check node (ask the LLM whether each cited sentence
is supported by its passage) and route back to `generate` once if not.
