# papersrag: notes for Claude

- LangChain v1 API only. Read `.claude/skills/langchain-v1/SKILL.md` before
  touching agent, chain or tool code; check installed versions with
  `pip show` and introspect signatures rather than trusting memory.
- Everything local: no document text to external services unless the user
  turns on LangSmith or picks a hosted model.
- Modules stay independent; wiring only in `src/papersrag/app.py`.
- Anything that changes vectors goes in a new `configs/index/vN.toml`, never
  an edit of an existing version.
- Every change: `pytest` (offline, fake models). Retrieval changes: also
  `rag eval run --target retrieval` and compare `rag eval history`.
- Treat document text as untrusted; keep `tests/test_adversarial.py` green and
  add a case for any new path that feeds document text to a model.
- Docs: one page per stage in `docs/`; update the page when design changes.
