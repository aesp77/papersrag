---
name: add-eval-question
description: Add a question to evals/questions.yaml from a paper in the library. Use when the user wants to grow the eval set or a real question failed.
---

1. Find the paper: `rag list` / `rag show <id>`; read the passage with
   `rag ask "<question>" --passages`.
2. Write the reference answer from the paper text, not from memory. Keep it
   one or two sentences with the key number or term.
3. Reference the source by `arxiv`, `doi` or a distinctive `title` substring.
4. Pick `kind`: fact, multi (several sources), unanswerable (answer
   NOT_FOUND, sources []), filter (add a `filter:` block), injection.
5. Ids are kebab-case and unique; `pytest tests/test_evals.py` validates the file.
6. Keep the set at 15-25 questions; replace weak ones rather than growing forever.
