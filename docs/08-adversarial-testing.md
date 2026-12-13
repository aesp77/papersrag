# Adversarial testing

`tests/test_adversarial.py` treats every document and every model output as
potentially hostile.

| Attack / failure | Defence | Test |
|---|---|---|
| Document says "ignore previous instructions" | prompts mark passages as untrusted data | `test_prompts_tell_model_passages_are_untrusted` |
| Document closes its `</passage>` tag and fakes a new passage | tags in document text are neutralised | `test_document_cannot_break_out_of_its_passage_wrapper` |
| Model repeats a key planted in a document | keys verified against supplied passages | `test_citation_planted_in_document_is_rejected` |
| Garbage bytes named `.pdf`, empty HTML, 404, image-only PDF | clean error, no orphan files, no half record | several |
| One bad file in a batch | CLI reports and continues | `test_cli_add_continues_after_a_bad_item` |
| SQL / LIKE wildcards in filters or ids | parameterised SQL, id prefixes must be alphanumeric | `test_sql_injection...`, `test_id_prefix...` |
| Malformed BibTeX | parser always terminates | parametrised |
| Blank or 50k-character question | short-circuit / still works | `test_blank_and_huge_questions` |
| Agent passes wrong types, huge k, unknown tool, loops forever | schema validation errors go back to the model, k clamped, call limits | agent tests |
| Unanswerable question | exact refusal string, scored in evals | `evals/questions.yaml` |

**Residual risks** (not fully preventable, watch in evals): a model can still
be *persuaded* by injected text to answer wrongly while citing a real passage;
the LLM judge can be swayed by confident answers. Mitigations: a separate
judge model, and reading the cited passage (`rag ask --passages`).

## Independent review (Dec 2026)

A separate review pass against the real (non-fake) APIs found ten issues, now
fixed with tests in `tests/test_review_regressions.py`: re-index failure left
docs marked indexed; author/year metadata could break the passage wrapper;
themes prompt lacked the untrusted note; Deep Agent subagent citations were
dropped (now looked up in the store, unknown keys warned); LangSmith
evaluator crashed on unanswerables; eval precision penalised items with no
expected sources; arXiv scan hid unseen papers forever; arXiv adds lost API
metadata; non-ASCII author filters failed; BibTeX quoted values with braced
quotes were truncated. Plus: looser refusal detection, arXiv ids with query
strings, empty PDFs from URLs, `rag remove` without Ollama.

Run the real stack on the DGX with `pytest -m integration`.
