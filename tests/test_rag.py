from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from papersrag.generation.citations import extract_keys, resolve
from papersrag.generation.prompts import NOT_FOUND
from papersrag.ingestion.catalog import DocFilter


def doc(key, title="T"):
    return Document("Title: T\n\nbody", metadata={"key": key, "doc_id": "d", "title": title,
                                                    "page": 3, "source": "/x"})


def test_extract_keys_handles_groups_and_dedup():
    text = "A [aaaaaaaa]. B [bbbbbbbb, aaaaaaaa]; C [not-a-key] [cccccccc;dddddddd]"
    assert extract_keys(text) == ["aaaaaaaa", "bbbbbbbb", "cccccccc", "dddddddd"]


def test_resolve_flags_unknown_keys():
    cites, invalid = resolve("x [aaaaaaaa] y [ffffffff]", [doc("aaaaaaaa")])
    assert [c.key for c in cites] == ["aaaaaaaa"] and invalid == ["ffffffff"]
    assert cites[0].label() == "[aaaaaaaa] T, p. 3"


def test_rag_answer_is_cited_to_the_right_page(loaded_app):
    ans = loaded_app.ask("What BLEU score does the big transformer get on WMT 2014?")
    assert ans.grounded
    c = ans.citations[0]
    assert c.title == "Attention Is All You Need" and c.page == 2
    assert "28.4" in ans.answer


def test_no_passages_means_no_llm_call(loaded_app):
    llm = loaded_app.llm
    llm.calls.clear()
    ans = loaded_app.ask("anything", filter=DocFilter(tags=["no-such-tag"]))
    assert ans.answer == NOT_FOUND and not ans.found
    assert llm.calls == []  # filter excluded everything: no rewrite, no generation


def test_hallucinated_citation_is_not_shown_as_source(make_app, corpus_dir):
    app = make_app(respond=lambda m: AIMessage("Volatility is rough [12345678]."))
    app.add(str(corpus_dir / "volatility.pdf"))
    ans = app.ask("is volatility rough?")
    assert ans.citations == [] and ans.invalid_keys == ["12345678"] and not ans.grounded


def test_think_tags_are_stripped(make_app, corpus_dir):
    def respond(msgs):
        return AIMessage("<think>secret reasoning</think>" + "It is rough.")
    app = make_app(respond=respond)
    app.add(str(corpus_dir / "volatility.pdf"))
    assert app.ask("volatility?").answer == "It is rough."
