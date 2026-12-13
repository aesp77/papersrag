"""Smoke tests for the Streamlit UI with Streamlit's AppTest (no browser).
The App is replaced by the fake-model test App."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "streamlit_app"))


@pytest.fixture
def ui(monkeypatch, loaded_app):
    import utils.state as state
    monkeypatch.setattr(state, "get_app", lambda: loaded_app)
    monkeypatch.chdir(ROOT)

    def run(page: str) -> AppTest:
        at = AppTest.from_file(str(ROOT / "streamlit_app" / page), default_timeout=60)
        at.run()
        assert not at.exception, at.exception
        return at
    return run


def test_ask_page_answers_with_sources(ui):
    at = ui("app.py")
    at.text_area[0].input("What BLEU score does the big transformer get on WMT 2014?").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("28.4" in m.value for m in at.markdown)
    assert any("Attention Is All You Need" in e.label for e in at.expander)


@pytest.mark.parametrize("page", ["pages/1_Library.py", "pages/2_Evals.py",
                                  "pages/3_Discover.py", "pages/4_Reading.py"])
def test_pages_render(ui, page):
    ui(page)


def test_retrieval_eval_from_ui(ui, loaded_app):
    at = ui("pages/2_Evals.py")
    next(b for b in at.button if "Run retrieval" in b.label).click().run()
    assert not at.exception
    assert (loaded_app.settings.evals_dir / "history.jsonl").exists()


def test_house_style_is_applied(ui):
    at = ui("app.py")
    css = "".join(m.value for m in at.markdown if "<style>" in m.value)
    assert "--accent: #E8A317" in css and "border-radius: 0" in css
