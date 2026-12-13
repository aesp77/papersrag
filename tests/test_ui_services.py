from papersrag.ui import services


def test_library_frame_and_tags(loaded_app):
    df = services.library_frame(loaded_app)
    assert len(df) == 3 and set(services.all_tags(loaded_app)) == {"finance", "ml"}


def test_answer_payload(loaded_app):
    p = services.answer_payload(loaded_app.ask("What BLEU score does the big transformer get?"))
    assert p["grounded"] and p["sources"][0]["title"] == "Attention Is All You Need"


def test_history_frame_empty(loaded_app):
    assert services.history_frame(loaded_app).empty
