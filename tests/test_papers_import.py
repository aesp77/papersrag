from papersrag.ingestion.papers_import import import_papers, parse_bibtex

BIB = r"""
@comment{exported by Papers}
@article{gatheral2018,
  title = {Volatility is {Rough}},
  author = {Gatheral, Jim and Jaisson, Thibault and Rosenbaum, Mathieu},
  year = {2018}, month = mar,
  doi = {10.1080/14697688.2017.1393551},
  keywords = {rough vol; finance},
}
@inproceedings{vaswani2017,
  title = "Attention Is All You Need",
  author = {Ashish Vaswani and Noam Shazeer},
  year = 2017
}
@misc{missing2020, title = {A Paper Without A PDF}, year = {2020}}
"""


def test_parse_bibtex_fields():
    entries = parse_bibtex(BIB)
    assert [e["ID"] for e in entries] == ["gatheral2018", "vaswani2017", "missing2020"]
    assert entries[0]["title"] == "Volatility is Rough"
    assert entries[1]["title"] == "Attention Is All You Need"
    assert entries[0]["month"] == "mar"


def test_import_matches_pdfs_by_title_and_uses_bib_metadata(app, corpus_dir, tmp_path):
    (corpus_dir / "transformer.pdf").rename(corpus_dir / "Vaswani - 2017 - Attention is all you need.pdf")
    bib = tmp_path / "lib.bib"
    bib.write_text(BIB)
    report = import_papers(app.library, bib, corpus_dir)
    assert len(report.added) == 2 and report.unmatched == ["A Paper Without A PDF"]
    recs = {app.catalog.get(i).title: app.catalog.get(i) for i in report.added}
    att = recs["Attention Is All You Need"]
    assert att.authors == ["Ashish Vaswani", "Noam Shazeer"] and "papers-import" in att.tags
    vol = recs["Volatility is Rough"]  # fuzzy match to "volatility.pdf", bib metadata wins
    assert vol.date == "2018-03" and vol.doi == "10.1080/14697688.2017.1393551"
    assert {"rough vol", "finance"} <= set(vol.tags)
    again = import_papers(app.library, bib, corpus_dir)
    assert again.added == [] and len(again.existing) == 2
