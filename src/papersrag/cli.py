"""Command line: ``rag <command>``. Run ``rag --help`` for the list."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Optional

import typer

from papersrag.ingestion.catalog import DocFilter

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="Personal reading RAG: add papers, ask cited questions, track evals.")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation: run, history, seed.")
app.add_typer(eval_app, name="eval")

_APP = None


def get_app():
    """Single place the CLI builds the App; tests monkeypatch this."""
    global _APP
    if _APP is None:
        from papersrag.app import App

        _APP = App()
    return _APP


def _rec(id_prefix: str):
    a = get_app()
    rec = a.catalog.get(id_prefix) or a.catalog.find_by_prefix(id_prefix)
    if rec is None:
        typer.echo(f"No unique document matches '{id_prefix}'.", err=True)
        raise typer.Exit(1)
    return rec


def _filter(tags, unread, author, year_from, year_to) -> DocFilter | None:
    f = DocFilter(tags=tags or None, read=False if unread else None, author=author,
                  year_from=year_from, year_to=year_to)
    return None if f.is_empty() else f


Tags = Annotated[Optional[list[str]], typer.Option("--tag", "-t", help="Tag (repeatable).")]
Unread = Annotated[bool, typer.Option("--unread", help="Only unread documents.")]
Author = Annotated[Optional[str], typer.Option(help="Author substring.")]
YFrom = Annotated[Optional[int], typer.Option("--from", help="From year.")]
YTo = Annotated[Optional[int], typer.Option("--to", help="To year.")]


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False):
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING)


# ---- library ---------------------------------------------------------------
@app.command()
def add(items: Annotated[list[str], typer.Argument(help="PDF paths or URLs.")],
        tag: Tags = None,
        no_index: Annotated[bool, typer.Option("--no-index")] = False):
    """Add PDFs or URLs to the library and index them (one command)."""
    a = get_app()
    for item in items:
        try:
            rec, created, n = a.add(item, tags=tag, index=not no_index)
        except Exception as exc:
            typer.echo(f"FAILED {item}: {exc}", err=True)
            continue
        state = "added" if created else "exists"
        chunks = f", {n} chunks" if n is not None else ""
        typer.echo(f"{state} {rec.doc_id[:10]}  {rec.title or '(untitled)'}{chunks}")


@app.command("import-papers")
def import_papers_cmd(bib: Path, pdf_dir: Annotated[Optional[Path], typer.Argument()] = None,
                      tag: Tags = None):
    """Import a ReadCube Papers export (BibTeX + folder of PDFs), then index."""
    from papersrag.ingestion.papers_import import import_papers

    a = get_app()
    rep = import_papers(a.library, bib, pdf_dir, tags=tag)
    typer.echo(f"added {len(rep.added)}, already present {len(rep.existing)}, "
               f"unmatched {len(rep.unmatched)}, errors {len(rep.errors)}")
    for u in rep.unmatched:
        typer.echo(f"  unmatched: {u}")
    for e in rep.errors:
        typer.echo(f"  error: {e}")
    done = a.indexer.index_pending()
    typer.echo(f"indexed {len(done)} documents")


@app.command("import-readcube")
def import_readcube_cmd(
        export_dir: Annotated[Path, typer.Argument(help="Folder with papers_extracted.jsonl "
                                                   "(+ papers_classified.jsonl, summaries/).")],
        try_doi: Annotated[bool, typer.Option("--try-doi", help="Try DOI links for PDFs.")] = False,
        limit: Annotated[Optional[int], typer.Option()] = None):
    """Import the whole ReadCube Papers library exported by papers-classifier."""
    from papersrag.ingestion.readcube_import import import_readcube

    a = get_app()
    rep = import_readcube(a.library, export_dir, try_doi=try_doi, limit=limit,
                          progress=lambda m: typer.echo(f"  {m}"))
    typer.echo(f"full text {len(rep.full_text)}, abstract only {len(rep.abstract_only)}, "
               f"already present {len(rep.existing)}, skipped {len(rep.skipped)}, "
               f"errors {len(rep.errors)}, summaries imported {rep.summaries}")
    for s in rep.skipped:
        typer.echo(f"  skipped: {s}")
    for e in rep.errors:
        typer.echo(f"  error: {e}", err=True)
    done = a.indexer.index_pending(lambda d, n: None)
    typer.echo(f"indexed {len(done)} documents")


def _readcube_auth_path() -> Path:
    from papersrag.config import Settings

    return Settings().data_dir / "readcube_auth.json"


@app.command("readcube-login")
def readcube_login(
        from_file: Annotated[Optional[Path], typer.Option(
            help="File holding a DevTools 'Copy as cURL (bash)' of a sync.readcube.com "
                 "request. Omit to paste on stdin (end with Ctrl+D, or Ctrl+Z Enter on "
                 "Windows).")] = None,
        from_classifier: Annotated[Optional[Path], typer.Option(
            help="Reuse papers-classifier's .papers_auth.json instead.")] = None,
        collection_id: Annotated[Optional[str], typer.Option(
            help="Library (collection) id, if the cURL URL does not contain it.")] = None):
    """Save your ReadCube web session (cookies only, read-only use) for sync-readcube."""
    import json
    import sys

    from papersrag.ingestion.readcube_sync import ReadCubeAuth, parse_curl

    if from_classifier:
        d = json.loads(from_classifier.read_text(encoding="utf-8"))
        auth = ReadCubeAuth(**{k: d[k] for k in ("cookie_header", "client_id",
                                                 "client_version", "user_agent") if k in d})
    else:
        text = from_file.read_text(encoding="utf-8") if from_file else sys.stdin.read()
        try:
            auth = parse_curl(text)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from None
    auth.collection_id = collection_id or auth.collection_id
    path = _readcube_auth_path()
    auth.save(path)
    col = auth.collection_id or "NOT SET: pass --collection-id"
    typer.echo(f"saved to {path} (collection {col})")


@app.command("sync-readcube")
def sync_readcube_cmd(
        export_dir: Annotated[Path, typer.Option(help="Where the ReadCube export lives "
                                                 "(shared with import-readcube).")]
        = Path("data/readcube"),
        topics: Annotated[bool, typer.Option(help="Give new papers topic tags.")] = True):
    """Pull new items from your ReadCube Papers library, import and index them."""
    from papersrag.ingestion.readcube_import import import_readcube
    from papersrag.ingestion.readcube_sync import AuthError, ReadCubeAuth, SyncClient, \
        sync_extract

    auth = ReadCubeAuth.load(_readcube_auth_path())
    if not auth.collection_id:
        raise typer.BadParameter("No collection id saved; rerun readcube-login "
                                 "with --collection-id.")
    try:
        rep = sync_extract(SyncClient(auth), auth.collection_id, export_dir)
    except AuthError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(f"ReadCube: {rep.total} items, {len(rep.new_ids)} new since last sync")
    a = get_app()
    imp = import_readcube(a.library, export_dir, progress=lambda m: typer.echo(f"  {m}"))
    typer.echo(f"added: full text {len(imp.full_text)}, abstract only {len(imp.abstract_only)}; "
               f"skipped {len(imp.skipped)}, errors {len(imp.errors)}")
    for s in imp.skipped:
        typer.echo(f"  skipped: {s}")
    for e in imp.errors:
        typer.echo(f"  error: {e}", err=True)
    done = a.indexer.index_pending(lambda d, n: None)
    typer.echo(f"indexed {len(done)} documents")
    if topics and imp.added:
        _label_topics(a, imp.added, apply=True)


def _label_topics(a, doc_ids, apply: bool) -> None:
    from papersrag.personal.docvectors import document_vectors
    from papersrag.personal.topics import label_untagged

    vecs = document_vectors(a.qdrant, a.index_config.collection_name)
    for s in label_untagged(a.catalog, vecs, doc_ids=doc_ids, apply=apply):
        title = a.catalog.get(s.doc_id).title[:60]
        typer.echo(f"  {title:60}  " + ", ".join(f"{t} ({w:.0%})" for t, w in s.topics))


@app.command("topics")
def topics_cmd(apply: Annotated[bool, typer.Option("--apply", help="Write the tags.")] = False):
    """Suggest topic:* tags for papers that have none, from their labelled neighbours."""
    a = get_app()
    _label_topics(a, None, apply=apply)
    if not apply:
        typer.echo("(dry run: pass --apply to write these tags)")


@app.command("list")
def list_cmd(tag: Tags = None, unread: Unread = False, author: Author = None,
             year_from: YFrom = None, year_to: YTo = None,
             limit: Annotated[int, typer.Option()] = 50):
    """List documents."""
    a = get_app()
    for r in a.catalog.list(_filter(tag, unread, author, year_from, year_to), limit=limit):
        mark = " " if r.read else "*"
        typer.echo(f"{mark} {r.doc_id[:10]}  {r.year or '----'}  {r.title[:70]:70}  "
                   f"{','.join(r.tags)}")
    typer.echo(f"({a.catalog.count()} documents; * = unread)")


@app.command()
def show(doc_id: str):
    """Show one document's metadata and summary."""
    r = _rec(doc_id)
    typer.echo(r.model_dump_json(indent=2))


@app.command()
def read(doc_id: str, unread: Annotated[bool, typer.Option("--unread")] = False):
    """Mark a document as read (or --unread)."""
    r = _rec(doc_id)
    get_app().catalog.set_read(r.doc_id, not unread)
    typer.echo(f"{'unread' if unread else 'read'}: {r.title}")


@app.command()
def tag(doc_id: str, tags: list[str], remove: Annotated[bool, typer.Option("--remove")] = False):
    """Add (or --remove) tags on a document."""
    r = _rec(doc_id)
    c = get_app().catalog
    (c.remove_tags if remove else c.add_tags)(r.doc_id, tags)
    typer.echo(", ".join(c.get(r.doc_id).tags))


@app.command()
def remove(doc_id: str):
    """Remove a document from the catalog, the index and the data folder."""
    a = get_app()
    r = _rec(doc_id)
    a.remove(r.doc_id)
    typer.echo(f"removed {r.title}")


@app.command()
def index(rebuild: Annotated[bool, typer.Option("--rebuild")] = False):
    """Index new/changed documents into the collection for the current config."""
    a = get_app()
    ids = [r.doc_id for r in a.catalog.list()] if rebuild else None
    if ids:
        for d in ids:
            a.indexer.index_document(d)
        typer.echo(f"re-indexed {len(ids)} documents")
    else:
        done = a.indexer.index_pending(lambda d, n: typer.echo(f"  {d[:10]}: {n} chunks"))
        typer.echo(f"indexed {len(done)} documents")
    typer.echo(f"collection {a.index_config.collection_name}: {a.indexer.count()} chunks")


# ---- asking ----------------------------------------------------------------
def _print_answer(ans, show_passages: bool = False):
    typer.echo(ans.answer)
    if ans.citations:
        typer.echo("\nSources:\n" + ans.sources_markdown())
    if ans.invalid_keys:
        typer.echo(f"\nWarning: answer cited unknown sources {ans.invalid_keys}; "
                   "treat those sentences as unsupported.", err=True)
    if show_passages:
        for d in ans.passages:
            typer.echo(f"\n--- [{d.metadata['key']}] {d.metadata['title']} p.{d.metadata['page']}"
                       f"\n{d.page_content[:500]}")


@app.command()
def ask(question: str, tag: Tags = None, unread: Unread = False, author: Author = None,
        year_from: YFrom = None, year_to: YTo = None,
        passages: Annotated[bool, typer.Option("--passages")] = False):
    """Ask a question across the library (cited RAG)."""
    _print_answer(get_app().ask(question, filter=_filter(tag, unread, author, year_from,
                                                         year_to)), passages)


@app.command()
def agent(question: str):
    """Ask the library agent (multi-step search with metadata filters)."""
    from papersrag.agent.agent import ask_agent

    _print_answer(ask_agent(get_app().agent(), question))


@app.command()
def chat():
    """Interactive session with the Deep Agents reading assistant."""
    from langgraph.checkpoint.memory import InMemorySaver

    from papersrag.agent.agent import collect_passages
    from papersrag.generation.citations import extract_keys, resolve
    from papersrag.indexing.store import lookup_keys
    from papersrag.generation.rag import message_text
    from papersrag.personal.assistant import build_assistant

    assistant = build_assistant(get_app(), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "cli"}}
    typer.echo("Reading assistant. Empty line to quit.")
    while (q := typer.prompt(">", default="", show_default=False)).strip():
        state = assistant.invoke({"messages": [{"role": "user", "content": q}]}, config=cfg)
        text = message_text(state["messages"][-1])
        passages = collect_passages(state["messages"])
        # Keys cited from the paper-reader subagent's searches are not in our
        # message history (subagents keep their own), so look them up in the store.
        known = {d.metadata["key"] for d in passages}
        missing = [k for k in extract_keys(text) if k not in known]
        passages += lookup_keys(get_app().qdrant, get_app().index_config.collection_name, missing)
        cites, invalid = resolve(text, passages)
        typer.echo(text)
        for c in {c.key: c for c in cites}.values():
            typer.echo(f"  {c.label()}")
        if invalid:
            typer.echo(f"  Warning: unknown sources cited {invalid}; treat as unsupported.",
                       err=True)


# ---- personal layer --------------------------------------------------------
@app.command()
def summarize(doc_id: str, force: Annotated[bool, typer.Option("--force")] = False):
    """Summarise a document (cached in the catalog)."""
    from papersrag.personal.summaries import summarize as _s

    a = get_app()
    typer.echo(_s(a.library, a.llm, _rec(doc_id).doc_id, force=force))


@app.command()
def related(doc_id: str, n: int = 5):
    """Documents related to a given one."""
    from papersrag.personal.docvectors import document_vectors
    from papersrag.personal.recommend import related as _related

    a = get_app()
    vecs = document_vectors(a.qdrant, a.index_config.collection_name)
    for s in _related(_rec(doc_id).doc_id, vecs, a.catalog, n):
        typer.echo(f"{s.score:.2f}  {s.record.doc_id[:10]}  {s.record.title}")


@app.command("next")
def next_cmd(n: int = 5):
    """What to read next."""
    from papersrag.personal.docvectors import document_vectors
    from papersrag.personal.recommend import read_next

    a = get_app()
    vecs = document_vectors(a.qdrant, a.index_config.collection_name)
    for s in read_next(vecs, a.catalog, n):
        typer.echo(f"{s.score:.2f}  {s.record.doc_id[:10]}  {s.record.title}  ({s.reason})")


@app.command()
def themes(question: Annotated[Optional[str], typer.Argument()] = None,
           rebuild: Annotated[bool, typer.Option("--rebuild")] = False):
    """Library themes (GraphRAG-lite). With a question: answer it from the themes."""
    from papersrag.personal import themes as th
    from papersrag.personal.docvectors import document_vectors
    from papersrag.personal.summaries import summarize as _s

    a = get_app()
    col = a.index_config.collection_name
    if rebuild or not th.load_themes(a.catalog, col):
        for r in a.catalog.list():
            _s(a.library, a.llm, r.doc_id)
        th.save_themes(a.catalog, col, th.build_themes(document_vectors(a.qdrant, col),
                                                       a.catalog, a.llm))
    ts = th.load_themes(a.catalog, col)
    if question:
        typer.echo(th.answer_global(question, ts, a.catalog, a.llm))
        return
    for t in ts:
        typer.echo(f"[{t.id}] {t.name} ({len(t.doc_ids)} docs)\n    {t.description}")


@app.command("arxiv-scan")
def arxiv_scan(top: Annotated[int, typer.Option(help="How many to show.")] = 15,
               add: Annotated[int, typer.Option(help="Add the top N to the library.")] = 0,
               min_score: Annotated[float, typer.Option()] = 0.0,
               query: Annotated[str, typer.Option(help="Extra arXiv query, e.g. 'abs:volatility'.")] = "",
               category: Annotated[Optional[list[str]], typer.Option("--cat")] = None):
    """Find new arXiv papers relevant to your library; export a .bib for Papers."""
    from papersrag.discovery import arxiv
    from papersrag.personal.docvectors import document_vectors

    a = get_app()
    cats = category or a.settings.arxiv_categories
    papers = arxiv.filter_new(arxiv.fetch_recent(cats, a.settings.arxiv_max_results, query),
                              a.catalog)
    vecs = document_vectors(a.qdrant, a.index_config.collection_name)
    ranked = [p for p in arxiv.score_papers(papers, a.embeddings, vecs, a.catalog)
              if p.score >= min_score][:top]
    arxiv.remember(ranked, a.catalog)  # only what you were shown; the rest can resurface
    for p in ranked:
        typer.echo(f"{p.score:.3f}  {p.arxiv_id:12}  {p.title[:80]}")
    if not ranked:
        typer.echo("No new relevant papers.")
        return
    path = arxiv.write_export(ranked, a.settings.exports_dir)
    typer.echo(f"\nBibTeX for Papers: {path}")
    for p in ranked[:add]:
        rec, _, n = a.add(p.abs_url, tags=["arxiv-scan"], overrides=arxiv.overrides(p))
        typer.echo(f"added {rec.doc_id[:10]} {rec.title} ({n} chunks)")


@app.command()
def digest(scan_arxiv: Annotated[bool, typer.Option("--arxiv")] = False):
    """Write the digest of new documents, related links and what to read next."""
    from papersrag.personal.digest import build_digest, write_digest

    a = get_app()
    papers = None
    if scan_arxiv:
        from papersrag.discovery import arxiv
        from papersrag.personal.docvectors import document_vectors

        found = arxiv.filter_new(arxiv.fetch_recent(a.settings.arxiv_categories,
                                                    a.settings.arxiv_max_results), a.catalog)
        vecs = document_vectors(a.qdrant, a.index_config.collection_name)
        papers = arxiv.score_papers(found, a.embeddings, vecs, a.catalog)[:10]
        arxiv.remember(papers, a.catalog)
    path = write_digest(a, build_digest(a, papers))
    typer.echo(f"digest written to {path}")


# ---- evals -----------------------------------------------------------------
DEFAULT_EVALS = Path("evals/questions.yaml")


@eval_app.command("seed")
def eval_seed(path: Path = DEFAULT_EVALS):
    """Add the eval set's seed papers to the library."""
    from papersrag.evals.dataset import load_evalset

    for url in load_evalset(path).seed:
        add([url], tag=["eval-seed"])


@eval_app.command("run")
def eval_run(target: Annotated[str, typer.Option(help="retrieval | rag | agent")] = "rag",
             path: Path = DEFAULT_EVALS, k: int = 10,
             only: Annotated[Optional[list[str]], typer.Option()] = None,
             langsmith: Annotated[bool, typer.Option("--langsmith")] = False):
    """Run the eval set; store the run and append the score to history."""
    from papersrag.evals.dataset import load_evalset
    from papersrag.evals.runner import load_history, run_eval, save_run

    a = get_app()
    es = load_evalset(path)
    if langsmith:
        from papersrag.evals.langsmith_sync import run_langsmith_experiment

        run_langsmith_experiment(a, es)
    prev = load_history(a.settings.evals_dir, target)
    run = run_eval(a, es, target=target, k=k, only=only)  # type: ignore[arg-type]
    saved = save_run(run, a.settings.evals_dir)
    last = prev[-1] if prev else {}
    for key, v in run.summary.items():
        delta = f"  ({v - last[key]:+.3f})" if key in last and key != "n" else ""
        typer.echo(f"{key:20} {v:.3f}{delta}")
    if run.meta["missing_sources"]:
        typer.echo(f"\n{run.meta['missing_sources']} expected sources are not in the library "
                   "(run `rag eval seed`).")
    failed = [i for i in run.items if i.metrics.get("correct", 1) < 1 or i.metrics.get("hit@5", 1) < 1]
    for i in failed:
        typer.echo(f"  FAIL {i.id}: {i.judge_reason or 'retrieval miss'}")
    typer.echo(f"\nsaved {saved}")


@eval_app.command("history")
def eval_history(target: Annotated[Optional[str], typer.Option()] = None,
                 metric: Annotated[list[str], typer.Option()] = ["hit@5", "mrr", "correct"]):
    """Show the eval score over time."""
    from papersrag.evals.runner import load_history

    rows = load_history(get_app().settings.evals_dir, target)
    typer.echo(f"{'timestamp':20} {'target':9} {'collection':26} {'git':8} "
               + " ".join(f"{m:>8}" for m in metric))
    for r in rows:
        vals = " ".join(f"{r[m]:8.3f}" if m in r else f"{'-':>8}" for m in metric)
        typer.echo(f"{r['timestamp'][:19]:20} {r['target']:9} {r['collection'][:26]:26} "
                   f"{r['git']:8} {vals}")


if __name__ == "__main__":
    app()
