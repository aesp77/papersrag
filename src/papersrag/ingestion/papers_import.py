"""Import a ReadCube Papers library export.

Papers can export the library (or a collection) as BibTeX and export the PDFs
to a folder. ``import_papers(bib, pdf_dir)`` matches each BibTeX entry to a
PDF and adds it with the BibTeX metadata (which is cleaner than what we can
pull out of the PDF itself).

Matching order: the entry's ``file`` field, then DOI in the PDF filename,
then fuzzy title match against filenames. Entries with no PDF but with a URL
or arXiv id are added from the web instead. Anything unmatched is reported.

The exact field names Papers writes were not verifiable from here; the parser
is a tolerant generic BibTeX reader, so check the report on first use.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

from papersrag.ingestion.library import Library


def parse_bibtex(text: str) -> list[dict[str, str]]:
    """Minimal brace-aware BibTeX parser. Returns lowercase field dicts with
    ``ENTRYTYPE`` and ``ID`` keys. Good enough for reference-manager exports."""
    entries: list[dict[str, str]] = []
    i = 0
    while (at := text.find("@", i)) != -1:
        m = re.match(r"@(\w+)\s*\{\s*([^,\s]*)\s*,", text[at:])
        if not m:
            i = at + 1
            continue
        etype, key = m.group(1).lower(), m.group(2)
        j = at + m.end()
        depth, start = 1, at + text[at:].find("{") + 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        body = text[at + m.end(): j - 1]
        i = j
        if etype in ("comment", "preamble", "string"):
            continue
        entry = {"ENTRYTYPE": etype, "ID": key}
        entry.update(_parse_fields(body))
        entries.append(entry)
        del start
    return entries


def _parse_fields(body: str) -> dict[str, str]:
    out: dict[str, str] = {}
    i, n = 0, len(body)
    while i < n:
        m = re.compile(r"\s*([\w\-]+)\s*=\s*").match(body, i)
        if not m:
            break
        name, i = m.group(1).lower(), m.end()
        if i < n and body[i] == "{":
            depth, j = 1, i + 1
            while j < n and depth:
                depth += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            value, i = body[i + 1: j - 1], j
        elif i < n and body[i] == '"':
            depth, j = 0, i + 1  # closing quote only counts outside braces: G{\"o}del
            while j < n and not (body[j] == '"' and depth == 0):
                depth += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            value, i = body[i + 1: j], j + 1
        else:
            m2 = re.compile(r"[^,]*").match(body, i)
            value, i = m2.group(0).strip(), m2.end()
        value = re.sub(r"\\[\"'`^~=.]\s*", "", value)  # drop LaTeX accent commands
        out[name] = re.sub(r"\s+", " ", value.replace("{", "").replace("}", "")).strip()
        i = body.find(",", i) + 1 if "," in body[i:] else n
    return out


def bib_to_overrides(entry: dict[str, str]) -> dict:
    authors = [_flip(a) for a in re.split(r"\s+and\s+", entry.get("author", "")) if a.strip()]
    date = entry.get("date") or entry.get("year")
    if date and entry.get("month") and len(date) == 4:
        months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
        mon = entry["month"][:3].lower()
        if mon in months:
            date = f"{date}-{months.index(mon) + 1:02d}"
    return {"title": entry.get("title"), "authors": authors or None, "date": date,
            "doi": entry.get("doi")}


def _flip(name: str) -> str:
    name = name.strip()
    if "," in name:
        last, first = [p.strip() for p in name.split(",", 1)]
        return f"{first} {last}"
    return name


def _keywords(entry: dict[str, str]) -> list[str]:
    raw = entry.get("keywords", "") or entry.get("mendeley-tags", "")
    return [k.strip().lower() for k in re.split(r"[;,]", raw) if k.strip()]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


@dataclass
class ImportReport:
    added: list[str] = field(default_factory=list)
    existing: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _match_pdf(entry: dict[str, str], pdfs: list[Path], bib_dir: Path) -> Path | None:
    if f := entry.get("file"):
        # Mendeley/Zotero style "desc:path:type" or a plain path
        for part in [f, *f.split(":")]:
            for cand in (Path(part), bib_dir / part):
                if cand.suffix.lower() == ".pdf" and cand.exists():
                    return cand
    if doi := entry.get("doi"):
        key = _norm(doi)
        for p in pdfs:
            if key and key in _norm(p.stem):
                return p
    title = _norm(entry.get("title", ""))
    if title:
        names = {_norm(p.stem): p for p in pdfs}
        best = difflib.get_close_matches(title, list(names), n=1, cutoff=0.6)
        if best:
            return names[best[0]]
        for norm, p in names.items():  # filenames are often "Author - Year - Title"
            if title[:40] and title[:40] in norm:
                return p
    return None


def import_papers(library: Library, bib_path: str | Path, pdf_dir: str | Path | None = None,
                  tags: list[str] | None = None) -> ImportReport:
    bib_path = Path(bib_path)
    entries = parse_bibtex(bib_path.read_text(encoding="utf-8", errors="replace"))
    pdfs = sorted(Path(pdf_dir).rglob("*.pdf")) if pdf_dir else []
    report = ImportReport()
    for e in entries:
        label = e.get("title") or e["ID"]
        overrides = bib_to_overrides(e)
        etags = (tags or []) + _keywords(e) + ["papers-import"]
        try:
            if pdf := _match_pdf(e, pdfs, bib_path.parent):
                rec, created = library.add_pdf(pdf, tags=etags, overrides=overrides)
            elif url := (e.get("url") or (f"https://arxiv.org/abs/{e['eprint']}"
                                          if e.get("eprint") else None)):
                rec, created = library.add_url(url, tags=etags, overrides=overrides)
            else:
                report.unmatched.append(label)
                continue
            (report.added if created else report.existing).append(rec.doc_id)
        except Exception as exc:  # keep going: one bad PDF must not stop an import
            report.errors.append(f"{label}: {exc}")
    return report
