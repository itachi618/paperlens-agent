#!/usr/bin/env python3
"""Download the real-paper corpus listed in data/corpus_manifest.json.

Copyright hygiene: only bibliographic metadata (the manifest) is committed
to the repository. PDFs land in data/corpus/ and extracted text in
data/corpus_text/ -- both gitignored, never committed. Each text file is
named "<arxiv_id>.txt" with the paper title as a Markdown H1 so ingestion
derives doc_id == arXiv ID and keeps the real title on every chunk.

Behaviour:
* Polite: one request at a time, >=3s between arXiv requests (arXiv API
  terms ask for <=1 request / 3s), descriptive User-Agent.
* Resumable/cached: existing PDFs and extracted texts are reused unless
  --force is given, so re-runs only fetch what is missing.
* Extraction uses pypdf (optional extra: pip install 'paperlens-agent[pdf]').
  If pypdf is missing or extraction fails/yields too little text, the
  paper falls back to an abstracts-only text file built from the arXiv API
  summary (stored only in the gitignored text directory), and is reported
  as such. Use --abstracts-only to skip PDFs entirely.

Examples:
    python scripts/fetch_corpus.py --limit 3
    python scripts/fetch_corpus.py
    python scripts/fetch_corpus.py --abstracts-only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "corpus_manifest.json"
DEFAULT_PDF_DIR = ROOT / "data" / "corpus"
DEFAULT_TEXT_DIR = ROOT / "data" / "corpus_text"
USER_AGENT = "paperlens-agent/0.1 (research corpus fetch; https://github.com/itachi618/paperlens-agent)"
MIN_INTERVAL_S = 3.0
MIN_TEXT_CHARS = 2000  # below this, extraction is treated as failed

_last_request_at = 0.0


def _get(url: str, *, timeout: int = 120) -> bytes:
    """GET with polite rate limiting and backoff on 429/503 from arXiv."""
    global _last_request_at
    for attempt in range(4):
        wait = MIN_INTERVAL_S - (time.monotonic() - _last_request_at)
        if wait > 0:
            time.sleep(wait)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 503) or attempt == 3:
                raise
            backoff = 15 * (2**attempt)
            print(
                f"arXiv returned {exc.code}; backing off {backoff}s "
                f"(attempt {attempt + 1}/4)",
                file=sys.stderr,
            )
            time.sleep(backoff)
        finally:
            _last_request_at = time.monotonic()
    raise RuntimeError("unreachable")


def fetch_abstracts(arxiv_ids: list[str]) -> dict[str, str]:
    """Batch-fetch abstracts from the arXiv API (id_list, 20 per request)."""
    ns = {"a": "http://www.w3.org/2005/Atom"}
    abstracts: dict[str, str] = {}
    for i in range(0, len(arxiv_ids), 20):
        batch = arxiv_ids[i : i + 20]
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"id_list": ",".join(batch), "max_results": 100}
        )
        root = ET.fromstring(_get(url))
        for entry in root.findall("a:entry", ns):
            aid = entry.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1]
            if "v" in aid[5:] and aid[-1].isdigit():
                aid = aid.rsplit("v", 1)[0]
            abstracts[aid] = " ".join(entry.findtext("a:summary", "", ns).split())
    return abstracts


def extract_pdf_text(pdf_path: Path) -> str:
    from pypdf import PdfReader  # optional dependency, imported lazily

    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # one bad page should not lose the paper
            pages.append("")
    return "\n\n".join(pages).strip()


def write_text_file(text_dir: Path, paper: dict, body: str, *, kind: str) -> Path:
    path = text_dir / f"{paper['arxiv_id']}.txt"
    header = f"# {paper['title']}\n\n"
    if kind == "abstract":
        body = f"Abstract\n\n{body}\n"
    path.write_text(header + body.strip() + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR))
    parser.add_argument("--text-dir", default=str(DEFAULT_TEXT_DIR))
    parser.add_argument("--limit", type=int, default=None, help="Only process first N papers")
    parser.add_argument("--force", action="store_true", help="Re-download / re-extract everything")
    parser.add_argument(
        "--abstracts-only",
        action="store_true",
        help="Skip PDFs; build text files from arXiv abstracts only",
    )
    args = parser.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    papers = manifest["papers"][: args.limit] if args.limit else manifest["papers"]
    pdf_dir, text_dir = Path(args.pdf_dir), Path(args.text_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pypdf  # noqa: F401

        have_pypdf = True
    except ImportError:
        have_pypdf = False
        if not args.abstracts_only:
            print(
                "pypdf not installed (pip install 'paperlens-agent[pdf]'); "
                "falling back to abstracts-only text files.",
                file=sys.stderr,
            )

    # Abstracts are fetched lazily, only for papers that need the fallback.
    abstracts: dict[str, str] = {}

    def abstract_for(arxiv_id: str) -> str:
        if arxiv_id not in abstracts:
            abstracts.update(fetch_abstracts([p["arxiv_id"] for p in papers]))
        return abstracts.get(arxiv_id, "")

    stats = {"pdf": 0, "abstract": 0, "cached": 0, "failed": 0}
    failures: list[str] = []
    for paper in papers:
        aid = paper["arxiv_id"]
        text_path = text_dir / f"{aid}.txt"
        if text_path.is_file() and not args.force:
            stats["cached"] += 1
            head = text_path.read_text(encoding="utf-8", errors="ignore")[:2000]
            # Abstract-fallback files are exactly "# Title\n\nAbstract\n\n...";
            # full texts merely contain an Abstract heading somewhere inside.
            lines = head.splitlines()
            kind = (
                "abstract"
                if len(lines) > 2 and lines[2].strip() == "Abstract"
                else "pdf"
            )
            stats[kind] += 1
            print(f"cached    {aid}  ({kind})  {paper['title'][:60]}")
            continue
        body, kind = "", "pdf"
        if not args.abstracts_only and have_pypdf:
            pdf_path = pdf_dir / f"{aid}.pdf"
            try:
                if args.force or not pdf_path.is_file():
                    pdf_path.write_bytes(_get(paper["pdf_url"]))
                body = extract_pdf_text(pdf_path)
                if len(body) < MIN_TEXT_CHARS:
                    raise ValueError(f"extracted only {len(body)} chars")
            except Exception as exc:  # download/parse failure -> abstract fallback
                print(f"pdf-fail  {aid}  ({exc}); using abstract", file=sys.stderr)
                body = ""
        if not body:
            kind = "abstract"
            body = abstract_for(aid)
        if not body:
            stats["failed"] += 1
            failures.append(aid)
            print(f"FAILED    {aid}  {paper['title'][:70]}", file=sys.stderr)
            continue
        write_text_file(text_dir, paper, body, kind=kind)
        stats[kind] += 1
        print(f"{kind:<9} {aid}  {len(body)} chars  {paper['title'][:60]}")

    print(
        f"\nDone: {stats['pdf']} full-text, {stats['abstract']} abstract-only "
        f"(including {stats['cached']} cached), {stats['failed']} failed "
        f"(of {len(papers)} papers) -> {text_dir}"
    )
    if failures:
        print(f"Failed arXiv IDs: {', '.join(failures)}", file=sys.stderr)
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
