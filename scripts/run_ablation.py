#!/usr/bin/env python3
"""Retriever ablation on the real-paper corpus.

Runs the same labeled queries (data/eval_queries_real.json) over the
locally fetched corpus (data/corpus_text/, see scripts/fetch_corpus.py)
with four retriever arms -- bm25, tfidf, hybrid (RRF), hybrid-rerank --
holding everything else fixed (same agent, same offline extractive LLM,
same evidence threshold). Writes results/ablation.json.

The corpus full texts are not in the repository (copyright); reproduce
with:

    pip install -e ".[pdf]"
    python scripts/fetch_corpus.py
    python scripts/run_ablation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paperlens.agent import PaperAgent  # noqa: E402
from paperlens.evaluate import load_queries, run_benchmark  # noqa: E402
from paperlens.index import RETRIEVER_MODES  # noqa: E402
from paperlens.ingest import ingest_corpus  # noqa: E402

CAVEATS = [
    "Real arXiv papers (see data/corpus_manifest.json); full texts fetched "
    "locally and not committed. Metrics depend on PDF text extraction quality.",
    "Single-annotator labels informed by titles/abstracts; relevance is "
    "document-level and non-exhaustive (unjudged papers may also be relevant), "
    "so Recall@k is a lower bound and comparisons between arms are more "
    "meaningful than absolute values.",
    "Offline extractive mode; citation coverage is 1.0 by construction and "
    "citation precision is a lexical proxy, not NLI entailment.",
    "Chinese queries run against English full texts; cross-lingual support "
    "is a small hand-built synonym map, not a multilingual embedding model.",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus_text"))
    parser.add_argument(
        "--queries", default=str(ROOT / "data" / "eval_queries_real.json")
    )
    parser.add_argument("--out", default=str(ROOT / "results" / "ablation.json"))
    parser.add_argument(
        "--modes", nargs="+", choices=RETRIEVER_MODES, default=list(RETRIEVER_MODES)
    )
    args = parser.parse_args(argv)

    if not Path(args.corpus).is_dir():
        print(
            f"Corpus not found: {args.corpus}\n"
            "Fetch it first: python scripts/fetch_corpus.py",
            file=sys.stderr,
        )
        return 1
    chunks = ingest_corpus(args.corpus)
    queries = load_queries(args.queries)
    docs = {c.doc_id for c in chunks}
    print(f"Corpus: {len(docs)} papers, {len(chunks)} chunks; {len(queries)} queries")

    arms: dict[str, dict] = {}
    for mode in args.modes:
        agent = PaperAgent(chunks, retriever_mode=mode)
        results = run_benchmark(agent, queries, k=5, ks=(5, 10), caveats=CAVEATS)
        arms[mode] = results
        m = results["metrics"]
        print(
            f"{mode:<14} Recall@5 {m['recall_at_5']:.4f}  Recall@10 "
            f"{m['recall_at_10']:.4f}  MRR {m['mrr']:.4f}  nDCG@5 "
            f"{m['ndcg_at_5']:.4f}  abstain {m['abstention_accuracy']:.4f}  "
            f"latency {m['latency_ms_mean']:.1f} ms"
        )

    payload = {
        "description": (
            "Retriever ablation on the real-paper corpus "
            "(data/corpus_manifest.json + data/eval_queries_real.json), "
            "offline extractive mode. See docs/benchmark.md."
        ),
        "corpus_documents": len(docs),
        "corpus_chunks": len(chunks),
        "num_queries": len(queries),
        "arms": arms,
        "caveats": CAVEATS,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
