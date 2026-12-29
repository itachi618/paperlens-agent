#!/usr/bin/env python3
"""Retriever ablation on the real-paper corpus.

Runs the same labeled queries (data/eval_queries_real.json) over the
locally fetched corpus (data/corpus_text/, see scripts/fetch_corpus.py)
with lexical arms (bm25, tfidf, hybrid RRF, hybrid-rerank) and, in
Phase 3, dense arms (dense, hybrid-dense, hybrid-dense-rerank) using a
real multilingual embedding model, holding everything else fixed.
The opt-in hybrid-dense-ce-rerank arm swaps the lexical reranker for
a cross-encoder (fastembed, multilingual bge-reranker; see
paperlens.rerank) on top of the same hybrid-dense recall.
(same agent, same offline extractive LLM, same evidence threshold).
Writes results/ablation.json. Dense arms need the [dense] extra and
download the embedding model on first use.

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
from paperlens.index import DENSE_MODES, RETRIEVER_MODES  # noqa: E402
from paperlens.ingest import ingest_corpus  # noqa: E402


def _subset_metrics(per_query, queries, predicate):
    ids = {q["id"] for q in queries if predicate(q)}
    rows = [r for r in per_query if r["id"] in ids and r["recall_at_5"] is not None]
    if not rows:
        return {"num_queries": 0}
    mean = lambda key: round(sum(r[key] for r in rows) / len(rows), 4)  # noqa: E731
    return {
        "num_queries": len(rows),
        "recall_at_5": mean("recall_at_5"),
        "mrr": mean("reciprocal_rank"),
        "ndcg_at_5": mean("ndcg_at_k"),
    }


def _is_chinese(query):
    return any("\u4e00" <= ch <= "\u9fff" for ch in query["query"])

CAVEATS = [
    "Real arXiv papers (see data/corpus_manifest.json); full texts fetched "
    "locally and not committed. Metrics depend on PDF text extraction quality.",
    "Single-annotator labels informed by titles/abstracts; relevance is "
    "document-level and non-exhaustive (unjudged papers may also be relevant), "
    "so Recall@k is a lower bound and comparisons between arms are more "
    "meaningful than absolute values.",
    "Offline extractive mode; citation coverage is 1.0 by construction and "
    "citation precision is a lexical proxy, not NLI entailment.",
    "Chinese queries run against English full texts; lexical arms rely on "
    "a small hand-built synonym map, dense arms on a multilingual "
    "embedding model (see embedding_model in the results file).",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus_text"))
    parser.add_argument(
        "--queries", default=str(ROOT / "data" / "eval_queries_real.json")
    )
    parser.add_argument("--out", default=str(ROOT / "results" / "ablation.json"))
    parser.add_argument(
        "--modes", nargs="+",
        choices=[*RETRIEVER_MODES, "hybrid-dense-ce-rerank"],
        default=list(RETRIEVER_MODES),
        help="Arms to run (default: the seven retriever modes; "
             "hybrid-dense-ce-rerank is opt-in, needs the [dense] extra)",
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

    embedding_provider = None
    embedding_meta = None
    if any(mode in DENSE_MODES or mode == "hybrid-dense-ce-rerank"
           for mode in args.modes):
        from paperlens.embeddings import embedding_provider_from_env

        embedding_provider = embedding_provider_from_env()
        embedding_meta = {
            "provider": getattr(embedding_provider, "name", "custom"),
            "model": getattr(embedding_provider, "model_name", None),
        }
        print(f"Dense provider: {embedding_meta}")

    reranker = None
    rerank_meta = None
    if "hybrid-dense-ce-rerank" in args.modes:
        from paperlens.rerank import reranker_from_env

        reranker = reranker_from_env("cross-encoder")
        rerank_meta = {
            "provider": reranker.name,
            "model": reranker.model_name,
            "candidate_pool": reranker.candidate_pool,
            "per_doc_cap": reranker.per_doc_cap,
            "batch_size": reranker.batch_size,
            "rerank_merged_once": reranker.rerank_merged,
        }
        print(f"Cross-encoder reranker: {rerank_meta}")

    arms: dict[str, dict] = {}
    for mode in args.modes:
        ce_arm = mode == "hybrid-dense-ce-rerank"
        agent = PaperAgent(
            chunks,
            retriever_mode="hybrid-dense-rerank" if ce_arm else mode,
            embedding_provider=(
                embedding_provider if mode in DENSE_MODES or ce_arm else None
            ),
            reranker=reranker if ce_arm else None,
        )
        if (mode in DENSE_MODES or ce_arm) and agent.retriever.dense is not None:
            dense = agent.retriever.dense
            if "index_build_seconds" not in (embedding_meta or {}):
                embedding_meta = {
                    **(embedding_meta or {}),
                    "dim": dense.dim,
                    "index_build_seconds": round(dense.build_seconds, 2),
                    "searchable_chunks": len(agent.retriever.chunks),
                    "note": "index_build_seconds is with a warm on-disk "
                    "embedding cache; cold encoding of 3,526 chunks took "
                    "several minutes on 4 CPU cores (see docs/benchmark.md)",
                }
        results = run_benchmark(agent, queries, k=5, ks=(5, 10), caveats=CAVEATS)
        results["subsets"] = {
            "chinese": _subset_metrics(results["per_query"], queries, _is_chinese),
            "compare": _subset_metrics(
                results["per_query"], queries,
                lambda q: q.get("intent") == "compare",
            ),
        }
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
        "embedding_model": embedding_meta,
        "rerank_model": rerank_meta,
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
