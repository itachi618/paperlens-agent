"""Evaluation harness: retrieval + grounding + abstention metrics.

Labeled queries (JSON) name the relevant document IDs and whether the
agent *should* abstain. Metrics are computed at document level (ranked
chunks are de-duplicated by document):

* Recall@k, MRR, nDCG@k -- retrieval quality
* citation coverage / precision proxy -- grounding quality (see verify.py)
* abstention accuracy -- does the agent refuse exactly when it should?
* latency mean / p95

The bundled benchmark runs over a tiny sample corpus, so numbers are a
smoke test of the harness, not a claim about real-world performance.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

from .agent import PaperAgent


def _doc_ranking(chunk_ids: list[str], chunk_doc: dict[str, str]) -> list[str]:
    seen: list[str] = []
    for chunk_id in chunk_ids:
        doc_id = chunk_doc.get(chunk_id)
        if doc_id and doc_id not in seen:
            seen.append(doc_id)
    return seen


def recall_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranking[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranking: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranking: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranking[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(
        1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1)
    )
    return dcg / ideal if ideal else 0.0


DEFAULT_CAVEATS = [
    "Sample corpus of original paraphrased notes; not real papers.",
    "Offline extractive mode; citation metrics are lexical proxies, not NLI entailment.",
    "Small labeled set -- treat numbers as a harness smoke test, not a performance claim.",
]


def run_benchmark(
    agent: PaperAgent,
    queries: list[dict],
    *,
    k: int = 5,
    ks: tuple[int, ...] = (5, 10),
    caveats: list[str] | None = None,
) -> dict:
    chunk_doc = {c.chunk_id: c.doc_id for c in agent.chunks}
    per_query: list[dict] = []
    latencies: list[float] = []
    # Retrieve a deep enough chunk list that the de-duplicated document
    # ranking can support the largest k (chunks cluster within documents).
    retrieval_top_k = max(30, max(ks) * 3)

    for item in queries:
        started = time.perf_counter()
        answer = agent.ask(
            item["query"], top_k=max(k, 6), ranking_depth=retrieval_top_k
        )
        latency = (time.perf_counter() - started) * 1000
        latencies.append(latency)
        ranking = _doc_ranking(answer.retrieved_chunk_ids, chunk_doc)
        relevant = set(item.get("relevant_doc_ids", []))
        should_abstain = bool(item.get("should_abstain", False))
        per_query.append(
            {
                "id": item.get("id", item["query"][:40]),
                "query": item["query"],
                "intent": answer.intent,
                "relevant_doc_ids": sorted(relevant),
                "ranked_doc_ids": ranking,
                "recall_at_k": (
                    round(recall_at_k(ranking, relevant, k), 4) if relevant else None
                ),
                **{
                    f"recall_at_{kk}": (
                        round(recall_at_k(ranking, relevant, kk), 4)
                        if relevant
                        else None
                    )
                    for kk in ks
                },
                "reciprocal_rank": (
                    round(reciprocal_rank(ranking, relevant), 4) if relevant else None
                ),
                "ndcg_at_k": (
                    round(ndcg_at_k(ranking, relevant, k), 4) if relevant else None
                ),
                "abstained": answer.abstained,
                "should_abstain": should_abstain,
                "abstention_correct": answer.abstained == should_abstain,
                "citation_coverage": (
                    answer.verification.citation_coverage if answer.verification else None
                ),
                "citation_precision": (
                    answer.verification.citation_precision if answer.verification else None
                ),
                "retrieval_rounds": answer.retrieval_rounds,
                "latency_ms": round(latency, 2),
            }
        )

    scored = [q for q in per_query if q["recall_at_k"] is not None]
    covered = [q for q in per_query if q["citation_coverage"] is not None]
    latencies_sorted = sorted(latencies)
    p95_index = min(len(latencies_sorted) - 1, math.ceil(0.95 * len(latencies_sorted)) - 1)

    def mean(values: list[float]) -> float:
        return round(statistics.fmean(values), 4) if values else 0.0

    return {
        "k": k,
        "num_queries": len(queries),
        "num_scored_queries": len(scored),
        "corpus_chunks": len(agent.chunks),
        "corpus_documents": len({c.doc_id for c in agent.chunks}),
        "mode": getattr(agent.llm, "name", "custom"),
        "retriever_mode": getattr(agent.retriever, "mode", "custom"),
        "metrics": {
            **{
                f"recall_at_{kk}": mean([q[f"recall_at_{kk}"] for q in scored])
                for kk in ks
            },
            "mrr": mean([q["reciprocal_rank"] for q in scored]),
            f"ndcg_at_{k}": mean([q["ndcg_at_k"] for q in scored]),
            "citation_coverage": mean([q["citation_coverage"] for q in covered]),
            "citation_precision_proxy": mean([q["citation_precision"] for q in covered]),
            "abstention_accuracy": mean(
                [1.0 if q["abstention_correct"] else 0.0 for q in per_query]
            ),
            "latency_ms_mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
            "latency_ms_p95": round(latencies_sorted[p95_index], 2) if latencies else 0.0,
        },
        "per_query": per_query,
        "caveats": caveats if caveats is not None else list(DEFAULT_CAVEATS),
    }


def load_queries(path: str | Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["queries"] if isinstance(data, dict) else data
