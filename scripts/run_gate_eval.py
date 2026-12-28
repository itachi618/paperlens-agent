#!/usr/bin/env python3
"""Semantic abstention gate evaluation with a dev/test split.

Phase 2's weakest point was abstention: IDF-weighted term coverage
refused only 5/12 off-topic queries. This script collects, for every
labeled query, the lexical evidence strength and the dense top-1 /
mean-top-3 cosine similarity (multilingual MiniLM), then tunes gate
rules on a stratified dev split only and reports held-out test
numbers, plus full-set numbers for comparability with Phase 2.

The gate only changes the abstain/answer decision, not retrieval, so
simulating rules from recorded signals is exact (the one exception,
claims failing citation verification after passing the gate, is
recorded per query and applied in the simulation).

Writes results/gate_eval.json. Needs the [dense] extra and the
locally fetched corpus (scripts/fetch_corpus.py).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paperlens.agent import EVIDENCE_THRESHOLD, PaperAgent  # noqa: E402
from paperlens.embeddings import embedding_provider_from_env  # noqa: E402
from paperlens.evaluate import load_queries  # noqa: E402
from paperlens.ingest import ingest_corpus  # noqa: E402

SEED = 42
DEV_FRACTION = 0.4


def is_chinese(query: dict) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in query["query"])


def stratified_split(queries: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    strata: dict[tuple, list[dict]] = {}
    for q in queries:
        key = (bool(q.get("should_abstain")), is_chinese(q), q.get("intent") == "compare")
        strata.setdefault(key, []).append(q)
    dev, test = [], []
    for key in sorted(strata):
        rows = sorted(strata[key], key=lambda q: q["id"])
        rng.shuffle(rows)
        n_dev = round(len(rows) * DEV_FRACTION)
        if rows and n_dev == 0:
            n_dev = 1
        dev.extend(rows[:n_dev])
        test.extend(rows[n_dev:])
    return dev, test


def collect_signals(agent: PaperAgent, queries: list[dict]) -> list[dict]:
    rows = []
    for q in queries:
        answer = agent.ask(q["query"], top_k=6, ranking_depth=30)
        rows.append(
            {
                "id": q["id"],
                "query": q["query"],
                "intent": q.get("intent"),
                "chinese": is_chinese(q),
                "should_abstain": bool(q.get("should_abstain")),
                "evidence_strength": answer.evidence_strength,
                "dense_top1": answer.dense_top1,
                "dense_topk_mean": answer.dense_topk_mean,
                "verification_abstain": bool(
                    answer.abstained
                    and answer.abstain_reason
                    and "citation verification" in answer.abstain_reason
                ),
            }
        )
    return rows


def predict_abstain(row: dict, rule: str, params: dict) -> bool:
    strength = row["evidence_strength"] or 0.0
    sim = row["dense_top1"] if row["dense_top1"] is not None else -1.0
    lexical_ok = strength >= params.get("lexical_threshold", EVIDENCE_THRESHOLD)
    if rule == "lexical":
        gate_ok = lexical_ok
    elif rule == "semantic":
        gate_ok = sim >= params["semantic_threshold"]
    elif rule == "and":
        gate_ok = lexical_ok and sim >= params["semantic_threshold"]
    elif rule == "or":
        gate_ok = lexical_ok or sim >= params["semantic_threshold"]
    elif rule == "combined":
        score = params["weight"] * strength + (1 - params["weight"]) * max(sim, 0.0)
        gate_ok = score >= params["threshold"]
    else:
        raise ValueError(rule)
    return (not gate_ok) or row["verification_abstain"]


def metrics(rows: list[dict], rule: str, params: dict) -> dict:
    if not rows:
        return {"num_queries": 0}
    correct = sum(
        predict_abstain(r, rule, params) == r["should_abstain"] for r in rows
    )
    off_topic = [r for r in rows if r["should_abstain"]]
    answerable = [r for r in rows if not r["should_abstain"]]
    return {
        "num_queries": len(rows),
        "abstention_accuracy": round(correct / len(rows), 4),
        "off_topic_refusal_rate": (
            round(
                sum(predict_abstain(r, rule, params) for r in off_topic)
                / len(off_topic),
                4,
            )
            if off_topic
            else None
        ),
        "answerable_answer_rate": (
            round(
                sum(not predict_abstain(r, rule, params) for r in answerable)
                / len(answerable),
                4,
            )
            if answerable
            else None
        ),
    }


def tune(rows: list[dict]) -> list[dict]:
    """Grid-search each rule family on dev rows; return best per family."""
    sims = sorted({round(r["dense_top1"], 3) for r in rows if r["dense_top1"] is not None})
    sim_grid = [round(s - 0.005, 3) for s in sims] + [round(sims[-1] + 0.01, 3)] if sims else []
    candidates: list[tuple[str, dict]] = [
        ("lexical", {"lexical_threshold": EVIDENCE_THRESHOLD}),
    ]
    # Also tune the lexical threshold itself, for a fair comparison.
    strengths = sorted({round(r["evidence_strength"], 3) for r in rows})
    for thr in strengths:
        candidates.append(("lexical", {"lexical_threshold": thr}))
    for thr in sim_grid:
        candidates.append(("semantic", {"semantic_threshold": thr}))
        candidates.append(("and", {"semantic_threshold": thr}))
        candidates.append(("or", {"semantic_threshold": thr}))
    for weight in (0.25, 0.5, 0.75):
        for thr in [i / 100 for i in range(5, 80, 5)]:
            candidates.append(("combined", {"weight": weight, "threshold": thr}))

    best: dict[str, dict] = {}
    for rule, params in candidates:
        m = metrics(rows, rule, params)
        key = (
            m["abstention_accuracy"],
            m["answerable_answer_rate"] or 0,
            m["off_topic_refusal_rate"] or 0,
        )
        current = best.get(rule)
        if current is None or key > current["_key"]:
            best[rule] = {"rule": rule, "params": params, "dev": m, "_key": key}
    return sorted(best.values(), key=lambda b: b["_key"], reverse=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus_text"))
    parser.add_argument("--queries", default=str(ROOT / "data" / "eval_queries_real.json"))
    parser.add_argument("--out", default=str(ROOT / "results" / "gate_eval.json"))
    args = parser.parse_args(argv)

    chunks = ingest_corpus(args.corpus)
    queries = load_queries(args.queries)
    provider = embedding_provider_from_env()
    agent = PaperAgent(
        chunks, retriever_mode="hybrid-dense-rerank", embedding_provider=provider
    )
    print(f"Corpus: {len(chunks)} chunks; dense dim {agent.retriever.dense.dim}, "
          f"index build {agent.retriever.dense.build_seconds:.1f}s")
    rows = collect_signals(agent, queries)
    dev_q, test_q = stratified_split(queries)
    dev_ids = {q["id"] for q in dev_q}
    dev_rows = [r for r in rows if r["id"] in dev_ids]
    test_rows = [r for r in rows if r["id"] not in dev_ids]
    print(f"Split: dev {len(dev_rows)} / test {len(test_rows)} "
          f"(seed {SEED}, stratified by abstain/Chinese/compare)")

    tuned = tune(dev_rows)
    report_rules = []
    for entry in tuned:
        rule, params = entry["rule"], entry["params"]
        report_rules.append(
            {
                "rule": rule,
                "params": params,
                "dev": entry["dev"],
                "test": metrics(test_rows, rule, params),
                "full": metrics(rows, rule, params),
            }
        )
        print(
            f"{rule:<9} params={params} dev {entry['dev']['abstention_accuracy']:.4f} "
            f"test {report_rules[-1]['test']['abstention_accuracy']:.4f} "
            f"full {report_rules[-1]['full']['abstention_accuracy']:.4f} "
            f"(test refusal {report_rules[-1]['test']['off_topic_refusal_rate']}, "
            f"answerable {report_rules[-1]['test']['answerable_answer_rate']})"
        )

    payload = {
        "description": (
            "Semantic abstention gate: thresholds tuned on stratified dev "
            "split only, reported on held-out test and full set. Signals "
            "from hybrid-dense-rerank retrieval, offline extractive mode."
        ),
        "embedding_model": getattr(provider, "model_name", None),
        "seed": SEED,
        "dev_fraction": DEV_FRACTION,
        "dev_query_ids": sorted(dev_ids),
        "test_query_ids": sorted(r["id"] for r in test_rows),
        "lexical_threshold_phase2": EVIDENCE_THRESHOLD,
        "rules": report_rules,
        "signals": rows,
        "caveats": [
            "Only 12 should-abstain queries total (dev/test contain a "
            "handful each), so test refusal rates move in large steps.",
            "Gate simulation from recorded signals is exact for the "
            "abstain decision; retrieval itself is unchanged by the gate.",
            "Full-set numbers use dev-tuned thresholds and are reported "
            "for comparability with Phase 2, not as held-out estimates.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
