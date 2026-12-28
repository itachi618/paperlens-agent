#!/usr/bin/env python3
"""Real-LLM generation evaluation on a stratified subset.

Runs the same agent (hybrid-dense-rerank retrieval + dev-tuned
semantic gate if results/gate_eval.json exists) with two generators
over an identical stratified subset of the labeled queries:

* offline extractive (Phase 1/2 baseline), and
* a real local LLM (llama-cpp-python + GGUF, [local-llm] extra).

Metrics per generator: citation coverage / precision proxy (existing
lexical verifier), unsupported-claim rate, abstention behaviour,
claims per answer, latency, token usage (LLM only). The local model
is small (1.5B Q4) -- numbers say something about the pipeline and
the verifier, not about frontier API models.

Writes results/llm_eval.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paperlens.agent import PaperAgent  # noqa: E402
from paperlens.embeddings import embedding_provider_from_env  # noqa: E402
from paperlens.evaluate import load_queries  # noqa: E402
from paperlens.ingest import ingest_corpus  # noqa: E402
from paperlens.llm import ExtractiveLLM, LocalLlamaLLM  # noqa: E402

SEED = 7
DEFAULT_MODEL = ROOT / ".paperlens" / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"


def is_chinese(query: dict) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in query["query"])


def stratified_subset(queries: list[dict], size: int = 24) -> list[dict]:
    """Deterministic stratified subset: abstain / Chinese / compare /
    find-evidence+summarize / explain, proportional-ish with floors."""
    rng = random.Random(SEED)
    buckets: dict[str, list[dict]] = {
        "abstain": [], "chinese": [], "compare": [], "evidence": [], "explain": [],
    }
    for q in queries:
        if q.get("should_abstain"):
            buckets["abstain"].append(q)
        elif is_chinese(q):
            buckets["chinese"].append(q)
        elif q.get("intent") == "compare":
            buckets["compare"].append(q)
        elif q.get("intent") in ("find_evidence", "summarize"):
            buckets["evidence"].append(q)
        else:
            buckets["explain"].append(q)
    quotas = {"abstain": 4, "chinese": 4, "compare": 4, "evidence": 4, "explain": 8}
    subset: list[dict] = []
    for name, quota in quotas.items():
        rows = sorted(buckets[name], key=lambda q: q["id"])
        rng.shuffle(rows)
        subset.extend(rows[:quota])
    return subset[:size]


def gate_params() -> dict:
    """Best dev-tuned gate rule from results/gate_eval.json, if present."""
    path = ROOT / "results" / "gate_eval.json"
    if not path.is_file():
        return {}
    rules = json.loads(path.read_text(encoding="utf-8")).get("rules", [])
    if not rules:
        return {}
    # Deploy the "and" rule (lexical AND semantic, dev-tuned threshold):
    # several rules tie on dev, and "and" is the conservative choice
    # that keeps both signals in the loop. Picking by test score would
    # be test-set peeking; test numbers are reported in gate_eval.json.
    chosen = next((r for r in rules if r["rule"] == "and"), rules[0])
    return {
        "gate_rule": "and",
        "semantic_threshold": chosen.get("params", {}).get("semantic_threshold"),
    }


def run_generator(agent: PaperAgent, subset: list[dict]) -> dict:
    rows = []
    for q in subset:
        started = time.perf_counter()
        answer = agent.ask(q["query"], top_k=6)
        latency = (time.perf_counter() - started) * 1000
        report = answer.verification
        rows.append(
            {
                "id": q["id"],
                "query": q["query"],
                "should_abstain": bool(q.get("should_abstain")),
                "chinese": is_chinese(q),
                "abstained": answer.abstained,
                "abstain_reason": answer.abstain_reason,
                "claims": len(answer.claims),
                "total_claims_generated": report.total_claims if report else 0,
                "citation_coverage": report.citation_coverage if report else None,
                "citation_precision": report.citation_precision if report else None,
                "unsupported_claims": report.unsupported if report else [],
                "latency_ms": round(latency, 1),
                "llm_usage": answer.llm_usage,
                "answer_text": answer.text[:2000],
            }
        )
        print(f"  {q['id']} abstained={answer.abstained} claims={len(answer.claims)} "
              f"coverage={rows[-1]['citation_coverage']} {latency:.0f} ms")

    answered = [r for r in rows if not r["abstained"]]
    covered = [r for r in rows if r["citation_coverage"] is not None]
    total_generated = sum(r["total_claims_generated"] for r in rows)
    total_supported = sum(
        round((r["citation_coverage"] or 0) * r["total_claims_generated"])
        for r in covered
    )
    usages = [r["llm_usage"] for r in rows if r["llm_usage"]]
    latencies = sorted(r["latency_ms"] for r in rows)

    def mean(values):
        return round(statistics.fmean(values), 4) if values else None

    return {
        "metrics": {
            "num_queries": len(rows),
            "answered": len(answered),
            "abstention_accuracy": mean(
                [1.0 if r["abstained"] == r["should_abstain"] else 0.0 for r in rows]
            ),
            "off_topic_refusal_rate": mean(
                [1.0 if r["abstained"] else 0.0 for r in rows if r["should_abstain"]]
            ),
            "answerable_answer_rate": mean(
                [0.0 if r["abstained"] else 1.0 for r in rows if not r["should_abstain"]]
            ),
            "citation_coverage_mean": mean([r["citation_coverage"] for r in covered]),
            "citation_precision_mean": mean(
                [r["citation_precision"] for r in covered]
            ),
            "unsupported_claim_rate": (
                round(1 - total_supported / total_generated, 4)
                if total_generated
                else None
            ),
            "claims_per_answered": mean([float(r["claims"]) for r in answered]),
            "latency_ms_mean": round(statistics.fmean(latencies), 1),
            "latency_ms_p95": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
            "total_tokens": (
                sum(u.get("total_tokens") or 0 for u in usages) if usages else None
            ),
        },
        "per_query": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(ROOT / "data" / "corpus_text"))
    parser.add_argument("--queries", default=str(ROOT / "data" / "eval_queries_real.json"))
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--subset-size", type=int, default=24)
    parser.add_argument("--out", default=str(ROOT / "results" / "llm_eval.json"))
    args = parser.parse_args(argv)

    if not Path(args.model).is_file():
        print(f"GGUF model not found: {args.model}\nDownload e.g.:\n"
              "  curl -L -o .paperlens/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \\\n"
              "    https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/"
              "resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
              file=sys.stderr)
        return 1

    chunks = ingest_corpus(args.corpus)
    queries = load_queries(args.queries)
    subset = stratified_subset(queries, args.subset_size)
    provider = embedding_provider_from_env()
    gate = gate_params()
    print(f"Subset: {len(subset)} queries; gate: {gate or 'lexical (no gate_eval)'}")

    def make_agent(llm):
        return PaperAgent(
            chunks,
            llm=llm,
            retriever_mode="hybrid-dense-rerank",
            embedding_provider=provider,
            **gate,
        )

    print("Extractive baseline:")
    extractive = run_generator(make_agent(ExtractiveLLM()), subset)
    print("Local LLM:")
    local_llm = LocalLlamaLLM(args.model)
    local = run_generator(make_agent(local_llm), subset)

    payload = {
        "description": (
            "Real local LLM vs offline extractive generation on an "
            "identical stratified subset; same retrieval and gate."
        ),
        "subset_size": len(subset),
        "subset_query_ids": [q["id"] for q in subset],
        "seed": SEED,
        "gate": gate,
        "local_model": Path(args.model).name,
        "generators": {
            "offline-extractive": extractive,
            "local-llama": local,
        },
        "caveats": [
            "Small local model (1.5B, Q4_K_M, CPU) with evidence chunks "
            "truncated to 900 chars; not comparable to frontier API models.",
            "Citation metrics are the lexical verifier proxy, not human "
            "or NLI entailment judgments; paraphrased-but-true claims "
            "can fail lexical support.",
            f"Subset of {len(subset)} queries; rates move in large steps.",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, result in payload["generators"].items():
        print(name, json.dumps(result["metrics"], ensure_ascii=False))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
