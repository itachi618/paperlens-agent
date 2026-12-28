from pathlib import Path

from paperlens.evaluate import (
    load_queries,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    run_benchmark,
)

ROOT = Path(__file__).resolve().parents[1]


def test_metrics_math():
    ranking = ["a", "b", "c"]
    assert recall_at_k(ranking, {"b", "c"}, 2) == 0.5
    assert reciprocal_rank(ranking, {"c"}) == 1 / 3
    assert ndcg_at_k(ranking, {"a"}, 3) == 1.0
    assert ndcg_at_k(ranking, {"c"}, 3) < 1.0


def test_benchmark_runs_end_to_end(agent):
    queries = load_queries(ROOT / "data" / "eval_queries.json")
    results = run_benchmark(agent, queries, k=5)
    metrics = results["metrics"]
    assert results["num_queries"] == len(queries)
    assert 0.0 <= metrics["recall_at_5"] <= 1.0
    assert metrics["abstention_accuracy"] >= 0.8
    assert metrics["citation_coverage"] == 1.0  # extractive mode
    assert results["caveats"]  # honesty caveats always attached
