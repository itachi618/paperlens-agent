from paperlens.index import (
    BM25Index,
    HashingEmbeddingProvider,
    HybridRetriever,
    reciprocal_rank_fusion,
)
from paperlens.models import Chunk


def make_chunks():
    return [
        Chunk("a::method::0", "a", "PET Segmentation", "method",
              "Promptable segmentation of PET lesions with point prompts."),
        Chunk("b::method::0", "b", "Mine Imaging", "method",
              "Low-light enhancement for underground coal mine cameras."),
        Chunk("c::method::0", "c", "Transformers", "method",
              "Self-attention computes queries keys and values."),
    ]


def test_bm25_ranks_exact_terms_first():
    index = BM25Index(make_chunks())
    ranked = index.search("PET lesion prompts", top_k=3)
    assert ranked and ranked[0][0] == 0


def test_rrf_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion(
        {"bm25": [(0, 5.0), (1, 3.0)], "tfidf": [(1, 0.9), (0, 0.8)]}
    )
    # Both docs appear in both rankings; scores must be close and positive.
    assert fused[0][0] > 0 and fused[1][0] > 0
    assert fused[0][2] == {"bm25": 1, "tfidf": 2}


def test_hybrid_retriever_finds_relevant_doc(sample_chunks):
    retriever = HybridRetriever(sample_chunks)
    results = retriever.search("coal mine low-light defect detection", top_k=5)
    assert results[0].chunk.doc_id == "coal-mine-low-light-imaging"
    assert results[0].retriever_ranks.keys() >= {"bm25", "tfidf"}


def test_dense_provider_path_runs_offline(sample_chunks):
    retriever = HybridRetriever(
        sample_chunks, embedding_provider=HashingEmbeddingProvider(dim=64)
    )
    results = retriever.search("interactive segmentation clicks", top_k=3)
    assert results
    assert "dense" in results[0].retriever_ranks or any(
        "dense" in r.retriever_ranks for r in results
    )


def test_retriever_modes_select_arms(sample_chunks):
    import pytest

    from paperlens.index import RETRIEVER_MODES

    for mode in RETRIEVER_MODES:
        retriever = HybridRetriever(
            sample_chunks, mode=mode,
            embedding_provider=HashingEmbeddingProvider(dim=64),
        )
        results = retriever.search("coal mine low-light defect detection", top_k=3)
        assert results, mode
        assert retriever.mode == mode
    bm25_only = HybridRetriever(sample_chunks, mode="bm25")
    assert all(
        set(r.retriever_ranks) == {"bm25"}
        for r in bm25_only.search("interactive segmentation clicks", top_k=3)
    )
    tfidf_only = HybridRetriever(sample_chunks, mode="tfidf")
    assert all(
        set(r.retriever_ranks) == {"tfidf"}
        for r in tfidf_only.search("interactive segmentation clicks", top_k=3)
    )
    with pytest.raises(ValueError):
        HybridRetriever(sample_chunks, mode="dense-only")


def test_agent_retriever_mode_and_ranking_depth(sample_chunks):
    from paperlens.agent import PaperAgent

    agent = PaperAgent(sample_chunks, retriever_mode="bm25")
    answer = agent.ask("How does low-light enhancement help coal mines?",
                       top_k=3, ranking_depth=10)
    assert len(answer.retrieved_chunk_ids) > 3
    assert not answer.abstained


def test_dense_modes_require_provider_and_rank(sample_chunks):
    import pytest

    with pytest.raises(ValueError, match="embedding_provider"):
        HybridRetriever(sample_chunks, mode="dense")
    provider = HashingEmbeddingProvider(dim=128)
    dense = HybridRetriever(sample_chunks, mode="dense", embedding_provider=provider)
    results = dense.search("coal mine low-light", top_k=3)
    assert results and all(set(r.retriever_ranks) == {"dense"} for r in results)
    assert dense.dense.dim == 128 and dense.dense.build_seconds >= 0
    sims = dense.dense_similarities("coal mine low-light", k=3)
    assert len(sims) == 3 and sims == sorted(sims, reverse=True)
    hybrid = HybridRetriever(
        sample_chunks, mode="hybrid-dense-rerank", embedding_provider=provider
    )
    results = hybrid.search("coal mine low-light", top_k=3)
    assert results[0].chunk.doc_id == "coal-mine-low-light-imaging"
    assert {"bm25", "dense"} <= set(results[0].retriever_ranks)


def test_semantic_gate_rules(sample_chunks):
    from paperlens.agent import PaperAgent

    provider = HashingEmbeddingProvider(dim=128)
    # A threshold above any cosine similarity: semantic gate must abstain
    # even though lexical evidence is strong; "or" must still answer.
    strict = PaperAgent(
        sample_chunks, retriever_mode="hybrid-dense",
        embedding_provider=provider, semantic_threshold=1.1, gate_rule="and",
    )
    answer = strict.ask("How does low-light enhancement help coal mines?")
    assert answer.abstained and answer.dense_top1 is not None
    lenient = PaperAgent(
        sample_chunks, retriever_mode="hybrid-dense",
        embedding_provider=provider, semantic_threshold=1.1, gate_rule="or",
    )
    assert not lenient.ask(
        "How does low-light enhancement help coal mines?"
    ).abstained
