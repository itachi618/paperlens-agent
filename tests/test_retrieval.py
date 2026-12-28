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
