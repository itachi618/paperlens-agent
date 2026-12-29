"""Cross-encoder reranker tests: fake scorer, no model download."""

import pytest

from paperlens.index import HybridRetriever, LexicalReranker
from paperlens.models import Chunk, SearchResult
from paperlens.rerank import CrossEncoderReranker, reranker_from_env


def _result(doc_id: str, text: str, score: float) -> SearchResult:
    chunk = Chunk(
        chunk_id=f"{doc_id}#0", doc_id=doc_id, title=doc_id,
        section="method", text=text,
    )
    return SearchResult(chunk=chunk, score=score)


def test_cross_encoder_rerank_reorders_and_preserves_rrf():
    results = [
        _result("a", "exact keyword match but shallow", 0.030),
        _result("b", "the real answer, paraphrased", 0.020),
        _result("c", "unrelated", 0.010),
    ]
    scores = {"a": 1.0, "b": 9.0, "c": -5.0}

    def fake_scorer(query, texts):
        assert query == "q"
        return [scores[t.split(" [")[0]] for t in texts]

    reranker = CrossEncoderReranker(scorer=fake_scorer, candidate_pool=30)
    ranked = reranker.rerank("q", results)
    assert [r.chunk.doc_id for r in ranked] == ["b", "a", "c"]
    assert ranked[0].score == 9.0
    assert ranked[0].retriever_scores["cross_encoder"] == 9.0
    assert ranked[0].retriever_scores["rrf"] == 0.020
    assert reranker.candidate_pool == 30


def test_cross_encoder_rerank_empty_and_score_count_mismatch():
    reranker = CrossEncoderReranker(scorer=lambda q, texts: [1.0])
    assert reranker.rerank("q", []) == []
    with pytest.raises(RuntimeError, match="scores for"):
        reranker.rerank("q", [_result("a", "x", 0.1), _result("b", "y", 0.2)])


def test_reranker_from_env_defaults_to_none(monkeypatch):
    monkeypatch.delenv("PAPERLENS_RERANK_PROVIDER", raising=False)
    assert reranker_from_env() is None
    assert isinstance(reranker_from_env("lexical"), LexicalReranker)
    with pytest.raises(RuntimeError, match="Unknown PAPERLENS_RERANK_PROVIDER"):
        reranker_from_env("bogus")


def _many_chunks(n=40):
    # Every chunk mentions the query term once; chunk 39 is the one the
    # fake cross-encoder loves, but lexical ranking buries it (longest
    # text, term diluted), well below the legacy 2*top_k cutoff.
    chunks = []
    for i in range(n):
        filler = " ".join(["filler"] * (i * 3))
        chunks.append(Chunk(
            chunk_id=f"doc{i}#0", doc_id=f"doc{i}", title=f"Paper {i}",
            section="method", text=f"segmentation method {filler}",
        ))
    return chunks


def test_candidate_pool_widens_rerank_candidates():
    def promote_last(query, texts):
        return [100.0 if "Paper 39" in t else 0.0 for t in texts]

    chunks = _many_chunks()
    narrow = HybridRetriever(
        chunks, mode="hybrid",
        reranker=CrossEncoderReranker(scorer=promote_last, candidate_pool=10),
    )
    wide = HybridRetriever(
        chunks, mode="hybrid",
        reranker=CrossEncoderReranker(scorer=promote_last, candidate_pool=40),
    )
    assert narrow.search("segmentation", top_k=5, pool=50)[0].chunk.doc_id != "doc39"
    assert wide.search("segmentation", top_k=5, pool=50)[0].chunk.doc_id == "doc39"
    # Explicit rerank_pool overrides the reranker's advertised pool.
    override = HybridRetriever(
        chunks, mode="hybrid", rerank_pool=40,
        reranker=CrossEncoderReranker(scorer=promote_last, candidate_pool=10),
    )
    assert override.search("segmentation", top_k=5, pool=50)[0].chunk.doc_id == "doc39"


def test_no_rerank_behaviour_unchanged(sample_chunks):
    plain = HybridRetriever(sample_chunks, mode="hybrid-dense",
                            embedding_provider=_hashing())
    results = plain.search("coal mine low-light", top_k=3)
    assert plain.reranker is None and plain.rerank_pool is None
    assert results and all("cross_encoder" not in r.retriever_scores
                           for r in results)


def _hashing():
    from paperlens.index import HashingEmbeddingProvider

    return HashingEmbeddingProvider(dim=64)


def test_agent_accepts_cross_encoder_reranker(sample_chunks):
    from paperlens.agent import PaperAgent

    reranker = CrossEncoderReranker(
        scorer=lambda q, texts: [float(len(t)) for t in texts],
        candidate_pool=20,
    )
    agent = PaperAgent(sample_chunks, retriever_mode="hybrid-dense",
                       embedding_provider=_hashing(), reranker=reranker)
    assert agent.retriever.reranker is reranker
    assert agent.retriever.rerank_pool == 20
    answer = agent.ask("How does low-light enhancement help coal mines?")
    assert not answer.abstained


def test_cross_encoder_per_doc_cap_defers_excess_chunks():
    # Paper "a" mentions both sides of a comparison and wins every CE
    # slot; without a cap paper "b" never reaches the top 5.
    results = [_result("a", f"a chunk {i}", 0.03 - i * 0.001) for i in range(5)]
    results += [_result("b", f"b chunk {i}", 0.02 - i * 0.001) for i in range(3)]
    # _result gives every chunk the same chunk_id per doc; make unique.
    for i, r in enumerate(results):
        r.chunk.chunk_id = f"{r.chunk.doc_id}#{i}"
    scores = iter([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0])
    reranker = CrossEncoderReranker(
        scorer=lambda q, texts: [next(scores) for _ in texts],
        candidate_pool=30,
    )
    ranked = reranker.rerank("a vs b", results)
    assert [r.chunk.doc_id for r in ranked[:5]] == ["a", "a", "b", "b", "a"]
    # Deferred, not dropped: every chunk is still returned.
    assert len(ranked) == 8
    # Cap can be disabled.
    scores = iter([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0])
    uncapped = CrossEncoderReranker(
        scorer=lambda q, texts: [next(scores) for _ in texts],
        candidate_pool=30, per_doc_cap=0,
    )
    ranked = uncapped.rerank("a vs b", results)
    assert [r.chunk.doc_id for r in ranked[:5]] == ["a"] * 5


def test_agent_reranks_merged_candidates_once(sample_chunks):
    from paperlens.agent import PaperAgent

    calls = []

    def counting_scorer(query, texts):
        calls.append((query, len(texts)))
        return [float(len(t)) for t in texts]

    reranker = CrossEncoderReranker(scorer=counting_scorer, candidate_pool=7)
    agent = PaperAgent(sample_chunks, retriever_mode="hybrid-dense",
                       embedding_provider=_hashing(), reranker=reranker)
    # Comparison intent decomposes into 4 sub-questions; the CE must
    # still run once, on the merged head, against the original query.
    query = "Compare low-light enhancement versus segmentation for coal mines"
    answer = agent.ask(query)
    assert len(answer.sub_questions) == 4
    assert calls == [(query, 7)]


def test_search_rerank_false_skips_reranker(sample_chunks):
    calls = []
    reranker = CrossEncoderReranker(
        scorer=lambda q, texts: calls.append(q) or [1.0] * len(texts),
        candidate_pool=10,
    )
    retriever = HybridRetriever(sample_chunks, mode="hybrid", reranker=reranker)
    results = retriever.search("coal mine", top_k=3, rerank=False)
    assert results and calls == []
    assert all("cross_encoder" not in r.retriever_scores for r in results)
