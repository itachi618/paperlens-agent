"""Hybrid retrieval: BM25 + TF-IDF cosine (+ pluggable dense embeddings),
fused with Reciprocal Rank Fusion (RRF), with an optional rerank stage.

Why hybrid? Paper questions mix exact terminology (model names, dataset
names, metric names -- BM25 territory) with paraphrased concepts (TF-IDF /
dense territory). RRF fuses rankings without needing score calibration
between retrievers, which keeps the system robust when a new retriever is
plugged in. The core is stdlib-only so the demo and benchmark run offline
with zero installs; a real embedding model can be dropped in through the
``EmbeddingProvider`` protocol.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from typing import Protocol, runtime_checkable

from .models import Chunk, SearchResult
from .tokenize import tokenize


class BM25Index:
    """Okapi BM25 over chunk text (title/section terms get a small boost)."""

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tf: list[Counter] = []
        self._lengths: list[int] = []
        df: Counter = Counter()
        for chunk in chunks:
            tokens = tokenize(chunk.text) + tokenize(chunk.title) + [chunk.section]
            counts = Counter(tokens)
            self._tf.append(counts)
            self._lengths.append(len(tokens))
            df.update(counts.keys())
        n = len(chunks)
        self._avg_len = sum(self._lengths) / n if n else 0.0
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        terms = tokenize(query)
        scores: dict[int, float] = {}
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self._tf):
                freq = counts.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (
                    1 - self.b + self.b * self._lengths[idx] / (self._avg_len or 1)
                )
                scores[idx] = scores.get(idx, 0.0) + idf * freq * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]


class TfidfIndex:
    """TF-IDF cosine similarity (sparse vectors as dicts)."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        df: Counter = Counter()
        tokenized = [Counter(tokenize(c.text) + tokenize(c.title)) for c in chunks]
        for counts in tokenized:
            df.update(counts.keys())
        n = len(chunks)
        self._idf = {t: math.log((n + 1) / (f + 1)) + 1.0 for t, f in df.items()}
        self._vectors = [self._vectorize(counts) for counts in tokenized]

    def _vectorize(self, counts: Counter) -> dict[str, float]:
        vec = {
            term: (1 + math.log(freq)) * self._idf.get(term, 1.0)
            for term, freq in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_vec = self._vectorize(Counter(tokenize(query)))
        scores = []
        for idx, vec in enumerate(self._vectors):
            score = sum(weight * vec.get(term, 0.0) for term, weight in q_vec.items())
            if score > 0:
                scores.append((idx, score))
        return sorted(scores, key=lambda kv: kv[1], reverse=True)[:top_k]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Pluggable dense-embedding backend (e.g. a sentence-transformer or
    an embeddings API). Implement ``embed`` and pass it to HybridRetriever."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbeddingProvider:
    """Deterministic hashing embeddings.

    This is NOT a semantic model -- it exists so the dense-retrieval code
    path (indexing, cosine search, RRF fusion) can be exercised and tested
    offline. Swap in a real provider for production semantic search.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in tokenize(text):
                digest = hashlib.md5(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vec[bucket] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class DenseIndex:
    """Cosine search over L2-normalized dense embeddings.

    Vectors are normalized here regardless of provider, so cosine
    similarity is a plain dot product and scores are comparable
    across providers (the semantic abstention gate relies on that).
    """

    def __init__(self, chunks: list[Chunk], provider: EmbeddingProvider):
        self.chunks = chunks
        self.provider = provider
        started = time.perf_counter()
        raw = provider.embed([f"{c.title} {c.text}" for c in chunks])
        self.build_seconds = time.perf_counter() - started
        self._vectors = []
        for vec in raw:
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            self._vectors.append([v / norm for v in vec])
        self.dim = len(self._vectors[0]) if self._vectors else 0

    def _scores(self, query: str) -> list[tuple[int, float]]:
        (q_vec,) = self.provider.embed([query])
        norm = math.sqrt(sum(v * v for v in q_vec)) or 1.0
        q_vec = [v / norm for v in q_vec]
        return [
            (idx, sum(a * b for a, b in zip(q_vec, vec, strict=True)))
            for idx, vec in enumerate(self._vectors)
        ]

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        ranked = sorted(
            (s for s in self._scores(query) if s[1] > 0),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return ranked[:top_k]

    def top_similarities(self, query: str, k: int = 3) -> list[float]:
        """Raw top-k cosine similarities (may be <= 0).

        Unlike ``search`` this never filters, so it can serve as an
        evidence signal for abstention: an off-topic query should have
        a low best-match similarity even though *some* chunk is always
        the nearest neighbour.
        """
        scores = sorted((score for _, score in self._scores(query)), reverse=True)
        return scores[:k]


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]: ...


class LexicalReranker:
    """Cheap second stage: boost exact-phrase and title-term matches.

    A cross-encoder reranker can implement the same protocol; this lexical
    version keeps the offline demo dependency-free while still showing
    where reranking hooks into the pipeline.
    """

    def __init__(self, phrase_boost: float = 0.001, title_boost: float = 0.0003):
        # Boosts are scaled to RRF scores (max ~2/61 = 0.033, adjacent-rank
        # gaps ~0.0005): a title-term match should break near-ties, not
        # override the fused ranking. The original 0.02/0.01 boosts were
        # ~20 rank positions each and measurably hurt MRR on the real
        # corpus ablation (see docs/benchmark.md).
        self.phrase_boost = phrase_boost
        self.title_boost = title_boost

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        phrase = query.strip().lower()
        q_terms = set(tokenize(query))
        for result in results:
            if len(phrase) > 8 and phrase in result.chunk.text.lower():
                result.score += self.phrase_boost
            title_terms = set(tokenize(result.chunk.title))
            result.score += self.title_boost * len(q_terms & title_terms)
        return sorted(results, key=lambda r: r.score, reverse=True)


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[int, float]]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> dict[int, tuple[float, dict[str, float], dict[str, int]]]:
    """Fuse per-retriever rankings. Returns idx -> (rrf, scores, ranks)."""
    weights = weights or {}
    fused: dict[int, tuple[float, dict, dict]] = {}
    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, (idx, score) in enumerate(ranking, start=1):
            rrf, scores, ranks = fused.get(idx, (0.0, {}, {}))
            scores[name] = score
            ranks[name] = rank
            fused[idx] = (rrf + weight / (k + rank), scores, ranks)
    return fused


RETRIEVER_MODES = (
    "bm25",
    "tfidf",
    "hybrid",
    "hybrid-rerank",
    "dense",
    "hybrid-dense",
    "hybrid-dense-rerank",
)
DENSE_MODES = ("dense", "hybrid-dense", "hybrid-dense-rerank")


class HybridRetriever:
    """BM25 + TF-IDF (+ optional dense) with RRF fusion and reranking.

    ``mode`` selects the ablation arm: ``bm25`` / ``tfidf`` run a single
    retriever, ``hybrid`` fuses both with RRF, and ``hybrid-rerank`` adds
    the rerank stage (a LexicalReranker is created if none is passed).
    The default, ``hybrid``, preserves the original behaviour; passing an
    explicit ``reranker`` still enables reranking in any mode.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        mode: str = "hybrid",
        embedding_provider: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
        rerank_pool: int | None = None,
        weights: dict[str, float] | None = None,
        exclude_sections: tuple[str, ...] = ("references",),
    ):
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk")
        if mode not in RETRIEVER_MODES:
            raise ValueError(f"Unknown retriever mode {mode!r}; choose from {RETRIEVER_MODES}")
        if mode in DENSE_MODES and embedding_provider is None:
            raise ValueError(
                f"Retriever mode {mode!r} needs an embedding_provider "
                "(see paperlens.embeddings.embedding_provider_from_env; "
                "CLI dense modes build one from PAPERLENS_EMBED_* env vars)."
            )
        self.mode = mode
        # References sections are excluded from the index by default: on
        # the real corpus they were 35% of all chunks, and bibliography
        # entries mentioning other papers' titles pollute retrieval
        # (a comparison query's entire top-30 pool came from one paper's
        # reference list). Chunks remain available for citation lookup
        # via the agent, just not searchable.
        self.chunks = [c for c in chunks if c.section not in exclude_sections] or chunks
        self.bm25 = BM25Index(self.chunks)
        self.tfidf = TfidfIndex(self.chunks)
        self.dense = (
            DenseIndex(self.chunks, embedding_provider) if embedding_provider else None
        )
        if reranker is None and mode in ("hybrid-rerank", "hybrid-dense-rerank"):
            reranker = LexicalReranker()
        self.reranker = reranker
        # How many fused candidates survive into the rerank stage.
        # None keeps the historical behaviour (2 * top_k, see search),
        # which is right for the lexical reranker's tie-breaking
        # boosts. A cross-encoder needs a wider pool to promote chunks
        # the first stage ranked low, so it advertises candidate_pool
        # and an explicit rerank_pool overrides either.
        if rerank_pool is None:
            rerank_pool = getattr(reranker, "candidate_pool", None)
        if rerank_pool is not None and rerank_pool < 1:
            raise ValueError("rerank_pool must be >= 1")
        self.rerank_pool = rerank_pool
        self.weights = weights or {"bm25": 1.0, "tfidf": 1.0, "dense": 1.0}
        self.by_id = {c.chunk_id: c for c in chunks}

    def dense_similarities(self, query: str, k: int = 3) -> list[float]:
        """Top-k dense cosine similarities, or [] without a dense index."""
        if self.dense is None:
            return []
        return self.dense.top_similarities(query, k)

    def idf(self, term: str) -> float:
        """Corpus IDF of a term; unseen terms get the maximum weight.

        Used for IDF-weighted evidence coverage: a query term that never
        occurs in the corpus is strong evidence the corpus cannot answer,
        while a ubiquitous term (``model``, ``best``) proves little.
        """
        if term in self.bm25._idf:
            return self.bm25._idf[term]
        n = len(self.chunks)
        return math.log(1 + (n + 0.5) / 0.5)

    def search(
        self, query: str, top_k: int = 5, *, pool: int = 20, rerank: bool = True
    ) -> list[SearchResult]:
        # rerank=False returns the fused ranking untouched even when a
        # reranker is configured; the agent uses it to gather merged
        # sub-question candidates and rerank them once (see
        # CrossEncoderReranker.rerank_merged).
        pool = max(pool, top_k)
        rankings: dict[str, list[tuple[int, float]]] = {}
        if self.mode in ("bm25", "hybrid", "hybrid-rerank",
                         "hybrid-dense", "hybrid-dense-rerank"):
            rankings["bm25"] = self.bm25.search(query, pool)
        if self.mode in ("tfidf", "hybrid", "hybrid-rerank"):
            rankings["tfidf"] = self.tfidf.search(query, pool)
        if self.dense is not None and self.mode in (
            "hybrid", "hybrid-rerank", "dense",
            "hybrid-dense", "hybrid-dense-rerank",
        ):
            rankings["dense"] = self.dense.search(query, pool)
        fused = reciprocal_rank_fusion(rankings, weights=self.weights)
        results = [
            SearchResult(
                chunk=self.chunks[idx],
                score=rrf,
                retriever_scores=scores,
                retriever_ranks=ranks,
            )
            for idx, (rrf, scores, ranks) in fused.items()
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        if self.reranker is not None and rerank:
            keep = self.rerank_pool or max(top_k * 2, top_k)
            # Never keep fewer than top_k: _cap_per_doc still needs
            # top_k results to return after reranking.
            results = results[: max(keep, top_k)]
            results = self.reranker.rerank(query, results)
        else:
            # Historical truncation, kept so no-rerank arms return
            # exactly what they returned before rerank_pool existed.
            results = results[: max(top_k * 2, top_k)]
        return _cap_per_doc(results, top_k)


def _cap_per_doc(results: list[SearchResult], top_k: int) -> list[SearchResult]:
    """Cap chunks per document in the returned ranking.

    Without a cap, one long paper that mentions the query terms
    everywhere (e.g. Reflexion discussing ReAct) can fill the entire
    retrieval pool, so comparison questions never see the second paper.
    Excess chunks are deferred, not dropped, and fill remaining slots.
    """
    cap = max(3, top_k // 3)
    counts: dict[str, int] = {}
    selected: list[SearchResult] = []
    deferred: list[SearchResult] = []
    for result in results:
        doc_id = result.chunk.doc_id
        if counts.get(doc_id, 0) < cap:
            selected.append(result)
            counts[doc_id] = counts.get(doc_id, 0) + 1
        else:
            deferred.append(result)
    return (selected + deferred)[:top_k]
