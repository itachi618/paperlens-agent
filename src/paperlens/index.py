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
    def __init__(self, chunks: list[Chunk], provider: EmbeddingProvider):
        self.chunks = chunks
        self.provider = provider
        self._vectors = provider.embed([f"{c.title} {c.text}" for c in chunks])

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        (q_vec,) = self.provider.embed([query])
        scores = [
            (idx, sum(a * b for a, b in zip(q_vec, vec, strict=True)))
            for idx, vec in enumerate(self._vectors)
        ]
        ranked = sorted((s for s in scores if s[1] > 0), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]: ...


class LexicalReranker:
    """Cheap second stage: boost exact-phrase and title-term matches.

    A cross-encoder reranker can implement the same protocol; this lexical
    version keeps the offline demo dependency-free while still showing
    where reranking hooks into the pipeline.
    """

    def __init__(self, phrase_boost: float = 0.02, title_boost: float = 0.01):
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


class HybridRetriever:
    """BM25 + TF-IDF (+ optional dense) with RRF fusion and reranking."""

    def __init__(
        self,
        chunks: list[Chunk],
        *,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
        weights: dict[str, float] | None = None,
    ):
        if not chunks:
            raise ValueError("HybridRetriever needs at least one chunk")
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.tfidf = TfidfIndex(chunks)
        self.dense = DenseIndex(chunks, embedding_provider) if embedding_provider else None
        self.reranker = reranker
        self.weights = weights or {"bm25": 1.0, "tfidf": 1.0, "dense": 1.0}
        self.by_id = {c.chunk_id: c for c in chunks}

    def search(self, query: str, top_k: int = 5, *, pool: int = 20) -> list[SearchResult]:
        rankings = {
            "bm25": self.bm25.search(query, pool),
            "tfidf": self.tfidf.search(query, pool),
        }
        if self.dense is not None:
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
        results = results[: max(top_k * 2, top_k)]
        if self.reranker is not None:
            results = self.reranker.rerank(query, results)
        return results[:top_k]
