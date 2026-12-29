"""Cross-encoder reranking (optional backend).

The lexical ``LexicalReranker`` in ``index.py`` only nudges the fused
RRF ranking with phrase/title boosts. A cross-encoder instead scores
each (query, chunk) pair jointly with a transformer, which is the
standard second stage after hybrid recall: recall wide, then let a
model that actually reads both texts decide the final order.

Backend: fastembed's ``TextCrossEncoder`` (ONNX, CPU) behind the same
``Reranker`` protocol, mirroring ``embeddings.py`` -- the core package
stays zero-dependency, the heavy import happens inside the class, and
nothing here is constructed unless explicitly requested
(``--reranker cross-encoder`` / ``PAPERLENS_RERANK_PROVIDER``).

Default model is ``BAAI/bge-reranker-v2-m3-int8``: multilingual
(BGE-M3 based, so Chinese queries against English chunks are scored
cross-lingually, matching the dense arm's rationale), Apache-2.0, and
the INT8 ONNX build is ~0.57 GB instead of 2.27 GB for fp32, which
matters for CPU latency. The English-only ms-marco MiniLMs fastembed
also offers are much smaller/faster but cannot score the Chinese
queries that are this project's known weak slice.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from .models import SearchResult

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"
DEFAULT_RERANK_CACHE = ".paperlens/rerank"
DEFAULT_RERANK_POOL = 10

# A scorer maps (query, candidate texts) to one relevance score per
# text, higher is better. Injectable so unit tests exercise the full
# rerank path with a fake instead of downloading a model.
Scorer = Callable[[str, list[str]], list[float]]


class CrossEncoderReranker:
    """Rerank fused candidates with a cross-encoder model.

    ``candidate_pool`` tells ``HybridRetriever`` how many fused
    candidates to keep before reranking (the lexical default keeps
    only ``2 * top_k``, too narrow for a model whose whole job is
    promoting good chunks the first stage ranked low).

    Scores replace ``SearchResult.score`` (the RRF score is preserved
    under ``retriever_scores["rrf"]`` and the raw cross-encoder score
    under ``retriever_scores["cross_encoder"]``), so downstream
    merging across sub-questions compares like with like.
    """

    name = "cross-encoder"
    # The agent reranks the merged sub-question candidates once,
    # against the original query, instead of reranking per
    # sub-question: sub-question fan-out multiplied CE latency by the
    # number of sub-questions (~2.3x mean, 4x for comparisons) for
    # scores that were then merged across different queries anyway.
    rerank_merged = True

    def __init__(
        self,
        model_name: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        # Small batches measured ~15% faster than 32 on CPU (less
        # padding to the longest chunk in the batch): 30 candidates
        # 10.5 s vs 12.5 s for bge-reranker-v2-m3-int8, 4 cores.
        batch_size: int = 4,
        threads: int | None = None,
        candidate_pool: int | None = None,
        per_doc_cap: int | None = None,
        max_chars: int = 4000,
        scorer: Scorer | None = None,
    ):
        self.model_name = model_name or os.environ.get(
            "PAPERLENS_RERANK_MODEL", DEFAULT_RERANK_MODEL
        )
        pool = candidate_pool
        if pool is None:
            pool = int(os.environ.get("PAPERLENS_RERANK_POOL", DEFAULT_RERANK_POOL))
        if pool < 1:
            raise ValueError("candidate_pool must be >= 1")
        self.candidate_pool = pool
        # Per-document cap applied to the CE-ranked order. A
        # cross-encoder scores each chunk against the whole query in
        # isolation, so for comparison questions the paper that
        # mentions both sides wins repeatedly and crowds the second
        # paper out of the top 5 (compare Recall@5 1.000 -> 0.929 in
        # the pool-30 per-sub-question arm). Capping each document at
        # 2 chunks in the head of the ranking (excess deferred, not
        # dropped) restores evidence diversity where it binds.
        # 0 disables.
        cap = per_doc_cap
        if cap is None:
            cap = int(os.environ.get("PAPERLENS_RERANK_DOC_CAP", 2))
        if cap < 0:
            raise ValueError("per_doc_cap must be >= 0")
        self.per_doc_cap = cap
        self.batch_size = batch_size
        self.max_chars = max_chars
        self._scorer = scorer
        self._model = None
        if scorer is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "fastembed is not installed. Run: pip install "
                    "'paperlens-agent[dense]' -- or use the default "
                    "lexical reranker."
                ) from exc
            cache_root = Path(
                cache_dir
                or os.environ.get("PAPERLENS_RERANK_CACHE", DEFAULT_RERANK_CACHE)
            )
            kwargs: dict = {"cache_dir": str(cache_root / "models")}
            if threads:
                kwargs["threads"] = threads
            self._model = TextCrossEncoder(model_name=self.model_name, **kwargs)

    def _score(self, query: str, texts: list[str]) -> list[float]:
        if self._scorer is not None:
            return [float(s) for s in self._scorer(query, texts)]
        return [
            float(s)
            for s in self._model.rerank(query, texts, batch_size=self.batch_size)
        ]

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return results
        # Title + section give the model the same provenance cues the
        # lexical indexes use; chunk text is capped well inside the
        # model's context (median chunk is ~800 chars on the real
        # corpus, p95 ~900, so truncation is rare).
        texts = [
            f"{r.chunk.title} [{r.chunk.section}]\n{r.chunk.text}"[: self.max_chars]
            for r in results
        ]
        scores = self._score(query, texts)
        if len(scores) != len(results):
            raise RuntimeError(
                f"Cross-encoder returned {len(scores)} scores for "
                f"{len(results)} candidates"
            )
        for result, score in zip(results, scores, strict=True):
            result.retriever_scores.setdefault("rrf", result.score)
            result.retriever_scores["cross_encoder"] = score
            result.score = score
        ranked = sorted(results, key=lambda r: r.score, reverse=True)
        if not self.per_doc_cap:
            return ranked
        counts: dict[str, int] = {}
        selected: list[SearchResult] = []
        deferred: list[SearchResult] = []
        for result in ranked:
            doc_id = result.chunk.doc_id
            if counts.get(doc_id, 0) < self.per_doc_cap:
                selected.append(result)
                counts[doc_id] = counts.get(doc_id, 0) + 1
            else:
                deferred.append(result)
        return selected + deferred


def reranker_from_env(provider: str | None = None, model: str | None = None):
    """Build a reranker from PAPERLENS_RERANK_PROVIDER.

    Values: ``cross-encoder`` (fastembed, optional [dense] extra),
    ``lexical`` (the zero-dependency default stage, explicitly), and
    ``none``/unset, which returns None so the retriever mode's own
    default applies (lexical for *-rerank modes, no rerank otherwise).
    Returning None when unset is what keeps every existing command's
    behaviour unchanged.
    """
    choice = (provider or os.environ.get("PAPERLENS_RERANK_PROVIDER", "")).lower()
    if choice in ("", "none", "off"):
        return None
    if choice in ("cross-encoder", "cross_encoder", "fastembed"):
        return CrossEncoderReranker(model_name=model)
    if choice == "lexical":
        from .index import LexicalReranker

        return LexicalReranker()
    raise RuntimeError(
        f"Unknown PAPERLENS_RERANK_PROVIDER {choice!r}; "
        "choose cross-encoder, lexical, or none."
    )
