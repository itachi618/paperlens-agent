"""The agent layer: plan -> retrieve -> (retry) -> answer -> verify.

Pipeline per question:
1. Classify intent (explain / compare / find-evidence / summarize).
2. Decompose into sub-questions (comparison questions fan out per aspect).
3. Retrieve evidence per sub-question with hybrid search.
4. Judge evidence strength (query-term coverage in the top chunks). If it
   is weak, run a second, query-expanded retrieval round; if it is still
   weak, ABSTAIN instead of hallucinating.
5. Generate structured claims, then verify every citation. Unsupported
   claims are dropped and reported; if nothing survives, abstain.
"""

from __future__ import annotations

import time

from .index import HybridRetriever
from .llm import ExtractiveLLM, LLMProvider
from .models import Answer, Chunk, SearchResult
from .tokenize import content_tokens
from .verify import verify_claims

# Small domain synonym map used for second-round query expansion.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "segmentation": ("segment", "mask", "delineation"),
    "interactive": ("click", "prompt", "point"),
    "pet": ("positron", "emission", "tomography"),
    "coal": ("mine", "underground", "mining"),
    "low-light": ("dark", "illumination", "enhancement"),
    "attention": ("transformer", "self-attention"),
    "accuracy": ("dice", "iou", "performance"),
    "limitation": ("limitations", "failure", "weakness"),
    "分割": ("segmentation", "mask"),
    "煤矿": ("coal", "mine"),
    "医学": ("medical",),
    "局限": ("limitations",),
    "方法": ("method",),
    "实验": ("experiments", "results"),
    "低光": ("low-light", "dark", "enhancement"),
    "缺陷": ("defect", "detection"),
    "检测": ("detection", "detect"),
    "影像": ("imaging", "image"),
    "交互": ("interactive", "prompt"),
    "点击": ("click", "point", "prompt"),
    "修正": ("correct", "correction"),
    "错误": ("mistakes", "error"),
    "增强": ("enhancement",),
    "论文": ("paper",),
    "引用": ("citation", "citations"),
    "幻觉": ("hallucination",),
    "检索": ("retrieval",),
    "智能体": ("agent",),
    "提示": ("prompt", "promptable"),
    "器官": ("organ", "anatomical"),
    "肿瘤": ("tumor", "tumour", "lesion"),
    "脑": ("brain",),
    "矿工": ("miner", "miners"),
    "隧道": ("tunnel",),
    "裂缝": ("crack", "cracks"),
    "皮带": ("belt", "conveyor"),
    "安全": ("safety",),
    "基础模型": ("foundation", "model"),
    "大模型": ("large", "language", "model"),
    "分类": ("taxonomy", "classification"),
    "缓解": ("mitigation",),
    "综述": ("survey",),
}

_INTENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "compare": (
        "compare", "comparison", "versus", " vs ", "difference",
        "对比", "比较", "区别", "差异",
    ),
    "summarize": ("summarize", "summary", "overview", "总结", "概括", "综述"),
    "find_evidence": (
        "evidence", "where does", "which section", "证据", "依据", "出处", "哪一节",
    ),
}

# Minimum fraction of query content terms that must appear in the top
# evidence for the agent to answer instead of abstaining.
EVIDENCE_THRESHOLD = 0.30


def classify_intent(query: str) -> str:
    lowered = f" {query.lower()} "
    for intent, keywords in _INTENT_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return intent
    return "explain"


def decompose(query: str, intent: str) -> list[str]:
    """Split a question into retrieval sub-questions."""
    if intent == "compare":
        return [
            f"{query} contributions",
            f"{query} method",
            f"{query} experiments results",
            f"{query} limitations",
        ]
    if intent == "summarize":
        return [f"{query} abstract contributions", f"{query} conclusion"]
    if intent == "find_evidence":
        return [query]
    return [query, f"{query} method experiments"]


def expand_query(query: str) -> str:
    lowered = query.lower()
    extra: list[str] = []
    for term, synonyms in SYNONYMS.items():
        if term in lowered:
            extra.extend(synonyms)
    return f"{query} {' '.join(extra)}".strip()


def evidence_strength(
    query: str,
    results: list[SearchResult],
    *,
    idf=None,
) -> float:
    """IDF-weighted fraction of query content terms covered by top evidence.

    Unweighted coverage breaks at corpus scale: generic query words
    (``best``, ``model``) occur *somewhere* in thousands of chunks, so
    off-topic questions cleared the threshold on the 63-paper corpus
    (9 of 12 should-abstain queries were answered). Weighting by IDF
    makes rare/absent terms (``sourdough``, ``metformin``) dominate the
    denominator, which is the actual signal that the corpus cannot
    answer. Without ``idf`` this falls back to plain coverage.
    """
    query_tokens = content_tokens(query)
    if not query_tokens or not results:
        return 0.0
    covered: set[str] = set()
    for result in results[:4]:
        covered |= content_tokens(result.chunk.text) | content_tokens(result.chunk.title)
    if idf is None:
        return len(query_tokens & covered) / len(query_tokens)
    total = sum(idf(term) for term in query_tokens)
    if not total:
        return 0.0
    return sum(idf(term) for term in query_tokens & covered) / total


def _diversify_by_doc(results: list[SearchResult], top_k: int) -> list[SearchResult]:
    """Cap chunks per document so comparison answers cover every paper,
    instead of the single most similar paper crowding out the others."""
    cap = max(2, (top_k + 1) // 2)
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
    return selected + deferred


class PaperAgent:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        llm: LLMProvider | None = None,
        retriever: HybridRetriever | None = None,
        retriever_mode: str = "hybrid-rerank",
        evidence_threshold: float = EVIDENCE_THRESHOLD,
        embedding_provider=None,
        reranker=None,
        semantic_threshold: float | None = None,
        gate_rule: str = "lexical",
        gate_weight: float = 0.25,
    ):
        self.chunks = chunks
        # Default preserves the original pipeline (hybrid + lexical rerank);
        # retriever_mode selects an ablation arm (see index.RETRIEVER_MODES).
        self.retriever = retriever or HybridRetriever(
            chunks, mode=retriever_mode,
            embedding_provider=embedding_provider, reranker=reranker,
        )
        self.llm = llm or ExtractiveLLM()
        self.evidence_threshold = evidence_threshold
        # Semantic abstention gate (Phase 3). gate_rule:
        #   "lexical"  -- Phase 2 behaviour (IDF coverage only)
        #   "semantic" -- dense top-1 similarity only
        #   "and"      -- answer only if both signals pass
        #   "or"       -- answer if either signal passes
        #   "combined" -- weighted score gate_weight*strength +
        #                 (1-gate_weight)*max(sim,0) >= semantic_threshold
        # Thresholds are tuned on a dev split only (scripts/run_gate_eval.py);
        # without a dense index the semantic signal is unavailable and
        # every rule degrades to lexical.
        if gate_rule not in ("lexical", "semantic", "and", "or", "combined"):
            raise ValueError(f"Unknown gate_rule {gate_rule!r}")
        self.semantic_threshold = semantic_threshold
        self.gate_rule = gate_rule
        self.gate_weight = gate_weight
        self.by_id = {c.chunk_id: c for c in chunks}

    def _gate_passes(self, strength: float, dense_top1: float | None) -> bool:
        lexical_ok = strength >= self.evidence_threshold
        if (
            self.gate_rule == "lexical"
            or dense_top1 is None
            or self.semantic_threshold is None
        ):
            return lexical_ok
        if self.gate_rule == "combined":
            score = self.gate_weight * strength + (1 - self.gate_weight) * max(
                dense_top1, 0.0
            )
            return score >= self.semantic_threshold
        semantic_ok = dense_top1 >= self.semantic_threshold
        if self.gate_rule == "semantic":
            return semantic_ok
        if self.gate_rule == "and":
            return lexical_ok and semantic_ok
        return lexical_ok or semantic_ok  # "or"

    def _retrieve(
        self,
        sub_questions: list[str],
        top_k: int,
        *,
        pool: int | None = None,
        query: str | None = None,
    ) -> list[SearchResult]:
        # A cross-encoder reranker (rerank_merged) is expensive per
        # candidate, so it must not run once per sub-question: gather
        # the fused candidates first, merge, then rerank the head of
        # the merged list once against the original query. The tail
        # keeps fused (RRF) order behind the reranked head. Lexical /
        # no rerank keeps the historical per-sub-question behaviour.
        reranker = self.retriever.reranker
        rerank_merged = bool(getattr(reranker, "rerank_merged", False))
        merged: dict[str, SearchResult] = {}
        for sub_question in sub_questions:
            # Retrieve a wider pool than needed so diversification (and
            # comparison questions) can surface lower-ranked documents.
            for result in self.retriever.search(
                sub_question,
                top_k=max(top_k * 3, pool or 0),
                # Candidate pool wider than the returned ranking, so the
                # per-document cap has other papers to surface when one
                # long paper saturates the top ranks.
                pool=max(top_k * 9, (pool or 0) * 3),
                rerank=not rerank_merged,
            ):
                existing = merged.get(result.chunk.chunk_id)
                if existing is None or result.score > existing.score:
                    merged[result.chunk.chunk_id] = result
        ranked = sorted(merged.values(), key=lambda r: r.score, reverse=True)
        if not rerank_merged or not ranked:
            return ranked
        head_size = getattr(reranker, "candidate_pool", None) or len(ranked)
        head, tail = ranked[:head_size], ranked[head_size:]
        return reranker.rerank(query or sub_questions[0], head) + tail

    def ask(
        self,
        query: str,
        *,
        top_k: int = 6,
        max_claims: int = 5,
        ranking_depth: int | None = None,
    ) -> Answer:
        # ranking_depth > top_k exposes a deeper retrieved ranking (for
        # Recall@10-style evaluation) without changing which chunks the
        # answer itself is composed from.
        ranking_depth = ranking_depth or top_k
        started = time.perf_counter()
        intent = classify_intent(query)
        sub_questions = decompose(query, intent)

        results = self._retrieve(sub_questions, top_k, pool=ranking_depth, query=query)
        rounds = 1
        strength = evidence_strength(query, results, idf=self.retriever.idf)
        if strength < self.evidence_threshold:
            expanded = [expand_query(q) for q in sub_questions]
            retry = self._retrieve(expanded, top_k, pool=ranking_depth, query=query)
            rounds = 2
            # Score the retry against the expanded query too: expansion adds
            # cross-lingual synonyms (e.g. 煤矿 -> coal mine), and coverage
            # of those terms is legitimate evidence the corpus covers it.
            # Score expansion synonyms separately: CJK query tokens will
            # never literally appear in English papers, so including them
            # in the denominator would always force abstention.
            latin_terms = " ".join(
                term
                for term in " ".join(expanded).split()
                if term.isascii() and term.isalpha()
            )
            retry_strength = max(
                evidence_strength(query, retry, idf=self.retriever.idf),
                evidence_strength(latin_terms, retry, idf=self.retriever.idf)
                if latin_terms
                else 0.0,
            )
            if retry_strength > strength:
                results, strength = retry, retry_strength

        if intent == "compare":
            results = _diversify_by_doc(results, top_k)

        similarities = self.retriever.dense_similarities(query, k=3)
        dense_top1 = similarities[0] if similarities else None
        answer = Answer(
            query=query,
            intent=intent,
            retrieved_chunk_ids=[r.chunk.chunk_id for r in results[:ranking_depth]],
            retrieval_rounds=rounds,
            sub_questions=sub_questions,
            mode=getattr(self.llm, "name", "custom"),
            evidence_strength=round(strength, 4),
            dense_top1=round(dense_top1, 4) if dense_top1 is not None else None,
            dense_topk_mean=(
                round(sum(similarities) / len(similarities), 4) if similarities else None
            ),
        )

        if not results or not self._gate_passes(strength, dense_top1):
            answer.abstained = True
            sim_text = (
                f", dense top-1 similarity {dense_top1:.2f}"
                f" (threshold {self.semantic_threshold})"
                if dense_top1 is not None and self.semantic_threshold is not None
                else ""
            )
            answer.abstain_reason = (
                f"Evidence coverage {strength:.2f} (threshold "
                f"{self.evidence_threshold:.2f}){sim_text} after {rounds} "
                "retrieval round(s); the indexed papers likely do not cover this."
            )
            answer.latency_ms = (time.perf_counter() - started) * 1000
            return answer

        claims = self.llm.generate_claims(query, results[:top_k], max_claims=max_claims)
        answer.llm_usage = getattr(self.llm, "last_usage", None)
        report = verify_claims(claims, self.by_id)
        supported = [
            claim
            for claim, detail in zip(claims, report.details, strict=True)
            if detail["supported"]
        ]
        answer.verification = report
        if not supported:
            answer.abstained = True
            answer.abstain_reason = (
                "Generated claims failed citation verification, so no "
                "unsupported statement is returned."
            )
        else:
            answer.claims = supported
        answer.latency_ms = (time.perf_counter() - started) * 1000
        return answer
