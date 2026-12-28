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

from .index import HybridRetriever, LexicalReranker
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


def evidence_strength(query: str, results: list[SearchResult]) -> float:
    """Fraction of query content terms covered by the top evidence."""
    query_tokens = content_tokens(query)
    if not query_tokens or not results:
        return 0.0
    covered: set[str] = set()
    for result in results[:4]:
        covered |= content_tokens(result.chunk.text) | content_tokens(result.chunk.title)
    return len(query_tokens & covered) / len(query_tokens)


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
        evidence_threshold: float = EVIDENCE_THRESHOLD,
    ):
        self.chunks = chunks
        self.retriever = retriever or HybridRetriever(chunks, reranker=LexicalReranker())
        self.llm = llm or ExtractiveLLM()
        self.evidence_threshold = evidence_threshold
        self.by_id = {c.chunk_id: c for c in chunks}

    def _retrieve(self, sub_questions: list[str], top_k: int) -> list[SearchResult]:
        merged: dict[str, SearchResult] = {}
        for sub_question in sub_questions:
            # Retrieve a wider pool than needed so diversification (and
            # comparison questions) can surface lower-ranked documents.
            for result in self.retriever.search(sub_question, top_k=top_k * 3):
                existing = merged.get(result.chunk.chunk_id)
                if existing is None or result.score > existing.score:
                    merged[result.chunk.chunk_id] = result
        return sorted(merged.values(), key=lambda r: r.score, reverse=True)

    def ask(self, query: str, *, top_k: int = 6, max_claims: int = 5) -> Answer:
        started = time.perf_counter()
        intent = classify_intent(query)
        sub_questions = decompose(query, intent)

        results = self._retrieve(sub_questions, top_k)
        rounds = 1
        strength = evidence_strength(query, results)
        if strength < self.evidence_threshold:
            expanded = [expand_query(q) for q in sub_questions]
            retry = self._retrieve(expanded, top_k)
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
                evidence_strength(query, retry),
                evidence_strength(latin_terms, retry) if latin_terms else 0.0,
            )
            if retry_strength > strength:
                results, strength = retry, retry_strength

        if intent == "compare":
            results = _diversify_by_doc(results, top_k)

        answer = Answer(
            query=query,
            intent=intent,
            retrieved_chunk_ids=[r.chunk.chunk_id for r in results[:top_k]],
            retrieval_rounds=rounds,
            sub_questions=sub_questions,
            mode=getattr(self.llm, "name", "custom"),
        )

        if strength < self.evidence_threshold or not results:
            answer.abstained = True
            answer.abstain_reason = (
                f"Evidence coverage {strength:.2f} is below the "
                f"{self.evidence_threshold:.2f} threshold after {rounds} "
                "retrieval round(s); the indexed papers likely do not cover this."
            )
            answer.latency_ms = (time.perf_counter() - started) * 1000
            return answer

        claims = self.llm.generate_claims(query, results[:top_k], max_claims=max_claims)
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
