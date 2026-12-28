"""Core data models for PaperLens.

Everything is a plain dataclass so the whole pipeline can be serialized to
JSON (index files, benchmark results, API responses) without extra deps.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    """A section-aware slice of a paper, with provenance metadata."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str = ""
    page: int | None = None
    position: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # fused (RRF) score
    retriever_scores: dict[str, float] = field(default_factory=dict)
    retriever_ranks: dict[str, int] = field(default_factory=dict)


@dataclass
class Claim:
    """One atomic statement in an answer, mapped to supporting chunks."""

    text: str
    chunk_ids: list[str] = field(default_factory=list)
    quote: str | None = None  # optional verbatim span from a cited chunk


@dataclass
class VerificationReport:
    total_claims: int
    supported_claims: int
    citation_coverage: float  # supported / total claims
    citation_precision: float  # supported citations / total citations (proxy)
    unsupported: list[str] = field(default_factory=list)
    details: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Answer:
    query: str
    intent: str
    claims: list[Claim] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    retrieval_rounds: int = 0
    sub_questions: list[str] = field(default_factory=list)
    verification: VerificationReport | None = None
    latency_ms: float = 0.0
    mode: str = "offline-extractive"
    # Evidence signals behind the abstention decision (Phase 3):
    # IDF-weighted lexical coverage and, when a dense index exists,
    # top-1 / mean-top-3 cosine similarity of the raw query.
    evidence_strength: float | None = None
    dense_top1: float | None = None
    dense_topk_mean: float | None = None
    # Token usage reported by the LLM provider, when it reports any.
    llm_usage: dict | None = None

    @property
    def text(self) -> str:
        if self.abstained:
            base = "I don't have enough evidence in the indexed papers to answer this."
            return f"{base} {self.abstain_reason or ''}".strip()
        lines = []
        for claim in self.claims:
            cites = " ".join(f"[{cid}]" for cid in claim.chunk_ids)
            lines.append(f"{claim.text} {cites}".strip())
        return "\n".join(lines)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["text"] = self.text
        return data

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)
