"""Citation verification.

Every claim in an answer must cite chunk IDs. The verifier checks, per
claim, whether the cited chunks actually support it:

* quoted-span check -- if the claim carries a verbatim quote, the quote
  must appear in a cited chunk;
* lexical-support check -- the fraction of the claim's content tokens that
  appear in the cited chunks must clear a threshold.

This is a *proxy* for entailment (a production system would add an NLI
model), but it is deterministic, offline, and catches the most common RAG
failure: a fluent claim citing a chunk that does not contain it.
"""

from __future__ import annotations

from .models import Chunk, Claim, VerificationReport
from .tokenize import content_tokens

SUPPORT_THRESHOLD = 0.35


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def claim_support(claim: Claim, chunks_by_id: dict[str, Chunk]) -> dict:
    cited = [chunks_by_id[cid] for cid in claim.chunk_ids if cid in chunks_by_id]
    missing = [cid for cid in claim.chunk_ids if cid not in chunks_by_id]
    if not cited:
        return {
            "claim": claim.text,
            "supported": False,
            "overlap": 0.0,
            "missing_citations": missing,
            "reason": "no valid citations",
        }
    if claim.quote:
        quote_ok = any(_normalize(claim.quote) in _normalize(c.text) for c in cited)
        if quote_ok:
            return {
                "claim": claim.text,
                "supported": True,
                "overlap": 1.0,
                "missing_citations": missing,
                "reason": "quoted span found in cited chunk",
            }
        # A claimed verbatim quote that is not in the cited chunk is a
        # fabrication signal; do not let lexical overlap override it.
        return {
            "claim": claim.text,
            "supported": False,
            "overlap": 0.0,
            "missing_citations": missing,
            "reason": "quoted span not found in cited chunk",
        }
    claim_tokens = content_tokens(claim.text)
    if not claim_tokens:
        return {
            "claim": claim.text,
            "supported": False,
            "overlap": 0.0,
            "missing_citations": missing,
            "reason": "claim has no content tokens",
        }
    evidence_tokens: set[str] = set()
    for chunk in cited:
        evidence_tokens |= content_tokens(chunk.text) | content_tokens(chunk.title)
    overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
    return {
        "claim": claim.text,
        "supported": overlap >= SUPPORT_THRESHOLD and not missing,
        "overlap": round(overlap, 4),
        "missing_citations": missing,
        "reason": "lexical support" if overlap >= SUPPORT_THRESHOLD else "weak lexical support",
    }


def verify_claims(
    claims: list[Claim], chunks_by_id: dict[str, Chunk]
) -> VerificationReport:
    details = [claim_support(claim, chunks_by_id) for claim in claims]
    total = len(claims)
    supported = sum(1 for d in details if d["supported"])
    total_citations = sum(len(c.chunk_ids) for c in claims)
    supported_citations = sum(
        len(claim.chunk_ids)
        for claim, detail in zip(claims, details, strict=True)
        if detail["supported"]
    )
    return VerificationReport(
        total_claims=total,
        supported_claims=supported,
        citation_coverage=round(supported / total, 4) if total else 0.0,
        citation_precision=(
            round(supported_citations / total_citations, 4) if total_citations else 0.0
        ),
        unsupported=[d["claim"] for d in details if not d["supported"]],
        details=details,
    )
