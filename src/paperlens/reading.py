"""Structured paper reading and multi-paper comparison.

A ``PaperCard`` extracts contribution / method / experiments / limitations
from section-tagged chunks (extractive, offline). Comparison renders cards
side by side as a Markdown table -- the format researchers actually paste
into notes and related-work drafts. Every cell keeps its source chunk IDs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .models import Chunk
from .tokenize import split_sentences

ASPECT_SECTIONS: dict[str, tuple[str, ...]] = {
    "contribution": ("abstract", "introduction", "conclusion"),
    "method": ("method",),
    "experiments": ("experiments",),
    "limitations": ("limitations", "discussion"),
}
ASPECTS = tuple(ASPECT_SECTIONS)


@dataclass
class PaperCard:
    doc_id: str
    title: str
    contribution: str = ""
    method: str = ""
    experiments: str = ""
    limitations: str = ""
    sources: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _first_sentences(chunks: list[Chunk], *, max_sentences: int = 2) -> str:
    sentences: list[str] = []
    for chunk in chunks:
        sentences.extend(split_sentences(chunk.text))
        if len(sentences) >= max_sentences:
            break
    return " ".join(sentences[:max_sentences])


def build_card(doc_id: str, chunks: list[Chunk]) -> PaperCard:
    doc_chunks = [c for c in chunks if c.doc_id == doc_id]
    if not doc_chunks:
        raise ValueError(f"No chunks found for document: {doc_id}")
    card = PaperCard(doc_id=doc_id, title=doc_chunks[0].title)
    for aspect, sections in ASPECT_SECTIONS.items():
        matched = [c for c in doc_chunks if c.section in sections]
        if not matched and aspect == "contribution":
            matched = doc_chunks[:1]
        setattr(card, aspect, _first_sentences(matched) or "Not stated in the indexed text.")
        card.sources[aspect] = [c.chunk_id for c in matched]
    return card


def list_documents(chunks: list[Chunk]) -> list[dict]:
    docs: dict[str, dict] = {}
    for chunk in chunks:
        entry = docs.setdefault(
            chunk.doc_id,
            {"doc_id": chunk.doc_id, "title": chunk.title, "chunks": 0, "sections": set()},
        )
        entry["chunks"] += 1
        entry["sections"].add(chunk.section)
    return [
        {**entry, "sections": sorted(entry["sections"])}
        for entry in sorted(docs.values(), key=lambda e: e["doc_id"])
    ]


def compare_papers(doc_ids: list[str], chunks: list[Chunk]) -> str:
    """Render a Markdown comparison table for 2+ papers."""
    if len(doc_ids) < 2:
        raise ValueError("compare_papers needs at least two document IDs")
    cards = [build_card(doc_id, chunks) for doc_id in doc_ids]
    header = "| Aspect | " + " | ".join(card.title for card in cards) + " |"
    divider = "| --- | " + " | ".join("---" for _ in cards) + " |"
    lines = [header, divider]
    for aspect in ASPECTS:
        cells = []
        for card in cards:
            text = getattr(card, aspect).replace("|", "\\|").replace("\n", " ")
            cites = " ".join(f"[{cid}]" for cid in card.sources.get(aspect, [])[:2])
            cells.append(f"{text} {cites}".strip())
        lines.append(f"| {aspect} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
