"""Section-aware ingestion for research papers.

Markdown / plain-text papers are split by detected section headings
(title, abstract, introduction, method, experiments, conclusion,
limitations, references, ...; English and Chinese headings are both
recognized). Paragraphs inside a section are packed into chunks of at most
``max_chars`` characters, and every chunk keeps its section, source file,
and (for PDFs) page number so citations can point at precise provenance.

PDF support is an optional dependency (``pip install 'paperlens-agent[pdf]'``);
without it, ingesting a PDF raises a clear, actionable error instead of
failing obscurely.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Chunk

# Canonical section name -> heading aliases (lowercase, numbering stripped).
SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "abstract": ("abstract", "摘要"),
    "introduction": ("introduction", "intro", "引言", "绪论", "背景"),
    "related_work": ("related work", "相关工作"),
    "method": (
        "method", "methods", "methodology", "approach", "model",
        "proposed method", "方法", "模型", "算法",
    ),
    "experiments": (
        "experiments", "experiment", "evaluation", "results",
        "experimental results", "实验", "实验结果", "评估",
    ),
    "discussion": ("discussion", "讨论"),
    "limitations": ("limitations", "limitation", "局限", "局限性", "不足"),
    "conclusion": ("conclusion", "conclusions", "结论", "总结"),
    "references": ("references", "bibliography", "参考文献"),
}

_ALIAS_TO_SECTION = {
    alias: section for section, aliases in SECTION_ALIASES.items() for alias in aliases
}
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_NUMBERING_RE = re.compile(r"^(\d+(\.\d+)*|[ivx]+)[\.、\s]+", re.IGNORECASE)


def canonical_section(heading: str) -> str | None:
    """Map a raw heading to a canonical section name, or None if unknown."""
    cleaned = _NUMBERING_RE.sub("", heading.strip().lower()).strip(" :：")
    if cleaned in _ALIAS_TO_SECTION:
        return _ALIAS_TO_SECTION[cleaned]
    for alias, section in _ALIAS_TO_SECTION.items():
        if cleaned.startswith(alias) and len(cleaned) <= len(alias) + 24:
            return section
    return None


def _slug(text: str) -> str:
    # Keep interior dots so arXiv IDs survive as document IDs
    # (file "2304.02643.txt" -> doc_id "2304.02643").
    slug = re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-.")
    slug = re.sub(r"\.+", ".", slug)
    return slug or "doc"


def parse_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (title, [(section, body), ...]) from Markdown/plain text."""
    title = ""
    sections: list[tuple[str, str]] = []
    current_section = "body"
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_section, body))
        buffer.clear()

    for line in text.splitlines():
        heading_match = _HEADING_RE.match(line.strip())
        # Plain-text papers often use a bare section name on its own line.
        bare = canonical_section(line) if 0 < len(line.strip()) <= 40 else None
        if heading_match:
            level, heading = len(heading_match.group(1)), heading_match.group(2)
            if level == 1 and not title:
                title = heading.strip()
                continue
            flush()
            current_section = canonical_section(heading) or _slug(heading)
            continue
        bare_cleaned = _NUMBERING_RE.sub(
            "", line.strip().lower()
        ).strip(" :：")
        if bare and bare_cleaned in _ALIAS_TO_SECTION:
            flush()
            current_section = bare
            continue
        buffer.append(line)
    flush()
    return title, sections


def chunk_section(
    doc_id: str,
    title: str,
    section: str,
    body: str,
    source: str,
    *,
    max_chars: int = 900,
    page: int | None = None,
    start_position: int = 0,
) -> list[Chunk]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks: list[Chunk] = []
    current = ""
    position = start_position

    def emit(text: str) -> None:
        nonlocal position
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::{section}::{position}",
                doc_id=doc_id,
                title=title,
                section=section,
                text=text,
                source=source,
                page=page,
                position=position,
            )
        )
        position += 1

    for para in paragraphs:
        para = re.sub(r"^>\s?", "", para, flags=re.MULTILINE)  # blockquote markers
        para = re.sub(r"\s+", " ", para)
        if len(para) > max_chars:  # hard-split overlong paragraphs by sentence
            if current:
                emit(current)
                current = ""
            piece = ""
            for sentence in re.split(r"(?<=[.!?。！？])\s+", para):
                if len(piece) + len(sentence) > max_chars and piece:
                    emit(piece.strip())
                    piece = ""
                piece += sentence + " "
            if piece.strip():
                emit(piece.strip())
            continue
        if len(current) + len(para) + 1 > max_chars and current:
            emit(current)
            current = para
        else:
            current = f"{current} {para}".strip()
    if current:
        emit(current)
    return chunks


def ingest_text(text: str, *, doc_id: str, source: str = "", max_chars: int = 900) -> list[Chunk]:
    title, sections = parse_sections(text)
    title = title or doc_id.replace("-", " ").title()
    chunks: list[Chunk] = []
    for section, body in sections:
        chunks.extend(
            chunk_section(
                doc_id, title, section, body, source,
                max_chars=max_chars, start_position=len(chunks),
            )
        )
    return chunks


def ingest_pdf(path: Path, *, max_chars: int = 900) -> list[Chunk]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # graceful, actionable fallback
        raise RuntimeError(
            "PDF ingestion needs the optional dependency pypdf. "
            "Install it with: pip install 'paperlens-agent[pdf]' "
            "(Markdown/text ingestion works without it)."
        ) from exc
    reader = PdfReader(str(path))
    doc_id = _slug(path.stem)
    chunks: list[Chunk] = []
    title = doc_id.replace("-", " ").title()
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if page_number == 1:
            first_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if first_lines:
                title = first_lines[0][:160]
        _, sections = parse_sections(text)
        for section, body in sections:
            chunks.extend(
                chunk_section(
                    doc_id, title, section, body, path.name,
                    max_chars=max_chars, page=page_number,
                    start_position=len(chunks),
                )
            )
    return chunks


SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


def ingest_file(path: str | Path, *, max_chars: int = 900) -> list[Chunk]:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return ingest_pdf(path, max_chars=max_chars)
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.suffix} (use .md/.txt/.pdf)")
    text = path.read_text(encoding="utf-8")
    return ingest_text(text, doc_id=_slug(path.stem), source=path.name, max_chars=max_chars)


def ingest_corpus(corpus_dir: str | Path, *, max_chars: int = 900) -> list[Chunk]:
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            chunks.extend(ingest_file(path, max_chars=max_chars))
    if not chunks:
        raise ValueError(f"No ingestible papers found in {corpus_dir}")
    return chunks


def save_index(chunks: list[Chunk], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_index(path: str | Path) -> list[Chunk]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Chunk.from_dict(item) for item in data]
